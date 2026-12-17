"""Turns Qwen's tool call into catalogue records.

The model decides WHAT to retrieve; this decides how, and is the only thing
that touches the data. Records come back compact because the context the model
runs in is small -- see RECORD_BUDGET.
"""

from __future__ import annotations

import json
from typing import Any

from catalog import (Catalog, models_with_multiple_sweeps, short_name,
                     sweep_inventory, finish_inventory)

MM_PER_INCH = 25.4

# How many records to put in front of the model. Ollama serves qwen3:1.7b with
# a 4096-token window, and a compact record is ~40 tokens, so 25 records plus
# the prompts is close to the ceiling. Raise this together with ollama's -c.
RECORD_BUDGET = 6

# Sweeps are quoted in inches to customers and stored in mm.
def inches_to_mm(inches: float) -> int:
    return round(inches * MM_PER_INCH)


def mm_to_inches(mm: float) -> int:
    return round(mm / MM_PER_INCH)


# Feature words the model may pass, mapped to how the catalogue stores them.
_FEATURE_MAP: dict[str, dict[str, Any]] = {
    "light":        {"light": "included"},
    "no_light":     {"light": "none"},
    "remote":       {"remote": "included"},
    "pull_chain":   {"has_pullchain": True},
    "quiet":        {"extra": "quiet"},
    "wooden":       {"material": "wood"},
    "retractable":  {"extra": "retractable"},
    "summer_winter": {"summer_winter": True},
    "reversible":   {"summer_winter": True},
    "dimmable":     {"extra": "dimmable"},
    "multicolour":  {"extra": "multicolour"},
    "multicolor":   {"extra": "multicolour"},
    "speaker":      {"extra": "speaker"},
    "hugger":       {"category": "hugger"},
    "flush_mount":  {"category": "hugger"},
    "fandelier":    {"category": "fandelier"},
    "outdoor":      {"category": "outdoor"},
    "bldc":         {"is_bldc": True},
}


def compact(r: dict) -> dict:
    """One fan, small enough that 25 of them fit in the model's context."""
    sweeps = sorted({mm_to_inches(mm) for mm in (r.get("sweep_mm") or [])})
    out = {
        "name": short_name(r["title"]),
        "sweep_in": sweeps,
        "price": (int(r["price_min"]) if r["price_min"] == r["price_max"]
                  else [int(r["price_min"]), int(r["price_max"])]),
        "motor": "BLDC" if r.get("is_bldc") else "AC",
        "light": r.get("light"),
        "remote": r.get("remote"),
        "blades": r.get("blade_counts") or [],
        "finish": (r.get("colors") or "")[:70],
        "blade_material": r.get("blade_material") or "",
    }
    if r.get("airflow"):
        out["airflow"] = str(r["airflow"])[:24]
    if r.get("watt_values"):
        out["watts"] = r["watt_values"]
    if r.get("summer_winter"):
        out["summer_winter"] = True
    if r.get("categories"):
        out["type"] = list(r["categories"])[:3]
    return out


def _filters_to_search(filters: dict) -> dict:
    """The model's vocabulary, translated into catalog.search arguments."""
    kw: dict[str, Any] = {}
    f = filters or {}

    sweeps = [int(s) for s in (f.get("sweeps") or []) if s]
    if sweeps:
        # A tolerance either side, so "52 inch" also matches a 1321 mm variant
        # recorded as 53.
        kw["sweep_min_mm"] = inches_to_mm(min(sweeps)) - 20
        kw["sweep_max_mm"] = inches_to_mm(max(sweeps)) + 20

    motors = [str(m).upper() for m in (f.get("motor_types") or [])]
    if motors and "BLDC" in motors and "AC" not in motors:
        kw["is_bldc"] = True
    elif motors and "AC" in motors and "BLDC" not in motors:
        kw["is_bldc"] = False

    if f.get("finishes"):
        kw["colour"] = "|".join(str(c).lower() for c in f["finishes"])
    if f.get("excluded_finishes"):
        ex = [str(c).lower() for c in f["excluded_finishes"]]
        # "wooden" is a blade material here, not a finish name.
        # Materials and finishes are excluded by different fields: a blade
        # made of wood is the material, a blade painted to look like walnut is
        # the finish. Ruling out "wood" has to catch both.
        MATERIAL_WORDS = ("wood", "timber", "plywood", "metal", "aluminium",
                          "aluminum", "steel", "abs", "plastic", "acrylic",
                          "glass", "cane", "rattan")
        mats, fins = [], []
        for term in ex:
            head = term.split()[-1] if term.split() else term
            (mats if any(w in term for w in MATERIAL_WORDS) else fins).append(
                head if any(w in head for w in MATERIAL_WORDS) else term)
        if mats:
            kw["material_not"] = "|".join(dict.fromkeys(mats))
            if any("wood" in m for m in mats):
                kw["extra_not"] = "wooden"
        if fins:
            kw["colour_not"] = "|".join(dict.fromkeys(fins))

    if f.get("max_price"):
        kw["price_max"] = float(f["max_price"])
    if f.get("min_price"):
        kw["price_min"] = float(f["min_price"])
    if f.get("room_type"):
        kw["room"] = str(f["room_type"]).lower().replace(" room", "").strip()

    for feat in (f.get("features") or []):
        kw.update(_FEATURE_MAP.get(str(feat).lower().replace(" ", "_"), {}))
    return kw


# The schema the model fills in is flat, because a nested one is far slower to
# decode. Everything below still thinks in terms of filters, so put the shape
# back on the way in.
_FILTER_KEYS = ("sweeps", "motor_types", "finishes", "excluded_finishes",
                "features", "room_type", "max_price", "min_price")


def nest(call: dict) -> dict:
    """Flat tool call -> the {query_type, filters, model_names} shape."""
    call = dict(call or {})
    filters = dict(call.get("filters") or {})
    for k in _FILTER_KEYS:
        if call.get(k) not in (None, [], ""):
            filters[k] = call.pop(k)
    call["filters"] = filters
    return call


def resolve(call: dict, catalog: Catalog, budget: int = RECORD_BUDGET) -> dict:
    """Execute one tool call. Returns {records, rows, note, total}.

    `records` is what the model sees; `rows` is what the UI renders.
    """
    call = nest(call)
    qtype = (call or {}).get("query_type") or "search"
    filters = (call or {}).get("filters") or {}
    names = [str(n) for n in ((call or {}).get("model_names") or []) if n]

    # A named fan is a lookup, whatever else was asked.
    if names:
        rows = []
        for n in names[:4]:
            hit = [r for r in catalog.rows
                   if short_name(r["title"]).lower() == n.lower()]
            if not hit:
                hit = [r for r in catalog.rows if n.lower() in r["title"].lower()]
            rows.extend(hit[:2])
        seen, uniq = set(), []
        for r in rows:
            if r["title"] not in seen:
                seen.add(r["title"])
                uniq.append(r)
        if uniq:
            return {"records": [compact(r) for r in uniq[:budget]],
                    "rows": uniq[:12], "total": len(uniq),
                    "note": f"exact records for {', '.join(names[:4])}"}
        return {"records": [], "rows": [], "total": 0,
                "note": (f"no fan called {', '.join(names[:4])} exists in the "
                         f"catalogue -- say so plainly")}

    if qtype == "physics_advice":
        # Nothing to retrieve. A few range-wide figures let the answer cite
        # our own fans rather than generic industry numbers.
        bldc = [r for r in catalog.rows if r.get("is_bldc")]
        ac = [r for r in catalog.rows if not r.get("is_bldc")]
        avg = lambda rs: (round(sum(min(r["watt_values"]) for r in rs
                                    if r.get("watt_values"))
                                / max(1, sum(1 for r in rs if r.get("watt_values"))))
                          if rs else 0)
        return {"records": [], "rows": [], "total": 0,
                "note": json.dumps({
                    "range_facts": {
                        "total_fans": len(catalog.rows),
                        "bldc_fans": len(bldc),
                        "avg_watts_bldc": avg(bldc),
                        "avg_watts_ac": avg(ac),
                        "sweeps_stocked_in": sweep_inventory(catalog.rows),
                    }})}

    if qtype == "aggregate_list":
        sizes = sweep_inventory(catalog.rows)
        return {"records": [], "rows": [], "total": len(sizes),
                "note": json.dumps({
                    "sweeps_in": sizes,
                    "sweeps_mm": [inches_to_mm(i) for i in sizes],
                    "finishes": finish_inventory(catalog.rows),
                    "fan_count": len(catalog.rows)})}

    if qtype == "multi_size_lookup":
        multi = models_with_multiple_sweeps(catalog.rows)
        want = [int(s) for s in (filters.get("sweeps") or [])]
        if want:
            multi = [(n, ss) for n, ss in multi
                     if all(any(abs(i - w) <= 1 for i in ss) for w in want)]
        return {"records": [{"name": n, "sweep_in": ss} for n, ss in multi[:budget]],
                "rows": [], "total": len(multi),
                "note": (f"{len(multi)} models are made in more than one sweep"
                         + (f"; filtered to those offering {want}" if want else ""))}

    kw = _filters_to_search(filters)
    rows, total = catalog.search(limit=max(budget, 12), **kw)
    note = f"{total} fans match; showing {min(len(rows), budget)}"
    if not total and kw:
        # Better a near miss the model can explain than an empty page.
        relaxed = dict(kw)
        for drop in ("colour", "extra", "room", "sweep_min_mm", "sweep_max_mm"):
            relaxed.pop(drop, None)
            rows, total = catalog.search(limit=budget, **relaxed)
            if total:
                note = (f"nothing matched every constraint; these {total} match "
                        f"the rest -- tell the customer what was dropped")
                break
    return {"records": [compact(r) for r in rows[:budget]],
            "rows": rows[:12], "total": total, "note": note}
