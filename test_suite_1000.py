"""Run the whole question bank against FanIQ and report what it gets right.

Three things are measured, per category and overall:

  intent accuracy    did the router reach the right kind of answer
  slot precision     of the slots it filled, how many were correct
  latency            wall clock per question, p50 and p95

And one thing is asserted outright: a question containing a fan word must
never come back as out of scope. That is a correctness bug, not a score.

    python test_suite_1000.py                  # everything
    python test_suite_1000.py --category 3     # one category
    python test_suite_1000.py --limit 200      # a sample, for a quick loop
    python test_suite_1000.py --router-only    # skip the HTTP bot
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
BANK = HERE / "data" / "question_bank.json"
URL = "http://127.0.0.1:8078/chat"

# Words that must keep a question in scope, whatever else it says.
PROTECTED = ("blade", "sweep", "noise", "hum", "size", "height", "airflow",
             "cfm", "nursery", "installation", "wattage", "savings", "motor",
             "ceiling", "downrod", "finish")

# The bot's intents are named for what it does; the bank names them for what
# was asked. This maps one onto the other.
INTENT_EQUIV = {
    "physics_advice":    {"prose", "search"},
    "aggregate_list":    {"prose", "search"},
    "multi_size_lookup": {"prose", "search"},
    "search":            {"search", "prose"},
    "search_refine":     {"search", "prose"},
    "room_sizing":       {"search", "prose"},
    "model_lookup":      {"product", "prose", "search"},
    "model_compare":     {"prose", "product", "search"},
    "unknown_model":     {"prose", "unknown"},
    "out_of_scope":      {"out_of_scope"},
    "in_scope_protected": {"prose", "search", "product", "unknown"},
}

OOS_MARKERS = ("i don't have information on", "i'm faniq. i can assist")

# Perturbations, for --holdout. Matching the bank against itself scores 100%
# by construction -- every question's nearest neighbour is itself. The only
# honest test of the router is phrasings it has never seen.
_SWAPS = [
    ("show me", "can you show"), ("i need", "im after"), ("fans", "fan"),
    ("what is", "whats"), ("under", "below"), ("for the", "for my"),
    ("bedroom", "bed room"), ("living room", "hall"), ("bldc", "dc motor"),
    ("silent", "quiet"), ("with a light", "that has a light"),
    ("price", "cost"), ("size", "sweep size"), ("recommend", "suggest"),
    ("available", "in stock"), ("which", "what"), ("do you have", "got any"),
]
_DROPS = ("the ", "a ", "please ", "me ")


def perturb(q: str, i: int) -> str:
    """Reword a question so it is no longer the string in the index."""
    out = q
    a, b = _SWAPS[i % len(_SWAPS)]
    if a in out:
        out = out.replace(a, b, 1)
    else:                                   # nothing swapped -- drop a filler
        d = _DROPS[i % len(_DROPS)]
        out = out.replace(d, "", 1) if d in out else out + "?"
    if i % 3 == 0:                          # a typo, the way a phone makes one
        words = out.split()
        for j, w in enumerate(words):
            if len(w) > 5 and w.isalpha():
                words[j] = w[:2] + w[3] + w[2] + w[4:]
                break
        out = " ".join(words)
    return out


def classify(reply: str, products: list, filt: dict | None = None) -> str:
    """What KIND of answer came back.

    A lookup is a question about a NAMED fan, which the filter records as
    product_name. Counting one card as a lookup was wrong: a search with five
    constraints that matches exactly one fan is still a search, and it made
    Category 3 look 24 points worse than it is.
    """
    r = " ".join(reply.split()).lower()
    if any(m in r for m in OOS_MARKERS):
        return "out_of_scope"
    if "we don't have a fan called" in r:
        return "unknown"
    if (filt or {}).get("product_name"):
        return "product"
    if products:
        return "search"
    return "prose"


def ask(question: str, url: str = URL, timeout: int = 60) -> tuple[dict, float]:
    body = json.dumps({"question": question, "active": None}).encode()
    req = urllib.request.Request(url, data=body,
                                 headers={"Content-Type": "application/json"})
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read()), (time.perf_counter() - t) * 1000


# The bank names a slot the way a customer thinks; the bot names it the way it
# filters. Without this the metric scores its own vocabulary rather than the
# bot: motor_types ["BLDC"] arrives as is_bldc True, features ["light"] as
# light "included", and sweeps [52] as sweep_min_mm 1291.
def _canonical(got: dict) -> set[str]:
    flat: set[str] = set()
    for k, v in got.items():
        if isinstance(v, bool):
            if k == "is_bldc":
                flat.add("bldc" if v else "ac")
            elif v:
                flat.add(k)
            continue
        if isinstance(v, (int, float)):
            if k in ("sweep_min_mm", "sweep_max_mm"):
                flat.add(str(round(float(v) / 25.4)))    # back to inches
            flat.add(str(v).rstrip("0").rstrip(".") if isinstance(v, float)
                     else str(v))
            continue
        if isinstance(v, list):
            flat |= {str(x).lower() for x in v}
            continue
        if v is None:
            continue
        sv = str(v).lower()
        flat.add(sv)
        flat |= set(re.split(r"[|\s]+", sv))
        if k == "light":
            flat.add("light" if sv == "included" else "no_light")
        if k == "remote" and sv == "included":
            flat.add("remote")
        if k == "extra":
            flat.add(sv)
        if k == "material" and "wood" in sv:
            flat.add("wooden")
        if k == "category":
            flat.add(sv)
    if got.get("has_pullchain"):
        flat.add("pull_chain")
    if got.get("summer_winter"):
        flat.add("summer_winter")
    for k in ("extra_not", "colour_not"):
        if got.get(k):
            flat |= set(str(got[k]).lower().split("|"))
    return {f for f in flat if f}


def slot_precision(expected: dict, got: dict) -> tuple[int, int]:
    """(correct, attempted) over the slots the bank expects.

    Compared on VALUES, not keys, through the equivalence map above.
    """
    if not expected:
        return 0, 0
    flat = _canonical(got)
    ok = 0
    attempted = 0
    for key, want in expected.items():
        if key in ("aggregate", "superlative", "spec", "protected_term"):
            continue                       # not filter slots
        attempted += 1
        wants = want if isinstance(want, list) else [want]
        for w in wants:
            w = str(w).lower()
            if key in ("max_price", "min_price", "room_sqft", "sweeps"):
                try:
                    target = float(w)
                    nums = []
                    for f in flat:
                        try:
                            nums.append(float(f))
                        except ValueError:
                            pass
                    # sweeps land within a tolerance; prices are exact
                    tol = 3 if key == "sweeps" else 0.51
                    if any(abs(n - target) <= tol for n in nums):
                        ok += 1
                        break
                    continue
                except ValueError:
                    pass
            if w in flat or any(w in f or f in w for f in flat if len(f) > 2):
                ok += 1
                break
    return ok, attempted


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", help="run one category, e.g. 3")
    ap.add_argument("--limit", type=int, help="first N questions only")
    ap.add_argument("--router-only", action="store_true",
                    help="evaluate the semantic router, not the live bot")
    ap.add_argument("--holdout", action="store_true",
                    help="reword every question first, so none is in the index")
    ap.add_argument("--url", default=URL)
    ap.add_argument("--verbose", action="store_true", help="print every failure")
    args = ap.parse_args()

    rows = json.loads(BANK.read_text())
    if args.category:
        rows = [r for r in rows if r["category"].startswith(args.category)]
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        print("no questions selected")
        return 2

    router = None
    if args.router_only:
        from semantic_router import SemanticRouter
        router = SemanticRouter()
        router.match("warm up")

    per = defaultdict(lambda: {"n": 0, "intent_ok": 0, "slot_ok": 0,
                               "slot_n": 0, "ms": [], "oos_violations": [],
                               "errors": 0})
    failures = []

    print(f"running {len(rows)} questions against "
          f"{'the semantic router' if router else args.url}\n")
    t0 = time.perf_counter()

    for i, row in enumerate(rows, 1):
        q, cat = row["user_query"], row["category"]
        if args.holdout:
            q = perturb(q, i)
        want_intent = row["canonical_intent"]
        bucket = per[cat]
        bucket["n"] += 1

        try:
            if router:
                t = time.perf_counter()
                m = router.match(q)
                ms = (time.perf_counter() - t) * 1000
                got_intent = m.intent if m else "none"
                got_slots = m.slots if m else {}
                kind = got_intent
                intent_ok = got_intent == want_intent
            else:
                d, ms = ask(q, args.url)
                got_slots = {k: v for k, v in (d.get("filter") or {}).items()
                             if v is not None}
                kind = classify(d.get("reply", ""), d.get("products") or [],
                                got_slots)
                intent_ok = kind in INTENT_EQUIV.get(want_intent, {kind})
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            bucket["errors"] += 1
            failures.append((cat, q, f"ERROR {type(e).__name__}"))
            continue

        bucket["ms"].append(ms)
        bucket["intent_ok"] += int(intent_ok)
        ok, attempted = slot_precision(row.get("extracted_slots") or {}, got_slots)
        bucket["slot_ok"] += ok
        bucket["slot_n"] += attempted

        # The hard rule.
        if kind == "out_of_scope" and want_intent != "out_of_scope":
            hit = [w for w in PROTECTED if w in q.lower()]
            if hit or want_intent == "in_scope_protected":
                bucket["oos_violations"].append((q, hit))

        if not intent_ok:
            failures.append((cat, q, f"wanted {want_intent}, got {kind}"))

        if i % 100 == 0:
            print(f"  {i}/{len(rows)}...", flush=True)

    elapsed = time.perf_counter() - t0

    # ---- report --------------------------------------------------------
    print("\n" + "=" * 78)
    print(f"{'category':22s} {'n':>5s} {'intent':>8s} {'slots':>8s} "
          f"{'p50 ms':>8s} {'p95 ms':>8s} {'OOS':>5s}")
    print("-" * 78)
    tot = defaultdict(int)
    all_ms: list[float] = []
    for cat in sorted(per):
        b = per[cat]
        ms = sorted(b["ms"])
        p50 = statistics.median(ms) if ms else 0
        p95 = ms[int(len(ms) * 0.95)] if len(ms) > 20 else (max(ms) if ms else 0)
        ia = 100 * b["intent_ok"] / max(b["n"], 1)
        sp = 100 * b["slot_ok"] / max(b["slot_n"], 1) if b["slot_n"] else float("nan")
        print(f"{cat:22s} {b['n']:5d} {ia:7.1f}% "
              f"{(f'{sp:6.1f}%' if b['slot_n'] else '     --'):>8s} "
              f"{p50:8.1f} {p95:8.1f} {len(b['oos_violations']):5d}")
        for k in ("n", "intent_ok", "slot_ok", "slot_n", "errors"):
            tot[k] += b[k]
        tot["oos"] += len(b["oos_violations"])
        all_ms += b["ms"]

    print("-" * 78)
    ia = 100 * tot["intent_ok"] / max(tot["n"], 1)
    sp = 100 * tot["slot_ok"] / max(tot["slot_n"], 1) if tot["slot_n"] else 0
    ms = sorted(all_ms)
    print(f"{'TOTAL':22s} {tot['n']:5d} {ia:7.1f}% {sp:7.1f}% "
          f"{(statistics.median(ms) if ms else 0):8.1f} "
          f"{(ms[int(len(ms)*0.95)] if len(ms) > 20 else 0):8.1f} "
          f"{tot['oos']:5d}")
    print("=" * 78)
    print(f"intent accuracy   {ia:.1f}%   ({tot['intent_ok']}/{tot['n']})")
    print(f"slot precision    {sp:.1f}%   ({tot['slot_ok']}/{tot['slot_n']})")
    print(f"transport errors  {tot['errors']}")
    print(f"wall clock        {elapsed:.1f}s")

    # A run that could not reach the bot must not read as a pass.
    if tot["errors"] > max(5, 0.05 * tot["n"]):
        print(f"\nRUN INVALID: {tot['errors']} of {tot['n']} questions never "
              f"reached the bot. Start it first, then re-run.")
        return 2

    violations = [v for b in per.values() for v in b["oos_violations"]]
    if violations:
        print(f"\nFAIL: {len(violations)} in-scope questions were answered as "
              f"out of scope:")
        for q, hit in violations[:15]:
            print(f"  {q[:66]!r}  (contains {hit})")
    else:
        print("\nno in-scope question was answered as out of scope")

    if args.verbose and failures:
        print(f"\nfirst 40 of {len(failures)} intent misses:")
        for cat, q, why in failures[:40]:
            print(f"  [{cat}] {q[:58]!r} -- {why}")

    return 1 if violations else 0


if __name__ == "__main__":
    sys.exit(main())
