"""Split a long, compound question into the separate questions inside it.

A customer describing a room, a budget, a dislike and an installation worry in
one paragraph is asking four things. Answering the paragraph as one query gets
one of them right. This finds the parts, so each can be answered from the
thing that actually knows the answer -- the size guide, the catalogue, or fan
engineering.

    from intent_decomposer import decompose
    d = decompose("my living room is 20x15 with a 12 ft slanted ceiling ...")
    for s in d.sub_intents:
        print(s.kind, s.slots)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from bot import recommended_sweep

# --------------------------------------------------------------------------
# Patterns. Each is deliberately narrow: a clause matches a KIND only when it
# carries the evidence for it, so a paragraph does not collapse into one
# catch-all sub-intent.
# --------------------------------------------------------------------------
DIMS = re.compile(r"(?<![\d,.])(\d{1,3})\s*(?:feet|foot|ft|')?\s*(?:x|by|×)\s*"
                  r"(\d{1,3})(?![\d,.])")
AREA = re.compile(r"(?<![\d,.])(\d{2,5})\s*(?:sq\.?\s*(?:ft|feet)|square\s*(?:feet|foot)|sqft)")
# "12 ft slanted ceiling", "12ft high ceiling", "ceiling is 12 feet" -- the
# adjective sits between the number and the noun often enough to matter.
CEILING = re.compile(r"(?<![\d,.])(\d{1,2}(?:\.\d)?)\s*(?:feet|foot|ft|')\s*"
                     r"(?:\w+\s+){0,2}?(?:ceiling|roof|height)|"
                     r"ceiling\s+(?:is|of|at|height of)?\s*"
                     r"(?<![\d,.])(\d{1,2}(?:\.\d)?)\s*(?:feet|foot|ft|')")
SLOPED = re.compile(r"\bslant\w*|\bslop\w*|\bvault\w*|\bpitch\w*|\bcathedral\b|"
                    r"\bangled ceiling\b")
FALSE_CEILING = re.compile(r"false ceiling|\bcut ?out\b|\btray\b|\bcove\b|"
                           r"\bsoffit\b|gypsum|plasterboard|\bpop\b")
# "Nothing over 30k" and "no more than 30k" are CEILINGS. Read as minimums --
# which is what an "over" pattern does -- they return exactly the fans the
# customer said were too expensive.
PRICE_MAX = re.compile(
    r"(?:under|below|less than|within|up ?to|max(?:imum)?|budget of|"
    r"(?:nothing|not|no)(?:\s+\w+){0,2}\s+(?:over|above|more than)|"
    r"cheaper than|at most)"
    r"\s*(?:rs\.?|inr|₹)?\s*(\d[\d,]*)\s*(k|lakh|l)?", re.I)
PRICE_MIN = re.compile(
    r"(?<!nothing )(?<!not )(?<!no )(?:above|over|more than|at least|starting|"
    r"min(?:imum)?)\s*(?:rs\.?|inr|₹)?\s*(\d[\d,]*)\s*(k|lakh|l)?", re.I)

# An explicit fan size, as opposed to a room dimension.
SWEEP = re.compile(r"(?<![\d,.])(\d{2,3})\s*[- ]?(?:inch(?:es)?|\"|''|in\b)"
                   r"(?![\d,.])")
BLDC = re.compile(r"\bbldc\b|\bbrushless\b|\bdc motor\b|\bdc\b(?=\s*(?:motor|fan))")
AC_MOTOR = re.compile(r"\bac motor\b|\binduction motor\b|\bac fan\b")
QUIET = re.compile(r"\bquiet\w*|\bsilent\b|\bwhisper\w*|\bnoiseless\b|\blow[- ]nois\w*|"
                   r"\bnot? (?:hum|noise)\b|\bdoes ?n[o']t hum\b")
CFM_REQ = re.compile(r"(?:at least|minimum|over|above|more than)\s*"
                     r"(\d[\d,]{2,})\s*(?:cfm|cubic)", re.I)
DAMP = re.compile(r"\bdamp\b|\bwet\b|\bip\s?\d{2}\b|\boutdoor\b|\bpatio\b|"
                  r"\bbalcony\b|\bverandah?\b|\bcoastal\b|\bmonsoon\b|\bhumid\w*")
JUNCTION = re.compile(r"junction box(?:es)?|\bjoists?\b|"
                      r"load (?:limit|rating|bearing)|\banchors?\b|"
                      r"structural|\bhooks?\b|\bbrackets?\b|on cent(?:re|er)")
DOWNROD_ASK = re.compile(r"\bdown ?rod\b|\brod (?:size|length)\b|how (?:long|far).{0,20}rod")
COMPARE = re.compile(r"\b(?:vs\.?|versus|compare[ds]?|comparison|difference between|"
                     r"which is better|against)\b")

# "I don't want X", "no metal blades", "other than dark wood"
NEGATION = re.compile(
    r"(?:don'?t want|do not want|not?\s+interested in|avoid|exclude|excluding|"
    r"without|other than|besides|apart from|except(?:\s+for)?|"
    r"rather than|instead of|anything but|but not|"
    # "nothing in dark teak", "none of the metal ones", "no pull chain"
    r"nothing (?:in|with|made of)|none (?:of|in)(?:\s+the)?|"
    r"\bno\b|\bnot\b)\s+"
    # A window wide enough for a list: "nothing in dark teak or dark mahogany
    # or metal" is three exclusions, and four words cut it after the first.
    # Commas are separators inside the list, so they must be inside the
    # capture: "wood, glass or dark coffee" is three, not one.
    r"((?:[a-z][a-z'-]*[,\s]*){1,9})", re.I)

# How a fan is operated. Ruling one out is a different thing from ruling out a
# finish, and putting "no pull chain" in excluded_finishes finds nothing.
CONTROLS = {"pull chain": ["pull chain", "pullchain", "pull cord", "chain"],
            "remote": ["remote", "remote control", "rf remote"],
            "wall switch": ["wall switch", "wall regulator", "regulator"],
            "app": ["app", "phone", "smart home", "alexa", "google home"]}

MATERIALS = {"metal": ["metal", "aluminium", "aluminum", "steel", "mild steel",
                       "stainless"],
             "wood": ["wood", "wooden", "timber", "plywood", "teak", "mahogany",
                      "walnut", "oak", "rosewood"],
             "abs": ["abs", "plastic", "acrylic", "fibre", "fiber"],
             "glass": ["glass", "crystal"]}

# Finish words that carry a shade, so "dark wood" excludes the dark ones only.
SHADES = ("dark", "light", "matte", "glossy", "antique", "natural", "brushed")

FEATURE_WORDS = {
    "light": r"\bwith (?:a |an )?(?:led |warm |cool )?light\b|\blight kit\b",
    "no_light": r"\bwithout (?:a|an|any)?\s*light|\bno light\b",
    "remote": r"\bremote\b",
    "pull_chain": r"pull ?chain|pull ?cord",
    "retractable": r"retract\w*|hidden blade|folding blade",
    "summer_winter": r"summer.{0,6}winter|reverse rotation|reversib\w*",
    "hugger": r"\bhugger\b|flush ?mount|low[- ]ceiling",
    "fandelier": r"\bfandelier\b|\bchandelier\b",
}

MODEL_HINT = re.compile(r"\b(?:the\s+)?([A-Z][a-zA-Z]{3,})\b")

# Splitting a paragraph. Sentences first, then clauses on connectives that
# usually join two DIFFERENT requests.
SENTENCE = re.compile(r"(?<=[.!?])\s+")
CLAUSE = re.compile(r"\s*(?:,\s*(?:and|but|however|although)\b|;|\bbut\b|"
                    r"\bhowever\b|\balso\b|\band also\b|\bplus\b)\s*", re.I)


def _money(num: str, suffix: str | None) -> float:
    v = float(num.replace(",", ""))
    s = (suffix or "").lower()
    if s == "k":
        v *= 1_000
    elif s in ("lakh", "l"):
        v *= 100_000
    elif v <= 200:                       # "under 40" means 40 thousand
        v *= 1_000
    return v


@dataclass
class SubIntent:
    kind: str
    span: str
    slots: dict[str, Any] = field(default_factory=dict)
    note: str = ""


@dataclass
class Decomposition:
    question: str
    sub_intents: list[SubIntent] = field(default_factory=list)
    retrieval_keys: list[str] = field(default_factory=list)

    @property
    def kinds(self) -> list[str]:
        return [s.kind for s in self.sub_intents]

    def slots(self) -> dict[str, Any]:
        """Every slot from every part, merged. Later parts do not overwrite."""
        out: dict[str, Any] = {}
        for s in self.sub_intents:
            for k, v in s.slots.items():
                if k not in out:
                    out[k] = v
                elif isinstance(out[k], list) and isinstance(v, list):
                    out[k] = list(dict.fromkeys(out[k] + v))
        return out

    def to_dict(self) -> dict:
        return {
            "user_query": self.question,
            "sub_intents": [{"kind": s.kind, "span": s.span, "slots": s.slots,
                             "note": s.note} for s in self.sub_intents],
            "retrieval_keys": self.retrieval_keys,
            "expected_structured_output": self.slots(),
        }


# --------------------------------------------------------------------------
def downrod_for(ceiling_ft: float, sloped: bool = False) -> dict:
    """Rod length to put the blades at a working height.

    Blades want to sit 8-9 ft above the floor. The rod carries the difference,
    less the fan's own body. Below 9 ft there is no rod at all -- that is a
    hugger.
    """
    if ceiling_ft <= 8.5:
        return {"downrod_in": [0, 0], "mount": "flush (hugger)",
                "note": "No rod: at this height a flush-mount fan is the only "
                        "safe choice."}
    drop = (ceiling_ft - 9.0) * 12.0            # inches to a 9 ft blade height
    lo = max(6, int(round((drop - 12) / 6.0) * 6))
    hi = max(lo + 6, int(round(drop / 6.0) * 6))
    out = {"downrod_in": [lo, hi], "mount": "downrod"}
    if sloped:
        out["mount"] = "downrod + sloped-ceiling canopy adapter"
        out["downrod_in"] = [lo + 6, hi + 12]
        out["note"] = ("A standard canopy takes about 15-20 degrees on its "
                       "own; steeper than that needs a sloped-ceiling adapter, "
                       "and a longer rod so the blades clear the high side.")
    return out


def _negated_terms(text: str) -> tuple[list[str], list[str], list[str]]:
    """(materials, finishes, controls) the customer ruled out."""
    mats: list[str] = []
    fins: list[str] = []
    ctrls: list[str] = []
    # "No more than 25000" is a budget, not a dislike. Comparatives and
    # numbers belong to the price rules, not to the exclusion list.
    skip = re.compile(r"\d|\bmore\b|\bless\b|\bthan\b|\bover\b|\babove\b|"
                      r"\bunder\b|\bbelow\b|\brs\b|\binr\b|₹|\bbudget\b")
    for m in NEGATION.finditer(text):
        phrase = m.group(1).lower().strip()
        if skip.search(phrase):
            continue
        # Stop at the next connective: "no metal blades or dark wood" is two.
        for part in re.split(r"\bor\b|\band\b|,", phrase):
            part = part.strip(" .")
            # "dark wood blades" names the finish "dark wood"; the noun on the
            # end is what it is attached to, not part of its name.
            part = re.sub(r"\s+(?:blades?|finish(?:es)?|colou?rs?|fans?|"
                          r"looking|ones?)\b.*$", "", part).strip()
            # A bare shade is not an exclusion: "dark" alone rules out nothing.
            if part in SHADES or len(part) < 3:
                continue
            if not part:
                continue
            words = part.split()
            ctrl = next((c for c, al in CONTROLS.items()
                         if any(a in part for a in al)), None)
            if ctrl:
                ctrls.append(ctrl)
                continue
            for canon, aliases in MATERIALS.items():
                if any(a in part for a in aliases):
                    shade = next((s for s in SHADES if s in part), "")
                    if shade:
                        fins.append(part if len(words) <= 3 else
                                    f"{shade} {aliases[0]}")
                    else:
                        mats.append(canon)
                    break
            else:
                if 0 < len(words) <= 3 and words[0] not in ("light", "lights"):
                    fins.append(part)
    return (list(dict.fromkeys(mats)), list(dict.fromkeys(fins)),
            list(dict.fromkeys(ctrls)))


def _split(question: str) -> list[str]:
    parts: list[str] = []
    for sent in SENTENCE.split(question.strip()):
        for clause in CLAUSE.split(sent):
            clause = clause.strip(" ,.")
            if len(clause) > 2:
                parts.append(clause)
    return parts or [question.strip()]


def _locate(parts: list[str], *patterns) -> str:
    """The clause a sub-intent came from, so the span is the part not the whole."""
    for p in parts:
        pl = p.lower()
        for pat in patterns:
            if pat is None:
                continue
            if isinstance(pat, str):
                if pat in pl:
                    return p
            elif pat.search(pl):
                return p
    return parts[0] if parts else ""


def decompose(question: str) -> Decomposition:
    q = question.strip()
    low = q.lower()
    parts = _split(q)
    d = Decomposition(question=q)

    # ---- 1. space and physics -----------------------------------------
    area = None
    dims = DIMS.search(low)
    if dims:
        area = int(dims.group(1)) * int(dims.group(2))
    elif AREA.search(low):
        area = int(AREA.search(low).group(1))

    ceil = None
    mc = CEILING.search(low)
    if mc:
        ceil = float(next(g for g in mc.groups() if g))

    sloped = bool(SLOPED.search(low))
    if area or ceil is not None:
        slots: dict[str, Any] = {}
        note = []
        if area:
            band = recommended_sweep(area)
            slots["room_sqft"] = area
            slots["recommended_sweep_in"] = [band["min_in"], band["max_in"]]
            note.append(f"{area} sq ft falls in the {band['min_in']}-"
                        f"{band['max_in']} inch band ({band['label']}).")
            if band.get("multi_fan"):
                note.append("Above 280 sq ft the guide allows two fans spaced "
                            "apart instead of one very large one.")
        if ceil is not None:
            rod = downrod_for(ceil, sloped)
            slots["ceiling_ft"] = ceil
            slots.update(rod)
            note.append(rod.get("note", f"{ceil:g} ft ceiling: "
                                        f"{rod['downrod_in'][0]}-"
                                        f"{rod['downrod_in'][1]} inch rod."))
        if sloped:
            slots["sloped_ceiling"] = True
        d.sub_intents.append(SubIntent("sizing_physics", _locate(parts, DIMS, AREA, CEILING), slots, " ".join(note)))

    if FALSE_CEILING.search(low):
        d.sub_intents.append(SubIntent(
            "false_ceiling", _locate(parts, FALSE_CEILING), {"false_ceiling": True},
            "A fan recessed in a tray needs 18 inches from blade tip to any "
            "wall, and the same above, or it starves for intake."))

    # ---- 2. catalogue filters -----------------------------------------
    filt: dict[str, Any] = {}
    if (m := PRICE_MAX.search(low)):
        filt["max_price"] = _money(m.group(1), m.group(2))
    if (m := PRICE_MIN.search(low)):
        filt["min_price"] = _money(m.group(1), m.group(2))
    sweeps = [int(s) for s in SWEEP.findall(low) if 10 <= int(s) <= 120]
    if sweeps:
        filt["sweeps"] = sorted(set(sweeps))
    if BLDC.search(low):
        filt["motor_types"] = ["BLDC"]
    elif AC_MOTOR.search(low):
        filt["motor_types"] = ["AC"]
    if QUIET.search(low):
        filt.setdefault("features", []).append("quiet")
    if (m := CFM_REQ.search(low)):
        filt["min_cfm"] = int(m.group(1).replace(",", ""))
    _, _, _ruled_out = _negated_terms(low)
    for name, pat in FEATURE_WORDS.items():
        if not re.search(pat, low) or _is_negated(low, name):
            continue
        if name.replace("_", " ") in _ruled_out:
            continue                    # "no pull chain" is not a request for one
        filt.setdefault("features", []).append(name)
    if filt:
        d.sub_intents.append(SubIntent("catalog_filter", _locate(parts, PRICE_MAX, PRICE_MIN, BLDC, AC_MOTOR, QUIET), filt))

    # ---- 3. exclusions -------------------------------------------------
    mats, fins, ctrls = _negated_terms(low)
    if mats or fins or ctrls:
        neg: dict[str, Any] = {}
        if mats:
            neg["excluded_materials"] = mats
        if fins:
            neg["excluded_finishes"] = fins
        if ctrls:
            neg["excluded_controls"] = ctrls
        d.sub_intents.append(SubIntent("negative_filter", _locate(parts, NEGATION), neg))

    # ---- 4. installation ----------------------------------------------
    inst: dict[str, Any] = {}
    if DOWNROD_ASK.search(low):
        inst["asks_downrod"] = True
    if DAMP.search(low):
        inst["damp_location"] = True
    if JUNCTION.search(low):
        inst["structural"] = True
    if sloped:
        inst["sloped_ceiling"] = True
    if inst:
        d.sub_intents.append(SubIntent(
            "installation", _locate(parts, DOWNROD_ASK, DAMP, JUNCTION, SLOPED), inst,
            "Damp locations want IP44 and up; a sloped ceiling wants an "
            "adapter; structural load is a question for a person."))

    # ---- 5. comparison --------------------------------------------------
    if COMPARE.search(low):
        names = [w for w in MODEL_HINT.findall(q)
                 if w.lower() not in _STOP_CAPS]
        d.sub_intents.append(SubIntent("comparison", _locate(parts, COMPARE),
                                       {"model_names": names[:3]}))

    if not d.sub_intents:
        d.sub_intents.append(SubIntent("general", q, {}))

    d.retrieval_keys = _retrieval_keys(d)
    return d


_STOP_CAPS = {"i", "my", "we", "what", "which", "the", "a", "an", "is", "are",
              "can", "do", "does", "how", "and", "but", "for", "with", "it",
              "fan", "fans", "please", "recommend", "compare", "cfm", "bldc",
              "ac", "led", "ip"}


def _is_negated(text: str, feature: str) -> bool:
    """Is this feature the thing they said they did NOT want?"""
    for m in NEGATION.finditer(text):
        if feature.replace("_", " ") in m.group(1).lower():
            return True
    return False


def _retrieval_keys(d: Decomposition) -> list[str]:
    """Short strings the retriever can search on."""
    keys: list[str] = []
    s = d.slots()
    if s.get("room_sqft"):
        keys.append(f"{s['room_sqft']} sq ft room")
    if s.get("recommended_sweep_in"):
        lo, hi = s["recommended_sweep_in"]
        keys.append(f"{lo}-{hi} inch sweep")
    if s.get("ceiling_ft"):
        keys.append(f"{s['ceiling_ft']:g} ft ceiling downrod")
    if s.get("sloped_ceiling"):
        keys.append("sloped ceiling mounting")
    if s.get("motor_types"):
        keys.append(f"{s['motor_types'][0]} motor")
    for f in s.get("features", []):
        keys.append(f.replace("_", " "))
    if s.get("max_price"):
        keys.append(f"under Rs {int(s['max_price']):,}")
    for m in s.get("excluded_materials", []) + s.get("excluded_finishes", []):
        keys.append(f"not {m}")
    if s.get("damp_location"):
        keys.append("damp rated outdoor fan")
    for n in s.get("model_names", []):
        keys.append(n)
    return list(dict.fromkeys(keys))


if __name__ == "__main__":
    import json
    demo = ("My living room is 20x15 ft with a 12 ft slanted ceiling. I need a "
            "quiet BLDC fan under Rs 40,000, but I don't want dark wood or "
            "metal blades. What downrod size and models do you recommend?")
    print(json.dumps(decompose(demo).to_dict(), indent=1))
