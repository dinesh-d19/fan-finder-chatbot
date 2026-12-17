"""Catalog loading, canonicalisation and the deterministic filter engine.

The bot never asks the LLM for product facts. The LLM only turns a question into
a filter; everything below answers that filter from the extracted catalog, so a
product/price/spec can never be hallucinated and a list is always complete.
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path

DATA = Path(__file__).parent / "data"
CATALOG_PATH = DATA / "catalog.json"

# --- canonical room vocabulary -----------------------------------------------
# "Best suited for" is free text on the Shopify side ("Small Bedrooms",
# "Compact Bedrooms", "Bedrooms" ...). These rules collapse it to a fixed set
# the LLM is allowed to filter on. Adding a rule here is how you teach the bot
# a new room word.
ROOM_RULES: list[tuple[str, str]] = [
    # Every pattern is word-anchored. Without \b, "suitable" matched table,
    # "shall" matched hall and "display" matched play -- a whole class of
    # confident wrong answers.
    ("bedroom",    r"\bbedroom|\bguest room|\bmaster bedroom"),
    ("living",     r"\bliving|\blounge|\bhalls?\b|\bdrawing room|\bfamily room|"
                   r"\bopen (floor|concept|plan)|\bgreat room"),
    ("dining",     r"\bdining"),
    ("study",      r"\bstudy\b|\boffice\b|reading (room|corner|nook)|work ?space|"
                   r"home ?office"),
    ("kitchen",    r"\bkitchen|\bpantry\b"),
    ("kids",       r"\bkids?\b|\bchild|\bnursery\b|\bplay ?room"),
    ("studio",     r"\bstudio"),
    ("dressing",   r"\bdressing|\bwalk-?in\b|\bwardrobe"),
    ("foyer",      r"\bfoyer|\bentry\b|\bentrance|\bcorridor|\bhallway|\bpassage|"
                   r"\bstair"),
    ("outdoor",    r"\bbalcon|\boutdoor|\bpatio\b|\bterrace|\bverandah?\b|\bgazebo|"
                   r"\bporch\b|\bgarden|semi-?open"),
    ("bathroom",   r"\bbath\b|\bbathroom|\bwashroom"),
    ("commercial", r"\bcafe\b|\bcafé|\brestaurant|\bboutique|\bshowroom|\bretail\b|"
                   r"\bhotel|\blobby\b|\bsalon\b|\bclinic|\bcommercial|\bresort|"
                   r"\bbanquet|\breception"),
    ("compact",    r"\bsmall\b|\bcompact\b|\bcozy\b|\bcosy\b|\bpetite\b"),
    ("large",      r"\blarge\b|\bbig\b|\bspacious\b|high[- ]ceiling|double[- ]height|"
                   r"\bgrand\b|\bexpansive\b|open space"),
    ("theatre",    r"\btheatre|\btheater|\bmedia room|home theat"),
    ("utility",    r"\butility\b|\blaundry\b|\bgarage\b|\bstore ?room"),
    ("villa",      r"\bvillas?\b|\bfarmhouse|\bbungalow"),
    ("suite",      r"\bsuite"),
]

ROOMS = [name for name, _ in ROOM_RULES]

# Extras stated in the feature copy that customers actually ask for.
EXTRA_RULES = [
    ("multicolour", r"multi[- ]?colou?r|rgb|colour chang|color chang|dual colou?r led"),
    ("dimmable",    r"dimm"),
    ("speaker",     r"speaker|audio|music"),
    ("reversible",  r"reversible|summer[/ ]winter"),
    ("anti_dust",   r"anti[- ]?dust|dust ?proof|easy[- ]to[- ]remove panel"),
    ("retractable", r"retractable|retracting"),
    ("oscillating", r"oscillat|360\s*°|360\s*degree|multi[- ]angle|3d rotation"),
    ("quiet",       r"whisper[- ]?quiet|silent"),
    ("wooden",      r"wood grain|wooden blade|natural wood|solid wood"),
]
EXTRAS = [n for n, _ in EXTRA_RULES]

# What kind of fan it is. Derived from the title and Shopify product type --
# customers ask for "an exhaust fan" or "a wall fan", which is not a room,
# a feature or a price.
CATEGORY_RULES = [
    ("exhaust",   r"\bexhaust"),
    ("wall",      r"\bwall"),
    ("pedestal",  r"\btripod|\bpedestal|\bstanding fan|\bstand fan"),
    ("recessed",  r"\brecessed"),
    ("hugger",    r"\bhugger|low[- ]ceiling"),
    ("fandelier", r"\bfandelier|\bchandelier"),
    ("outdoor",   r"\boutdoor|\bgarden"),
    ("smart",     r"\bsmart"),
    ("twin",      r"twinz|twin "),
]
# "table" is recognised so the bot can answer honestly that we have none,
# rather than pretending not to understand the question.
CATEGORIES = [n for n, _ in CATEGORY_RULES] + ["ceiling", "table"]


def categories_of(r: dict) -> list[str]:
    title = r.get("title", "").lower()
    out = {n for n, pat in CATEGORY_RULES if re.search(pat, title)}
    if r.get("type") == "Ceiling Fans":
        out.add("ceiling")
    return sorted(out)

# How each canonical room reads back to a customer.
ROOM_LABELS = {
    "bedroom": "bedroom", "living": "living room", "dining": "dining room",
    "study": "study or office", "kitchen": "kitchen", "kids": "kids' room",
    "studio": "studio", "dressing": "dressing room", "foyer": "foyer or hallway",
    "outdoor": "balcony or outdoor space", "bathroom": "bathroom",
    "commercial": "commercial space", "compact": "compact room",
    "large": "large or high-ceilinged room", "theatre": "home theatre",
    "utility": "utility room", "villa": "villa or farmhouse", "suite": "suite",
}

# Phrases that appear in "Best suited for" but are not rooms.
STYLE_PAT = (
    r"art deco|minimalist|heritage|timeless|transitional|eclectic|designer|artistic|"
    r"modern classic|classic modern|nature-inspired|wood-centric|glamorous|romantic|"
    r"sophisticated|bold interior|curated luxury|contemporary den|formal|calm|wellness|"
    r"smart home|statement|music"
)
CEILING_PAT = r"ceiling|gypsum|pop|tile|wooden$|concrete|false ceiling"


def canon_rooms(phrases) -> list[str]:
    out: set[str] = set()
    for ph in phrases:
        low = ph.lower()
        for name, pat in ROOM_RULES:
            if re.search(pat, low):
                out.add(name)
    return sorted(out)


def _classify(phrase: str) -> str:
    low = phrase.lower()
    if re.search(CEILING_PAT, low) and not re.search(r"bedroom|living|kitchen|dining", low):
        return "ceiling"
    if canon_rooms([phrase]):
        return "room"
    if re.search(STYLE_PAT, low):
        return "style"
    return "other"


def _sweeps_mm(text: str) -> list[int]:
    """'1321 mm - (52'') ; 508 mm - (20")' -> [1321, 508]

    Recessed and exhaust units list a BOX instead ("603 mm x 603 mm x 190 mm",
    "194 x 194 mm"). Reading those as sweeps made the catalogue claim a 7-inch
    fan, and any "smallest fan" answer was wrong by a factor of three.
    """
    t = text or ""
    if re.search(r"\d\s*(?:mm)?\s*[x\u00d7]\s*\d", t, re.I):
        return []
    return [int(m) for m in re.findall(r"(\d{3,4})\s*(?:mm|MM)", t)]


def _mark_new(rows: list[dict], count: int = 12) -> None:
    """Flag the most recent arrivals, computed fresh on every load.

    A date window does not work here: 112 of the 137 products were published in
    one bulk launch, so any window wide enough to catch this year's arrivals
    swallows the launch too and calls 105 fans "new". Ranking by publish date
    and taking the newest handful is stable whatever the release pattern, and
    it needs nobody to remember to clear a flag.
    """
    from datetime import datetime, timedelta, timezone

    def when(r):
        try:
            return datetime.fromisoformat(str(r.get("published_at") or "")
                                          .replace("Z", "+00:00"))
        except ValueError:
            return None

    for r in rows:
        r["is_new"] = False
    dated = [(d, r) for d, r in ((when(r), r) for r in rows) if d]
    if not dated:
        return
    dated.sort(key=lambda p: p[0], reverse=True)
    # Nothing counts as new if the whole catalogue has been static for a year:
    # better to say "no new arrivals" than to call an 18-month-old fan new.
    fresh_enough = datetime.now(timezone.utc) - timedelta(days=365)
    for d, r in dated[:count]:
        if d >= fresh_enough:
            r["is_new"] = True


def motor_is_bldc(title: str, motor: str, text_says_bldc: bool) -> bool:
    """Is this a BLDC fan? The name first, then the motor spec, then the prose.

    The flag used to be "does the word BLDC appear on the page". Ten fans
    whose motor spec reads "DC 153 x 15 mm" never say BLDC in so many words
    and were listed as AC -- Cowboy's page even calls it an "AC motor" in the
    feature list. Vienna AC and Race AC went the other way: they mention the
    BLDC sibling, so they were listed as BLDC.
    """
    if re.search(r"\b(?:BL)?DC\b", title or ""):
        return True
    if re.search(r"\bAC\b", title or ""):
        return False
    m = (motor or "").strip().upper()
    # "DC24VA" (Buddy) is a 24 V DC motor written without a space.
    if re.match(r"(?:BL)?DC(?:\b|\d)", m):
        return True
    if re.match(r"AC\b", m):
        return False
    return bool(text_says_bldc)


def _enrich(r: dict) -> dict:
    raw = [x.strip() for x in (r.get("rooms") or "").split(";") if x.strip()]
    r["rooms_raw"] = raw
    r["room_tags"] = canon_rooms([p for p in raw if _classify(p) == "room"])
    r["is_bldc"] = motor_is_bldc(
        r.get("title", ""), r.get("motor", ""),
        bool(r.get("is_bldc"))
        or bool(re.search(r"\bdc motor\b", (r.get("features") or "").lower())))
    r["ceiling_note"] = "; ".join(p for p in raw if _classify(p) == "ceiling")
    r["style_note"] = "; ".join(p for p in raw if _classify(p) == "style")
    # Shopify option ordering is not consistent across products: Apollo puts its
    # wattage in option2, the sweep column. A "30W" sweep is a wattage.
    if re.fullmatch(r"[\d;\s]*\d\s*w[\s;]*", str(r.get("sweeps", "")), re.I):
        if not str(r.get("watts") or "").strip():
            r["watts"] = r["sweeps"]
        r["sweeps"] = ""
        for v in r.get("variants") or []:
            if re.fullmatch(r"\s*\d+\s*w\s*", str(v.get("sweep") or ""), re.I):
                v["watt"], v["sweep"] = v["sweep"], ""
    r["image"] = display_image(r.get("image", ""))
    r["sweep_mm"] = _sweeps_mm(r.get("sweeps", ""))
    r["watt_values"] = [int(m) for m in re.findall(r"(\d{1,3})\s*w", str(r.get("watts", "")), re.I)]
    # is_new is derived in load(), from the publish dates across the whole
    # catalogue -- a fan should not stay "new" forever, and a hardcoded flag
    # in the snapshot goes stale the moment nobody remembers to clear it.
    r["categories"] = categories_of(r)
    parts = re.split(r"\s*[-\u2013\u2014]\s*", r["title"], maxsplit=1)
    r["series"] = parts[1].strip().lower() if len(parts) == 2 else ""
    # Connectivity lives in the feature/accessory copy, not in a field of its own.
    blob = " ".join(str(r.get(k, "")) for k in
                    ("features", "accessories", "moodboards")).lower()
    r["extras"] = sorted(n for n, pat in EXTRA_RULES if re.search(pat, blob))
    r["connectivity"] = sorted(
        ({"bluetooth"} if re.search(r"blue ?tooth", blob) else set())
        | ({"smart_home"} if re.search(r"smart ?home|alexa|google home|voice", blob) else set())
    )
    r["published_at"] = r.get("published_at", "")
    # The blade count is free text on Shopify and takes several shapes:
    #   "3"  "5 Nos."  "4 x 2" (twin motor)  "56'' - 6 blades | 44''- 4 blades"
    # Taking the first number read 56 blades off that last one and answered it
    # with a straight face. Prefer a number that is explicitly labelled as
    # blades; fall back to a bare number only if it is a plausible count.
    raw = str(r.get("blades") or "")
    twin = re.fullmatch(r"\s*(\d{1,2})\s*[x*]\s*\d\s*", raw)   # "4 x 2" = 4 per motor
    if twin:
        labelled = [int(twin.group(1))]
    else:
        labelled = [int(n) for n in
                    re.findall(r"(\d{1,2})\s*(?:nos\.?|blades?)\b", raw, re.I)]
        if not labelled:
            labelled = [int(n) for n in re.findall(r"\d{1,2}", raw)]
    counts = sorted({n for n in labelled if 1 <= n <= 24})
    r["blade_counts"] = counts            # a fan can vary by size
    r["blades_n"] = counts[0] if counts else None
    r["blades_note"] = raw if len(counts) > 1 or "x" in raw.lower() else ""
    return r


# Words that describe a finish without naming one. "Dark walnut" and "walnut"
# should both find the walnut fans; "dark" on its own should find nothing.
_FINISH_MODIFIER = {
    "dark", "light", "matte", "matt", "glossy", "gloss", "wood", "wooden",
    "finish", "finished", "natural", "deep", "rich", "shade", "tone",
    "colour", "color", "coloured", "colored", "blade", "blades", "premium",
}


def sweep_inventory(rows: list[dict]) -> list[int]:
    """Every distinct sweep we stock, in inches, ascending.

    "What sizes do you have" is a question about the catalogue as a whole, not
    about any one fan, so it cannot be answered by matching a model name. Read
    off the real variants rather than a hand-kept list, which goes stale the
    first time a fan is added.
    """
    sizes: set[int] = set()
    for r in rows:
        for mm in r.get("sweep_mm") or []:
            sizes.add(round(mm / 25.4))
    return sorted(sizes)


def models_with_multiple_sweeps(rows: list[dict]) -> list[tuple[str, list[int]]]:
    """Fans sold in more than one size, with the sizes, by name."""
    out = []
    for r in rows:
        inches = sorted({round(mm / 25.4) for mm in (r.get("sweep_mm") or [])})
        if len(inches) > 1:
            out.append((short_name(r["title"]), inches))
    return sorted(out, key=lambda t: (-len(t[1]), t[0]))


def models_offering_sizes(rows: list[dict], wanted: list[int],
                          tol: int = 1) -> list[tuple[str, list[int]]]:
    """Fans available in ALL of the requested sizes.

    "Which model comes in 20 and 24 inches" asks for one fan sold in both, not
    for everything between 20 and 24 -- a range search answers a different
    question and looks right, which is worse.
    """
    out = []
    for r in rows:
        inches = sorted({round(mm / 25.4) for mm in (r.get("sweep_mm") or [])})
        if all(any(abs(i - w) <= tol for i in inches) for w in wanted):
            out.append((short_name(r["title"]), inches))
    return sorted(out, key=lambda t: t[0])


def finish_inventory(rows: list[dict]) -> list[str]:
    """Every distinct finish we stock, tidied and sorted."""
    seen: set[str] = set()
    for r in rows:
        for field in ("colors", "blade_colour"):
            for chunk in re.split(r"[;|/]", str(r.get(field) or "")):
                name = " ".join(chunk.split()).strip(" .,-")
                if 2 < len(name) < 30 and not name.isdigit():
                    seen.add(name.title())
    return sorted(seen)


# Blades that ARE wood, against blades that only look it. "Wooden" in the
# finish name is a colour; the material field is what says whether there is
# any timber in the blade.
REAL_WOOD = re.compile(r"\bwood\b|\bwooden\b|plywood|timber|\bcane\b|rattan")


def wood_split(rows: list[dict]) -> tuple[list[str], list[str]]:
    """(genuine timber blades, blades finished to look like wood)."""
    real, lookalike = [], []
    for r in rows:
        mat = str(r.get("blade_material") or "").lower()
        finish = (str(r.get("blade_colour") or "") + " "
                  + str(r.get("colors") or "")).lower()
        name = short_name(r["title"])
        if REAL_WOOD.search(mat):
            real.append(name)
        elif REAL_WOOD.search(finish) or "wood" in str(r.get("series") or "").lower():
            lookalike.append(name)
    return sorted(set(real)), sorted(set(lookalike))


def _colour_hit(haystack: str, colour: str) -> bool:
    # The catalogue is spelt British; customers are not.
    colour = colour.replace("gray", "grey")
    """Does this fan come in the finish the customer asked for?

    Customers name finishes loosely. "Dark teak" and "coffee wood" are not
    catalogue strings, but "teak" and "coffee" are, so a plain substring test
    finds nothing and the fan looks unavailable. Try the phrase as given, then
    all of its words, then the distinctive words with generic modifiers
    ("dark", "wood", "matte") dropped.

    Alternatives are separated by "|", so "dark teak or coffee wood" asks for
    either one.
    """
    hay = haystack.lower()
    for alt in colour.lower().split("|"):
        alt = alt.strip()
        if not alt:
            continue
        if alt in hay:
            return True
        words = re.findall(r"[a-z]{3,}", alt)
        if len(words) < 2:
            continue
        if all(w in hay for w in words):
            return True
        core = [w for w in words if w not in _FINISH_MODIFIER]
        if core and all(w in hay for w in core):
            return True
    return False


class Catalog:
    """Thread-safe holder so sync.py can hot-swap the snapshot atomically."""

    def __init__(self, path: Path = CATALOG_PATH):
        self.path = path
        self._lock = threading.Lock()
        self.rows: list[dict] = []
        self.colour_words: set[str] = set()
        self.colour_pairs: set[str] = set()
        self.model_words: set[str] = set()
        self.load()

    def load(self) -> int:
        rows = [_enrich(r) for r in json.loads(self.path.read_text())]
        _mark_new(rows)
        words: set[str] = set()
        for r in rows:
            for field in ("colors", "blade_colour", "housing"):
                words |= set(re.findall(r"[a-z]{3,}", str(r.get(field, "")).lower()))
        pairs: set[str] = set()
        for r in rows:
            for field in ("colors", "blade_colour", "housing"):
                for chunk in re.split(r"[;|/]", str(r.get(field, "")).lower()):
                    ws = re.findall(r"[a-z]{3,}", chunk)
                    for a, b in zip(ws, ws[1:]):
                        pairs.add(f"{a} {b}")
        with self._lock:
            self.rows = rows
            self.colour_pairs = pairs
            # "Maple" and "Cherry" are both fans and finishes. Knowing which
            # words are model names lets the router prefer the model.
            # Whole names only. Splitting them pulled "white" out of "White
            # Knight" and "dark" out of "Dark Knight", which then stopped
            # working as colour cues.
            self.model_words = {short_name(r["title"]).lower() for r in rows}
            # Only these are real finishes. Anything else the model calls a
            # "colour" is invented and must not silently return zero results.
            # Customers write "gray"; the catalogue says "grey".
            if "grey" in words:
                words.add("gray")
            self.colour_words = words - {"blade", "blades", "colour", "colours",
                                         "finish", "light", "and", "with"}
        return len(rows)

    def __len__(self) -> int:
        return len(self.rows)

    def search(
        self,
        room: str | None = None,
        has_pullchain: bool | None = None,
        remote: str | None = None,
        light: str | None = None,
        is_bldc: bool | None = None,
        summer_winter: bool | None = None,
        price_min: float | None = None,
        price_max: float | None = None,
        sweep_min_mm: int | None = None,
        sweep_max_mm: int | None = None,
        series: str | None = None,
        material: str | None = None,
        blades: int | None = None,
        blades_min: int | None = None,
        watt_max: int | None = None,
        watt_min: int | None = None,
        product_type: str | None = None,
        is_new: bool | None = None,
        colour: str | None = None,
        colour_not: str | None = None,
        extra_not: str | None = None,
        material_not: str | None = None,
        cfm_min: int | None = None,
        category: str | None = None,
        connectivity: str | None = None,
        extra: str | None = None,
        text: str | None = None,
        sort: str = "price_asc",
        limit: int = 12,
    ) -> tuple[list[dict], int]:
        """Returns (page_of_results, total_matches). Pure data — no LLM."""
        with self._lock:
            rows = list(self.rows)

        out = []
        for r in rows:
            if room is not None and room not in r["room_tags"]:
                continue
            if has_pullchain is not None and bool(r["has_pullchain"]) != has_pullchain:
                continue
            if remote is not None:
                # "No remote" means none in the box, which is true of the
                # fans marked 'none' AND the ones where it is an optional
                # add-on. Matching only 'none' would hide 25 fans that also
                # ship without one.
                if remote == "none":
                    if r["remote"] == "included":
                        continue
                elif r["remote"] != remote:
                    continue
            if light is not None and r["light"] != light:
                continue
            if is_bldc is not None and bool(r["is_bldc"]) != is_bldc:
                continue
            if summer_winter is not None and bool(r["summer_winter"]) != summer_winter:
                continue
            if price_max is not None and r["price_min"] > price_max:
                continue
            if price_min is not None and r["price_max"] < price_min:
                continue
            if series is not None and series not in (r.get("series") or ""):
                continue
            if material is not None:
                hay = (str(r.get("blade_material") or "") + " "
                       + str(r.get("blade_colour") or "")).lower()
                if material.lower() not in hay:
                    continue
            if blades is not None and blades not in (r.get("blade_counts") or []):
                continue
            if blades_min is not None and max(r.get("blade_counts") or [0]) < blades_min:
                continue
            if watt_max is not None and not any(w <= watt_max for w in r["watt_values"]):
                continue
            if watt_min is not None and not any(w >= watt_min for w in r["watt_values"]):
                continue
            if product_type is not None and r["type"].lower() != product_type.lower():
                continue
            if is_new is not None and bool(r["is_new"]) != is_new:
                continue
            if category is not None and category not in r["categories"]:
                continue
            if connectivity is not None and connectivity not in r["connectivity"]:
                continue
            if extra is not None and extra not in r["extras"]:
                continue
            if colour_not is not None and _colour_hit(
                r.get("colors", "") + " " + r.get("blade_colour", "") + " "
                + r.get("housing", "") + " " + r.get("blade_material", ""),
                colour_not,
            ):
                continue
            if extra_not is not None and extra_not in r["extras"]:
                continue
            # "I don't want wood blades" has to exclude the fans whose blades
            # ARE wood, which is the material field -- the wooden "extra" only
            # marks the ones tagged that way.
            if material_not is not None:
                hay = (str(r.get("blade_material") or "") + " "
                       + str(r.get("blade_colour") or "")).lower()
                if any(m and m in hay for m in material_not.lower().split("|")):
                    continue
            if colour is not None and not _colour_hit(
                r.get("colors", "") + " " + r.get("blade_colour", "") + " "
                + r.get("housing", "") + " " + r.get("blade_material", ""),
                colour,
            ):
                continue
            # Airflow is recorded, so "over 8,000 CFM" is a real filter and
            # not a question we have to decline.
            if cfm_min is not None and _cfm_of(r) < cfm_min:
                continue
            # ONE size has to fit the whole window. Checked separately, Hugger
            # (28" and 52") passed "32 to 42 inch": the 52" cleared the floor
            # and the 28" the ceiling, though neither size fits.
            if sweep_min_mm is not None or sweep_max_mm is not None:
                lo = sweep_min_mm if sweep_min_mm is not None else 0
                hi = sweep_max_mm if sweep_max_mm is not None else 10**6
                if not any(lo <= s <= hi for s in r["sweep_mm"]):
                    continue
            if text:
                hay = " ".join(
                    str(r.get(k, "")) for k in ("title", "features", "accessories", "rooms", "moodboards")
                ).lower()
                if text.lower() not in hay:
                    continue
            out.append(r)

        keys = {
            "price_asc": lambda x: x["price_min"],
            "price_desc": lambda x: -x["price_min"],
            # By the name people see. The full title sorted "Invento – Recessed"
            # after "Invento Slim LED", because an en dash sorts after letters.
            "name": lambda x: (short_name(x["title"]).casefold(), x["title"].casefold()),
            "newest": lambda x: x.get("published_at", ""),
            "sweep_asc":  lambda x: min(x["sweep_mm"]) if x["sweep_mm"] else 10**6,
            "sweep_desc": lambda x: -(max(x["sweep_mm"]) if x["sweep_mm"] else 0),
            "airflow_desc": lambda x: -_cfm_of(x),
            # "Sort by lowest power consumption" is a real request, and the
            # wattage is recorded.
            "watt_asc": lambda x: min(x.get("watt_values") or [9999]),
        }
        if sort == "newest":
            out.sort(key=keys["newest"], reverse=True)
            return out[:limit], len(out)
        out.sort(key=keys.get(sort, keys["price_asc"]))
        return out[:limit], len(out)


def short_name(title: str) -> str:
    """"Swan- Simply Modern" -> "Swan".

    Titles separate the model from the range with a dash, but the spacing is
    inconsistent ("A - B", "A- B", "A – B"). Splitting on " - " alone left 17
    products with no usable short name, so asking for them by name failed.
    """
    return re.split(r"\s*[-\u2013\u2014]\s*", title, maxsplit=1)[0].strip()


def _levenshtein_ratio(a: str, b: str) -> float:
    """Edit-distance similarity, 0..1.

    difflib measures matching BLOCKS, which punishes a transposition or a
    stray character in the middle of a short name harder than it should:
    "s;asa" -> "sasa" against "salsa" is one insertion, but the blocks break
    either side of it. Levenshtein counts the edits, so the two metrics fail
    on different inputs and taking the better of them catches more real typos
    without loosening the threshold.
    """
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1,          # deletion
                           cur[j - 1] + 1,       # insertion
                           prev[j - 1] + (ca != cb)))   # substitution
        prev = cur
    return 1 - prev[-1] / max(len(a), len(b))


def name_score(query: str, model: str, title: str = "", allow_fuzzy: bool = True) -> int:
    """How well a typed name matches one model. THE single scoring rule.

    This used to exist twice -- once here and once inside best_name_match --
    and the two drifted apart: the picker chose "chtri" for Chatri using
    parenthetical-stripped names, then the lookup rescored it without that and
    returned nothing, so the fan was unreachable. One function, one answer.
    """
    import difflib

    q = query.strip().lower()
    model = model.strip().lower()
    # Strip punctuation people hit by accident next to letters -- ";" for "l",
    # "," for "m". The parser normally does this upstream, but the resolver
    # must not depend on being called through it.
    q = re.sub(r"[;:,.'\"/\\|!?()\[\]{}_*&^%$#@~`+=<>]+", "", q)
    q = re.sub(r"\s+", " ", q).strip()
    if not q or not model:
        return 0

    # "Chatri (Orion)" is typed as "chatri" far more often than in full.
    variants = {model}
    bare = re.sub(r"\s*\([^)]*\)", "", model).strip()
    if bare:
        variants.add(bare)
    variants.add(model.replace(" ", ""))
    if bare:
        variants.add(bare.replace(" ", ""))

    best = 0
    for m in variants:
        if m == q or m == q.replace(" ", ""):
            best = max(best, 100)
            continue
        # Same name, words reordered: "cherry mini" IS "Mini Cherry".
        if " " in q and sorted(q.split()) == sorted(m.split()):
            best = max(best, 100)
            continue
        if title and title.strip().lower() == q:
            best = max(best, 99)
            continue
        if (len(q) >= 4 and len(q) >= 0.5 * len(m) and len(m) >= 0.7 * len(q)
                and (m.startswith(q) or q.startswith(m))):
            # A prefix must be a substantial part of the name -- otherwise
            # "car" would claim "Caribbean" and "pet" would claim "Pegasus".
            best = max(best, 90)
            continue
        if len(q) >= 4 and q in m:
            # Matching ONE word of a two-word name is weaker evidence than
            # approximately matching the whole thing: "knight" is inside both
            # Knights, and scoring it 80 let it beat "drak knight".
            best = max(best, 80 if len(q) >= 0.6 * len(m) else 62)
            continue
        if not allow_fuzzy:
            continue
        # tolerate misspellings, word order ("cherry mini" -> Mini Cherry) and
        # words run together or split oddly ("dak nit" -> Dark Knight)
        sort_q = " ".join(sorted(q.split()))
        sort_m = " ".join(sorted(m.split()))
        best = max(best, int(max(
            difflib.SequenceMatcher(None, q, m).ratio(),
            difflib.SequenceMatcher(None, sort_q, sort_m).ratio(),
            difflib.SequenceMatcher(None, q.replace(" ", ""), m.replace(" ", "")).ratio(),
            _levenshtein_ratio(q, m),
            _levenshtein_ratio(q.replace(" ", ""), m.replace(" ", "")),
        ) * 70))

    if best < 62 and title and len(q) >= 4 and q in title.lower():
        # Only the SERIES suffix matched -- "Polo - Hugger (Low-Ceiling) Fans"
        # is not a fan called Hugger. Below a decent misspelling of a real name.
        best = 62
    return best


# Product shots are 3000x3750 with a fixed layout: blank margin, the fan, the
# model name and tagline, then a large dead gap and a Acme logo band. The
# bottom third is furniture, and inside a card it shrank the fan to a stamp.
# Cropping to the top 64% keeps fan + name + tagline, drops the gap and the
# logo, and turns a 0.80:1 portrait into a 1.25:1 landscape -- 56% wider on
# screen at the same banner height, and a smaller download.
IMAGE_CROP = "_720x576_crop_top"


def display_image(url: str) -> str:
    """The product shot cropped to its artwork, sized for a card."""
    if not url or "cdn.shopify.com" not in url:
        return url
    if "_crop_" in url:
        return url
    # strip any size Shopify already applied, then ask for the crop
    url = re.sub(r"_\d+x\d*(?=\.(?:jpg|jpeg|png|webp))", "", url, count=1)
    return re.sub(r"\.(jpg|jpeg|png|webp)", IMAGE_CROP + r".\1", url, count=1)


def _cfm_of(r: dict) -> int:
    """Airflow as a number, for ordering by how much air a fan actually moves."""
    m = re.search(r"(\d[\d,]*)\s*cfm", str(r.get("airflow") or ""), re.I)
    return int(m.group(1).replace(",", "")) if m else 0


def find_by_name(rows: list[dict], name: str, limit: int = 5, min_score: int = 45) -> list[dict]:
    """Look a fan up by model name. Customers type 'Salsa', not the full title."""
    q = name.strip().lower()
    if not q:
        return []
    scored = [(name_score(q, short_name(r["title"]), r["title"]), r) for r in rows]
    scored = [(s, r) for s, r in scored if s >= min_score]
    scored.sort(key=lambda x: (-x[0], x[1]["price_min"]))
    # A clear winner is a winner. Without this, asking about "Hugger" answered
    # for Hugger, Polo and Aari at once because all three carry the series name.
    if scored:
        best = scored[0][0]
        scored = [(s, r) for s, r in scored if s >= best - 8]
    return [r for _, r in scored[:limit]]


def detail(r: dict) -> dict:
    """Everything we know about one fan, for a 'tell me about X' answer."""
    d = card(r)
    d.update({
        "motor": r.get("motor", ""),
        "height": r.get("height", ""),
        "blade_colour": r.get("blade_colour", ""),
        "blade_material": r.get("blade_material", ""),
        "image_bg": r.get("image_bg", ""),
        "noise_level": r.get("noise_level", ""),
        "housing": r.get("housing", ""),
        "light_kit": r.get("light_kit", ""),
        "moodboards": [m for m in (r.get("moodboards") or "").split("; ") if m],
        "rooms_raw": r.get("rooms_raw", []),
        "watts": r.get("watts", ""),
        "summer_winter": bool(r.get("summer_winter")),
    })
    return d


def best_name_match(rows: list[dict], words: list[str], min_score: int = 48,
                    allow_fuzzy: bool = True, raw_words: list[str] | None = None,
                    strong_words: list[str] | None = None,
                    prefer: set | None = None):
    """Pick the phrase that matches a model name BEST, not the first that passes.

    Two rules earn their keep here:

    * Half our models are two words ("Mini Cherry", "Minion LED"), so adjacent
      pairs are candidates too. Scoring single words only meant "cherry mini"
      scored an unbeatable 100 on the fan called "Cherry".
    * A longer phrase is only preferred when the extra word actually *improves*
      the match for the product it picks. Without that, "aari huger height"
      answered about Hugger, because the pair scraped past the threshold while
      "aari" on its own was a perfect match for a different fan.
    """
    import difflib

    def score(w: str, model: str) -> int:
        return name_score(w, model, allow_fuzzy=allow_fuzzy)

    models = {short_name(r["title"]).lower() for r in rows}
    # Pairs come from the UNFILTERED words: "led" is a filter word on its own,
    # but "Minion LED" is a model, and pairing only filtered words lost it.
    NEVER_IN_NAME = {"fan", "fans", "model", "models", "unit", "units",
                     "ceiling", "type", "kind", "sort", "style", "version",
                     "does", "did", "was", "are", "can", "will", "has", "had",
                     "the", "and", "for", "with", "your", "our", "any"}
    pair_src = raw_words or words
    # "strong" = not a filter word. Distinct from the unigram candidates, which
    # also drop short fragments like "mni" -- those are name material and must
    # not put a pair through the stricter gate below.
    strong = set(strong_words if strong_words is not None else words)
    candidates = [" ".join(p) for p in zip(pair_src, pair_src[1:])
                  if not (set(p) & NEVER_IN_NAME)] + list(words)

    best = (0, 0, None, 0, 0)    # score, words, phrase, names-the-fan, unambiguous
    for w in candidates:
        top_model, top = None, 0
        for model in models:
            s = score(w, model)
            if s > top:
                top_model, top = model, s
        if top < min_score:
            continue
        # How many models does this phrase leave in play? "knight" matches both
        # Dark Knight and White Knight; "drak knight" matches one. Resolving to
        # a single fan is the point, so an unambiguous phrase beats an ambiguous
        # word even when the word scores higher as a bare substring.
        hits = sum(1 for m in models if score(w, m) >= min_score)
        unambiguous = 1 if hits == 1 else 0

        parts = w.split()
        if len(parts) > 1:
            # Does the extra word help, for the product this phrase selected?
            # (Skipped when the extra word is what makes the answer unique.)
            component_hits = min(
                (sum(1 for m in models if score(p, m) >= min_score) or 99)
                for p in parts)
            if not (unambiguous and component_hits > 1):
                if top <= max(score(p, top_model) for p in parts):
                    continue
            # A pair built on a word that was filtered out as a non-name ("led",
            # "small") has to clear a higher bar: it must beat what its words
            # score against ANY model, or "minion small" hijacks "minion".
            # ...and a pair of two filter words is not a name at all
            # ("with light" was resolving to "White Knight").
            if not any(p in strong for p in parts):
                continue
            if any(p not in strong for p in parts):
                rival = max((score(p, mo) for p in parts for mo in models),
                            default=0)
                if top < rival:
                    continue
        # The fan being ASKED ABOUT is the one sitting right before "fan":
        # in "chakar fan with crystal light", "crystal" is an exact match for a
        # real model and beat the misspelt "chakar" on score alone.
        near = 1 if prefer and any(p in prefer for p in parts) else 0
        # Longest first among equals: the gate above has already thrown out
        # pairs where the extra word does not earn its place.
        if (near, len(parts), unambiguous, top) > (best[3], best[1], best[4], best[0]):
            best = (top, len(parts), w, near, unambiguous)

    if not best[2]:
        return None, []
    return best[2], find_by_name(rows, best[2], min_score=min_score)


def variant_table(r: dict) -> list[dict]:
    """One row per size: the colours it comes in, its wattage and price.

    Kept as a real matrix because "this fan comes in black and white" is wrong
    when only the larger sweep offers white.
    """
    order, by_size = [], {}
    for v in r.get("variants") or []:
        size = v.get("sweep") or ""
        if size not in by_size:
            by_size[size] = {"sweep": size, "colours": [], "watt": v.get("watt", ""),
                             "price_min": v["price"], "price_max": v["price"]}
            order.append(size)
        row = by_size[size]
        if v["colour"] and v["colour"] not in row["colours"]:
            row["colours"].append(v["colour"])
        row["price_min"] = min(row["price_min"], v["price"])
        row["price_max"] = max(row["price_max"], v["price"])

    def mm(s: str) -> int:
        m = re.search(r"(\d{3,4})\s*mm", s)
        return int(m.group(1)) if m else 0

    return sorted((by_size[s] for s in order), key=lambda x: mm(x["sweep"]))


def colours_for_size(r: dict, size_hint: str) -> list[str]:
    """Colours available in the size the customer named ("48", "52\"")."""
    for row in variant_table(r):
        if size_hint and size_hint in row["sweep"]:
            return row["colours"]
    return []


def card(r: dict) -> dict:
    """The product shape returned to the UI — every value comes from the catalog."""
    return {
        "title": r["title"],
        "url": r["url"],
        "image_bg": r.get("image_bg", ""),
        "price_min": r["price_min"],
        "price_max": r["price_max"],
        "sweeps": r["sweeps"],
        "rooms": r["room_tags"],
        "pullchain": bool(r["has_pullchain"]),
        "remote": r["remote"],
        "light": r["light"],
        "bldc": bool(r["is_bldc"]),
        "blades": r["blades_n"],
        "airflow": r["airflow"],
        "features": [f for f in (r["features"] or "").split("; ") if f],
        "accessories": [a for a in (r["accessories"] or "").split("; ") if a],
        "ceiling_note": r["ceiling_note"],
        "is_new": bool(r.get("is_new")),
        "image": r.get("image", ""),
        "categories": r.get("categories", []),
        "connectivity": r.get("connectivity", []),
        "extras": r.get("extras", []),
        "variant_table": variant_table(r),
        "colors": r.get("colors", ""),
    }
