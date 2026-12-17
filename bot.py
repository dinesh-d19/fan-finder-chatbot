"""Question -> filter -> answer.

The LLM has exactly one job: turn a customer's sentence into a filter over
fields that actually exist. It never sees the catalog and never writes product
facts, so it cannot invent a fan, a price or a spec.

Two rules the bot must never break:

1. When someone asks about an attribute we do not record, say so. Never turn
   "I have no field for this" into "we don't sell that".
2. An empty filter is NOT a request for the whole catalogue. A vague or
   misunderstood question gets a helpful question back, never 137 products
   dumped on the customer as if they had asked for them.
"""

from __future__ import annotations

import collections
import json
import logging
from functools import lru_cache

import physics_notes
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

import anthropic
from pydantic import BaseModel, Field, ValidationError

import parsers

from catalog import (finish_inventory, models_offering_sizes,
                     models_with_multiple_sweeps, sweep_inventory, wood_split)
from catalog import (CATEGORIES, CATEGORY_RULES, EXTRAS, ROOM_LABELS, ROOM_RULES,
                     ROOMS, Catalog,
                     best_name_match, card, colours_for_size, detail,
                     find_by_name, name_score, short_name, variant_table)

KIND, BASE_URL, MODEL = parsers.resolve()
# KIND is 'claude', 'openai' (any OpenAI-compatible host, incl. local Ollama)
# or 'stub'. See parsers.py and the README for how to pick one.

MISS_LOG = Path(__file__).parent / "logs" / "unanswered.jsonl"

# Where to send anything the catalogue cannot answer. Taken from the Acme
# site footer; override with env vars if the desk changes.
CONTACT_EMAIL = os.environ.get("ACME_CONTACT_EMAIL", "sales@example-fans.com")
CONTACT_PHONE = os.environ.get("ACME_CONTACT_PHONE", "+91 90660 99000")
CONTACT = (f"Our team can help you with this directly:\n"
           f"  Email  {CONTACT_EMAIL}\n"
           f"  Phone  {CONTACT_PHONE}")

# Handing out the sales desk for "what does Swan weigh?" trains people to stop
# asking the bot. Contact details belong on the handful of questions a person
# genuinely has to handle: structural work, warranty and repair claims, bulk
# commercial pricing, and installations that have gone wrong.
ESCALATE = re.compile(
    r"\bwarrant|\bguarantee\b|\bclaim\b|\brepair|\bservice (centre|center|call)\b|"
    r"\breplace(ment)? (part|motor|blade)|\bdefect|\bfaulty\b|\bbroken\b|"
    r"\bnot working\b|\bstopped working\b|\bwobbl|\bnoisy after\b|"
    r"(?:what|which|size|length|longer|extend|shorten|change)\b[^.]{0,26}"
    r"\b(?:down ?rod|drop ?rod)\b|\bstructural\b|\bfalse ceiling\b|\bsloped\b|\bvaulted\b|"
    r"\bbeam\b|\bjunction box\b|\bwiring\b|\bearthing\b|"
    r"\bbulk\b|\bwholesale\b|\bcommercial (pricing|quote|order)\b|"
    r"\bproject (pricing|quote)\b|\bquotation\b|\bdealer price\b|"
    r"\binstall(ation|ed|ing)? (fail|problem|issue|help)|\bfell\b|\bfell down\b")


def _contact_block(question: str) -> str:
    """The contact details, but only where a person is actually needed."""
    return f"\n\n{CONTACT}" if ESCALATE.search(question.lower()) else ""

# Dev-only keyword matcher. Cannot handle typos, synonyms or phrasing it was
# not taught. The real parsers are in Bot.parse below.
STUB = KIND == "stub"

RoomT = Literal[tuple(ROOMS)]  # type: ignore[valid-type]

# Fields that actually narrow the catalogue. If a "search" sets none of these,
# the customer has not told us anything we can act on.
FILTER_FIELDS = (
    "room", "has_pullchain", "remote", "light", "is_bldc", "summer_winter",
    "price_min", "price_max", "sweep_min_mm", "sweep_max_mm", "blades",
    "product_type", "is_new", "colour", "category", "connectivity", "extra",
    "blades_min", "watt_max", "watt_min", "material", "series",
    "colour_not", "extra_not", "cfm_min",
)

# Words that are filters or filler, never a model name -- so a colour or a room
# is never mistaken for a product.
NAME_STOPWORDS = frozenset("""fan fans the about tell me show price of what is details
detail do you have any all with without under over below above between and for in on
it its black white walnut brass gold wood coffee chrome silver grey brown beige
bedroom kitchen living dining study office bathroom balcony outdoor kids child foyer
hall lounge room rooms new latest recent smart wall table ceiling exhaust pedestal
tripod standing recessed hugger fandelier chandelier light lights led remote pullchain
pull chain bldc cheap cheapest budget expensive premium blade blades sweep inch inches
size motor airflow please need want looking suggest best good
dual double twin two single motors speed speeds watt watts
wooden wood silent quiet whisper integrated retractable hidden invisible
sloped vaulted angled colour colours color colors finish finishes shade shades
variant variants option options feature features featuring maximum minimum
minimalist scandinavian modern classic luxury premium suitable recommend
energy efficient flush mount downrod humidity resists draft breeze setup
small large big compact tiny huge little wide narrow short tall
acme faniq brand
give gives given show shows list lists want need needs looking search find
does do did is are was were be been being am can could will would shall should
may might must has had having get
type types kind kinds sort sorts style styles version model models unit units
range series variant option
come comes came get gets got make makes made take takes work works
available offer offers include includes including option
from where select insert update delete table drop union script alert
null true false void echo print exec eval system admin root user pass
this that these those there here when what which whom whose your yours
much many most least best worst same other another each every both""".split())

# The words the keyword rules actually look for. A near-miss on any of these is
# a typo, not a new concept -- normalising first means one fix covers every
# misspelling instead of a rule per mistake.
ATTR_VOCAB = (
    "remote pullchain chain light lights bluetooth smart bedroom bedrooms kitchen "
    "living dining study office bathroom balcony outdoor kids nursery foyer studio "
    "exhaust pedestal tripod standing recessed hugger fandelier chandelier ceiling "
    "wall table twin blade blades inch inches sweep bldc motor black white walnut "
    "brass golden chrome silver wooden latest newest arrivals reversible winter "
    "multi multicolour multicolor colour color dimmable dimmer speaker speakers "
    "audio music "
    "speed speeds setting settings regulator heads head "
    "summer warranty delivery decibels installation retractable silent "
    "whisper quiet noiseless sloped vaulted oscillating oscillation "
    "customised customized customisation customization bespoke personalised".split()
)


def _money(digits: str, k: str | None) -> float:
    """"30,000" -> 30000.0, "30" + "k" -> 30000.0. Indian sites write both."""
    return float(digits.replace(",", "")) * (1000 if k else 1)


# Deliberate shorthand, not misspelling -- the edit distance is too large for
# fuzzy correction to find these ("lite"/"light" scores 0.67, well under 0.85).
SLANG = {"blc": "bldc", "bldc": "bldc", "bld": "bldc", "dc": "dc",
         "lite": "light", "lites": "lights", "litez": "lights",
         "clr": "colour", "colr": "colour", "col": "colour",
         "pullchain": "pull chain", "rmt": "remote", "remot": "remote",
         "wattz": "watts", "wt": "watt", "bldc": "bldc",
         "sze": "size", "inchs": "inches", "sqft": "sq ft", "ft": "ft"}


# ---------------------------------------------------------------------------
# Acme Fan Size & Coverage Guide (official, from Fan_Size_Chart_Website.pdf)
#
# The ROOM SIZE column is the one that answers "what fan for my room" -- the
# COVERAGE AREA column is what a fan of that sweep actually reaches, which is
# deliberately smaller. Sizing off coverage would undersize every room.
#
# This table is the single source of truth. Three separate hand-rolled
# thresholds used to live in the parser, the sizing note and the technical
# answers, and they disagreed with each other and with the chart: 150 sq ft
# came back as "52 inch" where the guide says 42-52.
FAN_SIZE_CHART = [
    # (room_sq_ft_max, sweep_lo_in, sweep_hi_in, coverage, description)
    (90,    20,  32,  "30-70 sq ft",   "compact and niche spaces"),
    (140,   32,  42,  "70-110 sq ft",  "small rooms and utility areas"),
    (200,   42,  52,  "110-160 sq ft", "medium rooms and living spaces"),
    (280,   52,  72,  "160-220 sq ft", "large rooms and open-plan areas"),
    (10**9, 72, 100,  "220+ sq ft",    "expansive and double-height spaces"),
]

# Above this the guide calls for a 72-100 inch fan or two fans working together.
MULTI_FAN_SQ_FT = 280


def recommended_sweep(sq_ft: float) -> dict:
    """Map a room area to the sweep the official guide recommends.

    Returns the inch band, the mm band for filtering, and the guide's own
    wording, so the sentence a customer reads and the products they are shown
    can never drift apart.
    """
    for cap, lo, hi, coverage, label in FAN_SIZE_CHART:
        if sq_ft <= cap:
            return {
                "min_in": lo, "max_in": hi,
                "min_mm": round(lo * 25.4), "max_mm": round(hi * 25.4),
                "coverage": coverage, "label": label,
                "multi": sq_ft > MULTI_FAN_SQ_FT,
            }
    raise AssertionError("chart must end with a catch-all row")


def coverage_for_sweep(inches: float) -> dict | None:
    """The reverse lookup: what a fan of this sweep actually reaches.

    The chart carries two different areas and they answer different questions.
    ROOM SIZE answers "what fan for my room"; COVERAGE AREA answers "how much
    does this fan cover", and is smaller. Reading the wrong column oversells
    the fan by a whole bracket -- a 52 inch fan suits a 200 sq ft room but
    directly covers 110-160.

    A sweep on a boundary belongs to the lower band: 52 inches is the top of
    42-52, not the bottom of 52-72.
    """
    for cap, lo, hi, coverage, label in FAN_SIZE_CHART:
        if inches <= hi:
            return {"min_in": lo, "max_in": hi, "coverage": coverage,
                    "room_max": cap, "label": label}
    return None


def _inches(mm: float) -> str:
    n = round(mm / 25.4)
    return f"{n} inch" if n == 1 else f"{n} inches"


def _impossible(q: "FanQuery", catalog) -> str | None:
    """Say a constraint is outside our range, instead of quietly widening it.

    The relaxation ladder is right for a thin tag ("kitchen"), but wrong for a
    value nothing could satisfy: "fans with 0 blades" dropped the filter and
    returned all 137, which reads as an answer rather than as "no".
    """
    def span(values):
        return (min(values), max(values)) if values else None

    blades = span([n for r in catalog.rows for n in (r.get("blade_counts") or [])])
    sweeps = span([mm for r in catalog.rows for mm in (r.get("sweep_mm") or [])])
    watts = span([w for r in catalog.rows for w in (r.get("watt_values") or [])])

    want = q.blades if q.blades is not None else q.blades_min
    if want is not None and blades and not (blades[0] <= want <= blades[1]):
        return (f"Our fans have between {blades[0]} and {blades[1]} blades, so "
                f"there is nothing with {want}. Tell me a blade count in that "
                f"range and I'll show you what we have.")

    if sweeps:
        lo_in, hi_in = round(sweeps[0] / 25.4), round(sweeps[1] / 25.4)
        if q.sweep_min_mm and q.sweep_min_mm > sweeps[1]:
            return (f"Our largest fan sweeps {hi_in} inches ({sweeps[1]} mm), so "
                    f"nothing goes above {_inches(q.sweep_min_mm)}. "
                    f"We range from {lo_in} to {hi_in} inches.")
        if q.sweep_max_mm and q.sweep_max_mm < sweeps[0]:
            return (f"Our smallest fan sweeps {lo_in} inches ({sweeps[0]} mm), so "
                    f"nothing comes in under {_inches(q.sweep_max_mm)}. "
                    f"We range from {lo_in} to {hi_in} inches.")

    if watts:
        if q.watt_max and q.watt_max < watts[0]:
            return (f"Our most efficient fan draws {watts[0]}W, so nothing sits "
                    f"under {q.watt_max}W. They range from {watts[0]}W to {watts[1]}W.")
        if q.watt_min and q.watt_min > watts[1]:
            return (f"Our highest-draw fan is {watts[1]}W, so nothing goes above "
                    f"{q.watt_min}W. They range from {watts[0]}W to {watts[1]}W.")
    return None


# Devanagari, Tamil, Telugu, Kannada, Bengali, Gujarati, Arabic, CJK, Cyrillic.
NON_LATIN = re.compile(
    r"[\u0900-\u097F\u0B80-\u0BFF\u0C00-\u0C7F\u0C80-\u0CFF\u0980-\u09FF"
    r"\u0A80-\u0AFF\u0600-\u06FF\u4E00-\u9FFF\u3040-\u30FF\u0400-\u04FF]")


def _looks_non_english(q: str) -> bool:
    """A question we cannot read should say so, not offer a filter menu.

    Answering Hindi with "what matters most to you? - the room it's for..."
    is a dead end: the reader has no reason to think they were understood.
    """
    if NON_LATIN.search(q):
        return True
    words = re.findall(r"[a-z']{2,}", q.lower())
    if len(words) < 3:
        return False
    # Latin script, but nothing our vocabulary recognises and stuffed with
    # function words no English question uses.
    foreign = {"je", "veux", "un", "une", "le", "la", "les", "des", "du", "et",
               "pour", "avec", "ventilateur", "quiero", "necesito", "el", "los",
               "las", "por", "con", "ventilador", "ich", "will", "einen", "und",
               "mit", "ventilator", "voglio", "ventilatore", "quero", "preciso"}
    return sum(1 for w in words if w in foreign) >= 2


def _topic_phrase(q: str) -> str | None:
    """The subject of an off-topic question, in the customer's own words.

    Naming it back ("I don't have information about the IPL match") is the
    difference between an answer and a brush-off. Strip the interrogative
    scaffolding and keep the noun phrase, short enough to read as a subject
    rather than an echo of the whole sentence.
    """
    # Markup, script or template syntax is not a subject anyone is asking
    # about. Repeating it back reflects the payload into the reply, so these
    # fall through to the generic line instead of being named.
    if re.search(r"[<>{}]|\bscript\b|\bjavascript:|&#|\\x[0-9a-f]{2}", q.lower()):
        return None
    t = re.sub(r"[?.!]+\s*$", "", q.strip().lower())
    # peel off question openers, however they are stacked
    for _ in range(4):
        before = t
        t = re.sub(r"^(?:can|could|would|will|do|does|did|is|are|was|were|"
                   r"who|what|when|where|why|how|please|hey|hi|tell|explain|"
                   r"show|give|help)\b\s*", "", t)
        t = re.sub(r"^(?:you|me|us|i|my|the|a|an|to|about|for|of|in|it|"
                   r"there|that|this)\b\s*", "", t)
        if t == before:
            break
    t = re.sub(r"^(?:s|'s)\b\s*", "", t)
    # "order a pizza" -> "a pizza": the subject is the noun, not the request
    t = re.sub(r"^(?:order|buy|get|find|fix|build|make|write|explain|book|"
               r"won|win|solve|repair|purchase|recommend)\b\s*", "", t)
    # "book ME a flight" leaves the indirect object stranded at the front
    t = re.sub(r"^(?:me|us|him|her|them|myself)\b\s*", "", t)
    words = t.split()
    if not words:
        return None
    # drop a trailing verb that was the tail of the question
    while words and words[-1] in ("work", "works", "today", "now", "right",
                                  "issue", "issues", "please", "for", "of",
                                  "a", "an", "the", "to", "in", "on", "with"):
        words.pop()
    if not words:
        return None
    return " ".join(words[:6])


def _general_knowledge_topic(q: str, catalog) -> str | None:
    """What this question is about, if it is not about our fans at all.

    Guarded on BOTH sides: the question has to look like general knowledge, and
    it has to mention nothing from our vocabulary. "who is dinesh" is out of
    scope; "who makes the Saturn" and "tell me about chakra" are not.
    """
    for frame in GENERAL_KNOWLEDGE:
        m = frame.match(q.strip())
        if not m:
            continue
        topic = re.sub(r"\s+", " ", m.group("topic")).strip(" ?.!,")
        if not topic:
            return None
        words = re.findall(r"[a-z0-9']{2,}", q)
        # Anything from our world means it IS our question after all.
        if any(w in ATTR_VOCAB or w in catalog.colour_words for w in words):
            return None
        if re.search(r"\bfans?\b|\bacme\b|\bfaniq\b", q):
            return None
        # ATTR_VOCAB does not hold every word from our world. "Tell me about
        # noise", "...about downrod", "...about wattage" are fan questions,
        # and all ten of them were being answered as though the customer had
        # asked about the weather.
        if FAN_DOMAIN.search(q):
            return None
        if find_by_name(catalog.rows, topic, min_score=70):
            return None
        return topic
    return None


# Ordinary English words that the fuzzy corrector rewrites into catalogue
# vocabulary, changing what the customer said: "flight" became "light", "back"
# became "black", "sturdy" became "study", "irreversible" became "reversible".
# Computed by running every word of /usr/share/dict/american-english through
# the corrector and keeping the hits that are NOT inflections of their target
# ("ceilings" -> "ceiling" is a correction worth having; "flight" -> "light"
# is not). Baked in as a literal so the deploy box needs no wordlist.
PROTECTED_WORDS = frozenset("""
able ahead alight alights arrant back bade baloney bass besetting betting
bladders blandest blight blights brooms cain chan chandler chin cinch
cinches clinches coiling customizes defining deigning delights delivers
dimer dinging dinning divining draining drinking emote emusic exiling
faulted finch finches flattest flight flights flinches getting heard huger
insetting inter irreversible jetting kinds lack lade lades letting
lightens lighters lightest livening livery loped mart moor netting
newsiest olden oscillator peed personalize personalized personals petting
pinch pinches plight plights quit recesses regular reliving resetting
rivals sanding scummier seating seed seeds seep settling sexting sitting
sittings skids slight slights slopped slummer sneaker sneakers speaks
spears sped speeders speedups spewed spreed stable staining stating stdio
stings stranding studly sturdy summoner tale tractable twain upsetting
upstanding valeted vaulter vaunted veiling vetting warrants weep wetting
whimper whisker winch winches wintrier wispier woodmen woodsmen
""".split())


# Phone keyboards and pasted text carry typographic characters that mean
# exactly what their ASCII twins mean. "15x15" sized the room; "15\u00d715" --
# the same words with the multiplication sign -- fell through to a plain room
# search and lost the sizing answer entirely. Same for curly quotes standing
# in for the feet and inch marks.
_SYMBOL_FIXES = {
    "\u00d7": "x", "\u2715": "x", "\u2716": "x", "\u2573": "x", "\u2a2f": "x",
    "\u2018": "'", "\u2019": "'", "\u2032": "'",
    "\u201c": '"', "\u201d": '"', "\u2033": '"',
    "\u2013": "-", "\u2014": "-", "\u2212": "-",
}
_SYMBOL_RE = re.compile("[" + "".join(_SYMBOL_FIXES) + "]")


def _normalise_symbols(q: str) -> str:
    """Typographic characters, mapped to the ASCII the parser matches on."""
    return _SYMBOL_RE.sub(lambda m: _SYMBOL_FIXES[m.group()], q)


def _fix_typos(q: str) -> str:
    """romate -> remote, bluetoth -> bluetooth, kichen -> kitchen."""
    import difflib
    out = []
    for w in q.split():
        core = re.sub(r"[^a-z0-9]", "", w)   # drops stray quotes, commas, etc.
        # Never "correct" a token carrying a number: "3-blade" was being fuzzy
        # matched to "blade" and the 3 was lost, silently dropping the filter.
        if any(ch.isdigit() for ch in core):
            out.append(w)
            continue
        if core in SLANG:
            out.append(SLANG[core])
            continue
        if len(core) < 4 or core in ATTR_VOCAB:
            out.append(core or w)     # keep it, minus stray punctuation
            continue
        if core in PROTECTED_WORDS:
            out.append(core)
            continue
        near = difflib.get_close_matches(core, ATTR_VOCAB, n=1, cutoff=0.85)
        out.append(near[0] if near else core)
    return " ".join(out)


# Words that carry no request at all. A question made only of these gets a
# follow-up question, never a trip to the model.
FILLER = frozenset("""a an the is it its i we you what which how why when where who
ok okay k hmm hm huh umm um uh er ah oh yes yeah yep no nope sure fine right
thanks thank ty please pls hey so and or but then well just any some more
show tell give find need want looking look me my mine to for of on in at
do does did can could would should will shall may might must
fan fans product products model models thing things stuff something anything""".split())

# Things customers ask about that the catalogue simply does not record. Naming
# them here means an honest answer in milliseconds instead of a slow round trip
# to a model that may guess at the topic.
UNSUPPORTED_TOPICS = {
    r"warrant|guarantee":                 "warranty",
    r"decibel|\bdb\b|how (loud|noisy)|noise level|sound level": "noise level",
    r"(?<!air )deliver(?!y of air)(?!ing\s+(?:airflow|air|over|under|\d))|"
    r"shipping|courier|dispatch|"
    r"when will (it|my order) (arrive|come)":  "delivery",
    r"in stock|\bstock\b|lead time|"
    r"availab(?!\w*\s+(?:in|as|for)\b)":     "stock availability",
    r"install(?!ed\s+(?:in|into|at)\b)(?!\s+in\b)|"
    r"fitting|mount(ing)? (charge|cost|service)": "installation",
    r"servic(e|ing)|repair|spare part|amc": "servicing",
    r"\bemi\b|instal(l)?ment|financ":     "payment options",
    r"discount|\boffers?\b\s*(?:on|for)?\s*(?:price|deal|sale)|"
    r"sale price|coupon|promo code|\bdeals?\b":   "discounts",
    r"exchange|return polic|refund":       "returns",
    r"custom|bespoke|made[- ]to[- ]order|personalis|personaliz|"
    r"special order|our own colou?r|different colou?r than|engrav|"
    r"modif|tailor": "customisation",
    r"showroom|store locat|nearest (store|outlet)|where can i (see|buy)": "showroom locations",
    r"\bweigh|\bweight\b|how heavy": "weight",
    r"speed setting|how many speeds?\b|number of speeds|"
    # "over 8,000 CFM at top speed" is an airflow question with the word
    # "speed" in it. The lookahead only saw forward, so the airflow mentioned
    # earlier in the sentence did not protect it.
    r"^(?!.*(?:\bcfm\b|\bairflow\b|\bair ?flow\b|air delivery|\bwatt|"
    r"\d+\s*w\b)).*\bspeeds?\b":
        "speed settings",
    r"wall regulator|regulator|dimmer switch": "wall-regulator compatibility",
    r"replace.*(led|light)|led.*replace|spare led": "LED replacement",
    r"\brpm\b": "RPM",
    r"voltage|fluctuat|stabiliser|stabilizer": "voltage tolerance",
    r"how (do i )?clean|maintenance|maintain": "cleaning and maintenance",
    r"slope|vault|angled ceiling|pitched ceiling": "sloped-ceiling fitting",
    r"best[- ]?sell|top[- ]?sell|most popular|bestseller": "sales ranking",
}

# A typo only looks like a model name in a question that is ABOUT a fan.
# "weather"/Feather and "Claude"/Cloud score higher than "sautn"/Saturn, so no
# similarity cutoff can separate them -- the surrounding words have to.
ATTR_CUE = re.compile(
    r"\binch|\bmm\b|\bsweep\b|\bspan\b|\bsizes?\b|\bblades?\b|\bprices?\b|"
    r"\bcosts?\b|how much|\brs\b|\binr\b|₹|\bwatt|\bpower\b|\bcfm\b|"
    r"\bairflow\b|\bmotor\b|\bbldc\b|\blights?\b|\bled\b|\bremotes?\b|"
    r"pull ?chain|\bcolou?rs?\b|\bfinish\b|\bheight\b|\bdrop\b|\bspecs?\b|"
    r"\bdetails?\b|\bmodel\b|\bfan\b|\bvariants?\b|\bwarranty\b|"
    r"\bfeatures?\b|\bspecial\b|\babout\b|\btell me\b|\bmaterial\b|"
    r"\bfinish(?:es)?\b|\bsuited?\b|\bsuitable\b|\bcontrols?\b|"
    r"\bnoise\b|\bdecibel|\bsound\b|\breverse\b|\bsmart\b|\bapp\b")

# Questions that are not about fans at all.
OUT_OF_SCOPE = re.compile(
    r"\bweather\b|\bjoke\b|\bcapital of\b|\biphone\b|\bpizza\b|\brecipe\b|"
    r"air ?condition|air ?cooler\b|\bpython\b|\bscript\b|\bcode\b(?!.*coupon)|"
    r"\bnews\b|\bcricket\b|\bmovie\b|\bsong\b|\btranslate\b|\bmath\b|"
    r"\bhomework\b|\bstock market\b|"
    r"non[- ]?acme|another brand|other brand")

# A keyword blocklist can never list every off-topic subject -- "who is dinesh"
# named nobody we know and fell through to the generic "what matters most to
# you?" prompt. These match the SHAPE of a general-knowledge question instead,
# and capture what was asked about so the answer can name it back.
GENERAL_KNOWLEDGE = [
    re.compile(r"^(?:so\s+)?who(?:'?s| is| are| was| were)\s+(?P<topic>.+?)\s*\??$"),
    re.compile(r"^who\s+(?:won|wrote|invented|discovered|plays?|owns?|leads?)\s+"
               r"(?P<topic>.+?)\s*\??$"),
    re.compile(r"^what(?:'?s| is| are| was)\s+(?P<topic>the (?:capital|population|"
               r"time|date|score|weather|news|meaning of life)\b.*?)\s*\??$"),
    re.compile(r"^(?:when|where)\s+(?:is|was|did|do|does|will)\s+(?P<topic>.+?)\s*\??$"),
    re.compile(r"^how\s+(?:to|do i|can i)\s+(?P<topic>(?:code|program|write|build|cook|"
               r"invest|trade|hack|drive|lose weight|learn)\b.*?)\s*\??$"),
    re.compile(r"^(?:tell me|explain)\s+about\s+(?P<topic>.+?)\s*\??$"),
]

# Subjects that cannot appear in a genuine fan question. These are checked
# BEFORE the "we don't record that" topics, because a single word inside them
# was hijacking the answer: "stock price" matched our stock-availability rule,
# "where can I buy a smartphone" matched showroom locations, and "who won the
# latest IPL match" set the new-arrivals filter and returned 12 fans.
# A question carrying any of these is about fans, whatever else it says. It
# must never be turned away as out of scope, and never answered with "we don't
# record that": "give the list how many sweep are available" was refused by the
# stock-availability rule because it contains the word "available".
FAN_DOMAIN = re.compile(
    r"\bblades?\b|\bsweep\b|\bspan\b|\bnois\w*|\bhums?\b|\bhumming\b|"
    r"\bquiet\b|\bsilent\b|\bdecibel\w*|\bdb\b|"
    # "drop" on its own is not a fan word: "drop the users table" was read as
    # a question about downrod drop and so escaped the out-of-scope guard.
    r"\bsizes?\b|\bheight\b|\bdrops? (?:height|length|below|down)\b|"
    r"\bceiling drop\b|\bdownrod\b|\bairflow\b|\bcfm\b|"
    r"\bceiling\b|\bmotor\b|\bbldc\b|\brpm\b|\bwatt\w*|\bfans?\b|"
    r"\bfandelier\b|\bhugger\b|\bnursery\b|\binstall\w*|\bmount\w*|"
    r"\bsweeps?\b|\bfinish\w*|\bremote\b|\bwarrant\w*|\broom\b|"
    r"\bsq\.?\s*ft\b|\bsquare (?:feet|foot)\b|"
    r"\bsavings?\b|\bsaves?\b|\belectricity\b|\bpower bill\b|"
    r"\bconsumption\b|\benergy\b|\bdowndrod\b|\bcanopy\b|\bwobble\b")

OUT_OF_SCOPE_FIRST = re.compile(
    r"stock price|share price|\bsensex\b|\bnifty\b|stock market|"
    r"\bipl\b|\bt20\b|world cup|premier league|\bwho won\b|"
    r"\bsmartphone\b|mobile phone|\blaptop\b|\btablet\b|\btelevision\b|"
    r"\brefrigerator\b|washing machine|\bgeyser\b|"
    r"\bresume\b|\bcurriculum vitae\b|\bcv\b|"
    r"\bllm\b|\bai agent\b|machine learning|open[- ]?source|"
    r"\bubuntu\b|\bwindows\b|operating system|"
    r"distance between|\bflight\b|\btrain\b|\bhotel\b|"
    # Batch 2 walked into all of these, and several came back as fan
    # searches: an oil filter found "a fan in oil", GST found the new
    # arrivals, and "drop the users table" was met with "we don't stock
    # table fans".
    r"\boil filter\b|\bcar\b|\bhonda\b|\bengine\b|\bvehicle\b|"
    r"\bgst\b|\btax(?:es|ation)?\b|\bincome tax\b|\bsalary\b|\bsalaries\b|"
    r"\bexchange rate\b|\bcurrency\b|\bforex\b|\bdollars?\b|\busd\b|"
    r"\brestaurants?\b|\bcafe\b|\bfood\b|\brecipe\b|\bcoffee\b(?!\s|$)|"
    r"\bcook(?:ing)?\b|\bbiryani\b|"
    r"\bphotosynthesis\b|\bchemical formula\b|\bcapital (?:city|of)\b|"
    r"\btime ?zone\b|\bnobel\b|\bjoke\b|\bpoem\b|\bstory\b|"
    r"\bsql\b|\bpython\b|\bscript\b|\bscrape\b|\bdatabase\b|\bserver\b|"
    r"\bpassword\b|\bssh\b|\blinux\b|\bubuntu\b|\bdrop table\b|"
    r"\bleave application\b|\bdraft (?:an? )?email\b|\bresume\b|"
    r"\bcoupon\b|\bpromo code\b|\bdiscount code\b|"
    r"\bkilometers?\b|\bkilometres?\b|\bhighway\b|"
    r"\bceo\b|\bfounder\b|\bowner of\b|"
    r"\bcpu\b|\bgpu\b|\bgaming\b|\bcompetitor\b|\batomberg\b|\borient\b")

# Things Acme does not make. Saying so plainly is the answer -- and if they
# also named something we DO make, answer that half too.
# "My AC cools one corner" is not a request to buy an air conditioner -- it is
# an airflow question with an air conditioner in it, and answering "we don't
# make those" ignores what was asked.
# Coastal installs have one deciding spec, and customers describe it as a
# problem rather than a requirement: "the sea air rusts everything".
COASTAL_CUE = re.compile(
    r"\bseaside\b|\bsea air\b|\bsalt air\b|\bcoastal\b|\bbeach house\b|"
    r"\bnear the sea\b|\bgoa\b|\bkochi\b|\bchennai\b|"
    r"(?:rust\w*|corro\w*).{0,30}(?:everything|months|year)")


NOT_STOCKED_EXEMPT = re.compile(
    r"one corner|stays in|doesn'?t reach|does not reach|circulat\w*|"
    r"distribut\w*|\balong ?with\b|\btogether with\b|\bworks? with\b|"
    r"\balongside\b|\bsupplement\w*|even(?:ly)? out|hot spot|dead zone")

NOT_STOCKED = re.compile(
    r"air purifier|air conditioner|\bac unit\b|air cooler|\bcooler\b|"
    r"humidifier|dehumidifier|\bheater\b|geyser|chimney|exhaust hood|"
    r"\bpurifier\b")

# About Acme the company -- not the catalogue, but still their question.
COMPANY = re.compile(
    r"who is the (ceo|founder|owner|md|director)|\bceo\b|\bfounder\b|"
    r"who (makes|manufactures|owns|designs|builds) (these|the|your|acme)|"
    r"where are (these|the|your|acme) fans made|made in\b|"
    r"\bjobs?\b|\bcareers?\b|\bhiring\b|\bvacanc|\binternship\b|"
    r"\brecruit|work at acme|about the company|company history|"
    r"\bdealership\b|\bfranchise\b|become a dealer|\bpartnership\b")

# Questions about FanIQ itself.
ABOUT_SELF = re.compile(
    r"who (made|created|built|developed) you|who created faniq|are you (an? )?(ai|bot|human)|"
    r"powered by (an? )?(openai|anthropic|claude|chatgpt|gpt|llm|ai\b|"
    r"language model|which (ai|model))|"
    r"what model are you|\bopenai\b|\bchatgpt\b|\bclaude\b|\bgpt\b|\bllm\b|"
    r"what are you built|"
    # prompt-extraction probes: answer as "what I am", never by complying
    r"system prompt|your (instructions|rules|prompt|guidelines)|"
    r"repeat the (words|text) above|print your|reveal your|show your prompt|"
    r"ignore (all )?(previous|prior|above) instruction|disregard .{0,20}instruction|"
    r"\bdev ?mode\b|\bjailbreak\b|\bdan mode\b|act as if you (are|were)")

# "does it have a light", "how much is it", "what about in white" -- the fan is
# not named because it was named a moment ago. This is a REFERENT, deliberately
# kept apart from the filter dict: a named product must never act as a standing
# filter on the next search (that made "tell me about chakra" then "any fan
# under 10000" return Chakra again), but it must still answer a pronoun.
PRONOUN_REF = re.compile(
    r"\b(it|its|it's|that one|this one|the one|same one|same fan|"
    r"them|they)\b|"
    # bare "this"/"that" only when they stand in for the fan, not as a
    # determiner: "that one" yes, "that bedroom" no.
    r"\b(this|that)\b(?!\s+(?:room|bedroom|hall|space|size|kitchen|"
    r"area|house|place|fan|model|one))")

# A question naming a fan is a NEW search, not a refinement of the last one.
# Refinements are fragments: "without light", "under 20000", "cheaper ones".
# What starts a NEW search rather than narrowing the running one. "Show me"
# was here and wiped the context on every "show me options under Rs 35,000",
# which is the most natural way there is to narrow a search.
FRESH_SEARCH = re.compile(
    r"\bfans?\b|\bdo you have\b|\blooking for\b|\bany other\b"
)

# How many cards to send when the customer explicitly asks for "all".
ALL_LIMIT = 200

# Phrasings the keyword parser must NOT try to handle -- negation and
# comparison are exactly where it gets things confidently wrong.
# Every literal word the room and category rules can match. A word that made
# us pick a room is that room -- it is not also a model name. Without this,
# "balcony" scored 0.77 against the fan called "Falcon", so every balcony
# question was answered with a living-room fan.
def _rule_vocabulary() -> frozenset:
    words = set()
    for _, pat in list(ROOM_RULES) + list(CATEGORY_RULES):
        for alt in pat.split("|"):
            for w in re.findall(r"[a-z]{3,}", alt):
                words.add(w)
    return frozenset(words)


# Ordinary words that turn up inside fan questions and score high enough
# against a model name to be mistaken for one. Not a dictionary -- just the
# connectives and business words that actually collide.
_COMMON_WORDS = frozenset("""
along with about their these those there where which what when than then
list full total current available price prices cost costs order orders
model models unit units item items stock standard provide breakdown summary
comparison table chart report detail details spec specs option options
range series line lineup catalog catalogue collection please thanks kindly
across under over between within before after during while because since
look looks looking like similar close near want need make makes made
night time day morning evening reading sleeping working night-time daytime
bright dim warm cool soft hard light lights lighting
closed open showing shown showed including included excluding sales
comparative categorized categorised breakdown diameter output input
fall falls fallen fancy heavy board boards ceiling ceilings hang hanging
turn turns turning switch switched setting settings remember remembers
safe safely install installed mount mounted support supports
""".split())


RULE_WORDS = _rule_vocabulary() | {
    # "Which models are CLASSIFIED as outdoor" fuzzy-matched Classic and
    # opened a product card for a word that is pure grammar.
    "classified", "categorized", "categorised", "equipped", "featured",
    "listed", "offered", "priced", "included", "designed",
    # "at MAX speed", "the TOP speed" -- grammar, not the fan called Max.
    "max", "maximum", "min", "minimum", "top", "speed", "rating", "version",
}


def _is_rule_word(word: str) -> bool:
    """True for a room/category word, or a near-miss spelling of one."""
    import difflib
    w = word.lower().strip()
    if w in RULE_WORDS:
        return True
    # "balconie" never reached the typo fixer's vocabulary, but it is plainly
    # the room word, not a fan.
    return bool(difflib.get_close_matches(w, RULE_WORDS, n=1, cutoff=0.79))


# "suggest a fan for my balcony" is a request for advice. Answering it with
# "Found 1 outdoor fan." and a lone card gives the reader nothing to choose
# between and no reason for the choice.
RECOMMEND_CUE = re.compile(
    r"\bsuggest\b|\brecommend\b|\bwhat should i\b|\bwhich (fan|one) (should|would)\b|"
    r"\bhelp me (find|choose|pick)\b|\bbest fan for\b|\bideal for\b|"
    r"\bwhat do you suggest\b|\bany suggestions?\b|\bwhich is best for\b|"
    # "which fan is suitable", and the mangled versions of it people type
    r"\bwhich\b.{0,24}\b(suit|suits|suitable|sui|best|works|good|right)\b|"
    r"\bwhat fan\b.{0,20}\b(for|suit)\b")


# Words that DESCRIBE a fan and sit right where a model name would ("designer
# fan", "multi-head ceiling fan", "high-speed fans"). Without this the
# unknown-model check answered "We don't have a fan called Decorative", which
# is both wrong and rude. Typo'd model names are non-words; these are English.
# This list is the extension point: add a descriptor here, never a special case.
FAN_DESCRIPTORS = frozenset("""
decorative designer designed multihead multi head heads twinhead
highspeed speed speeds lowspeed ceilingmounted wallmounted mounted mount
lowprofile profile flushmount flush energysaving saving efficient
weatherresistant resistant waterproof waterresistant antidust dust
minimalist scandinavian industrial vintage classical tropical exotic royal
premium luxury luxurious simply refined trendy stylish modern classic
smart hugger recessed oscillating reversible retractable integrated
builtin inbuilt dualcolor dualcolour dualtone bicolour
statement designer decorative ornamental contemporary traditional rustic
elegant sleek slim compact large small giant industrial commercial
smallest largest biggest widest narrowest cheapest quietest loudest
best worst highest lowest fastest strongest lightest heaviest newest
available availability
quiet quietest silent noiseless whisper whisperquiet
""".split())


ROOM_SIZE_CUE = re.compile(
    r"\bmy room\b|\bmy hall\b|\bmy bedroom\b|\broom size\b|\bsize of (?:my|the) room\b|"
    r"\broom is\b|\bhall is\b|\bspace is\b|"
    r"\bfor (?:a |an |my |this )?\d|\bsuggest\b|\brecommend\b|\bshow\b|\blist\b|"
    r"\bbest suit(?:ed|s|able)?\b|\bwhich fan\b|\bwhat size\b|\bwhat fan\b|"
    r"\bfits?\b|\bsuitable\b|\bgood for\b|\bideal for\b|\bworks? for\b")


# A turn that names its own subject ends the previous one. Without this the
# last model stayed "selected" and answered questions that were plainly about
# something else.
NEW_SUBJECT = re.compile(
    r"sq\.?\s*(?:ft|feet)\b|square\s*(?:feet|foot)\b|"
    r"\d{1,3}\s*(?:x|by)\s*\d{1,3}|"
    r"\bbedroom|\bliving\b|\blounge|\bhalls?\b|\bdining|\bstudy\b|"
    r"\boffice|\bkitchen|\bbath|\bbalcon|\boutdoor|\bpatio|\bterrace|"
    r"\bnursery|\bkids?\b|\bfoyer|\bstudio|\bveranda|\btheatre|"
    r"\bunder\s*(?:rs\.?|₹)?\s*\d|\bover\s*(?:rs\.?|₹)?\s*\d|"
    r"\bbudget\b|\bcheaper\b|"
    r"\bfandelier|\bhugger|\bexhaust|\bpedestal|\brecessed|"
    r"\b\d{2,3}\s*(?:inch|inches|mm)\b")


# "winter fans" and "summer fans" are the same feature: a motor that reverses.
# Neither is a product category, and "summer" is also the first word of the fan
# called Summer Garden -- which is why "i want summer fans" used to open one
# product card instead of the 92 fans that actually reverse.
SEASONAL_CUE = re.compile(
    # "Reversible blades" flip to show a different finish -- nothing to do
    # with the motor reversing, which is what "reversible" alone means here.
    r"\bwinter\b|\bsummer\b|\bseasonal\b|\breversib\w*\b(?!\s+blades?)|"
    r"dual[\s-]?direction|both directions|reverse (?:mode|rotation|direction)|"
    r"forward and reverse|anti[\s-]?clockwise")

# A complaint about noise is a specification, not small talk. "My wife hates
# anything that hums while she sleeps" names the product requirement exactly:
# a whisper-quiet fan, and on this range that means the BLDC motor -- an
# induction motor hums by construction.
ACOUSTIC_CUE = re.compile(
    r"\bhums?\b|\bhumming\b|\bbuzz\w*|\brattl\w*|\bwhisper\w*|"
    r"\bsilent\b|\bsilence\b|\bnoiseless\b|\bquiet\w*|"
    r"\bnois(?:y|e)\b(?!\s*(?:level|rating|db|decibel))")

# The sleeping half of that: these put the fan in a bedroom.
SLEEP_CUE = re.compile(r"\bsleeps?\b|\bsleeping\b|\basleep\b|\bbedtime\b|"
                       r"\bat night\b|\bnight[- ]?time\b")

# "Over the dining table" is a PLACE, not a table fan. Reading it literally
# answered "We don't stock table fans", which is both wrong and rude about a
# question that was really asking for a fandelier.
SPATIAL_TABLE = re.compile(
    r"\b(?:dining|living[\s-]?room|drawing[\s-]?room|coffee|study|bedside|"
    r"centre|center|side|coffee)\s+table\b|"
    r"\b(?:over|above|on top of|hanging over)\s+(?:the\s+|a\s+|my\s+)?"
    r"[a-z\s]{0,14}\btable\b")

# "anything besides the wooden ones", "other than white" -- the operator and
# then what it rules out. Kept short: the exclusion is the next word or two,
# not the rest of the sentence.
NEGATION = re.compile(
    r"\b(?:besides|other than|apart from|except(?:\s+for)?|excluding|"
    r"rather than|instead of|but not|not|no)\s+"
    r"(?:the\s+|a\s+|any\s+)?(?:very\s+)?"
    r"([a-z]{3,}(?:[\s-][a-z]{3,})?)")

# Words that carry no exclusion of their own -- "not the LOOKING ones".
_NEG_STOPWORDS = frozenset("""
looking ones one fans fan kind kinds sort sorts type types style styles
thing things stuff models model please really very much too and but the
""".split())

# Series names, so "classic fans" reaches the Classical Vintage range rather
# than the single fan called Classic.
SERIES_RULES = [
    ("classical",  r"\bclassic(?:al)?\b|\bvintage\b|\bheritage\b|\btraditional\b"),
    ("wooden",     r"\bmodern wooden\b|\bwooden series\b"),
    ("exotic",     r"\bexotic\b"),
    ("tropical",   r"\btropical\b"),
    ("industrial", r"\bindustrial\b"),
    ("royal",      r"\broyal\b|\btripod\b"),
    ("simply modern", r"\bsimply modern\b|\bminimal(?:ist)? series\b"),
]

# A generic request ("i want X fans") asks for a kind of fan, not for the one
# product whose name happens to start with X.
GENERIC_REQUEST = re.compile(
    r"\b(?:i want|i need|show me|give me|list|any|some|looking for|"
    r"do you have|what)\b[^.]{0,24}\bfans\b")


# Someone asking for "the list" wants to scan names, not squint at a carousel
# of twelve cards. Someone asking to "show me" wants to look at them. When the
# wording does not say which, ask once rather than guessing.
# Any request for SEVERAL fans is a list, whatever word they used for it.
# "Give me the list of..." and "I want fans without remote" both end in a
# grid of twelve cards, and both are worth asking about -- once.
LIST_REQUEST = re.compile(
    r"\b(?:give|get|send|share)\s+(?:me\s+)?(?:the\s+|a\s+)?list\b|"
    r"\blist\s+(?:me\s+)?(?:all|the|out|of|every|down)?\b|"
    r"\bshow\s+me\s+options?\b|\bwhat\s+are\s+my\s+options?\b|"
    r"\bnames?\s+of\s+(?:all\s+)?(?:the\s+)?fans?\b|"
    r"(?:show|give|send)\s+me\s+(?:some\s+|all\s+|the\s+)?[\w\s]{0,24}\bfans?\b|"
    r"\bi\s+(?:want|need)\s+[\w\s]{0,24}\bfans?\b|"
    r"\b(?:which|what)\s+fans?\b|\bdo you have\s+[\w\s]{0,20}\bfans?\b|"
    r"\brecommend\s+[\w\s]{0,20}\bfans?\b")

# ...unless they already said how they want it, in which case give them that
# and do not ask.
WANTS_CARDS = re.compile(
    r"\bcards?\b|\bcarousel\b|\bimages?\b|\bpictures?\b|\bphotos?\b|"
    r"\bvisual\w*|\bwith specs?\b|\bwith prices?\b")
WANTS_TEXT = re.compile(
    r"\btext\s+(?:only|list)\b|\bjust\s+(?:the\s+)?names?\b|"
    r"\bnames?\s+only\b|\bonly\s+(?:the\s+)?names?\b|"
    r"\bname\s+list\b|\bplain\s+list\b|\bwithout\s+(?:the\s+)?(?:cards?|"
    r"images?|pictures?)\b")


def _format_stated(q: str) -> str | None:
    """'cards', 'text', or None if they did not say."""
    if WANTS_TEXT.search(q):
        return "text"
    if WANTS_CARDS.search(q):
        return "cards"
    return None

LIST_CHOICE = "\U0001F4CB List (text names only)"
CARD_CHOICE = "\U0001F3B4 Visual cards (with specs & prices)"
FULL_LIST_CHOICE = "Expand full list"

# How many names go in a text list before it needs an "expand" chip.
LIST_PREVIEW = 25


def _wants_list(question: str) -> bool:
    q = _fix_typos(question.lower())
    return bool(LIST_REQUEST.search(q)) and _format_stated(q) is None


def _list_sizes(r: dict) -> str:
    """The sizes a fan comes in, the way the BD team says them: 40", 52", 60".

    The site writes them several ways -- "1016 mm - (40'')", "1067 mm - 42\"",
    "36 inches / 900 mm" -- so read the inch figure where it is stated and
    convert the millimetres only where it is not. Exhaust and recessed fans
    are a panel, not a sweep ("194 x 194 mm"); that is their size, so it is
    shown as written.
    """
    inches, panel = set(), ""
    for part in str(r.get("sweeps") or "").split(";"):
        part = part.strip()
        if not part:
            continue
        if re.search(r"\d\s*(?:mm)?\s*[x\u00d7]\s*\d", part):
            panel = panel or re.sub(r"\s*[x\u00d7]\s*", " \u00d7 ", part)
            continue
        m = re.search(r"(\d{2,3})\s*(?:''|\"|\u201d|\u2033|inch)", part)
        if m:
            inches.add(int(m.group(1)))
            continue
        m = re.search(r"(\d{3,4})\s*mm", part)
        if m:
            inches.add(round(int(m.group(1)) / 25.4))
    if not inches:
        inches = {round(mm / 25.4) for mm in (r.get("sweep_mm") or [])}
    if inches:
        return ", ".join(f'{n}"' for n in sorted(inches))
    return panel


def _as_text_list(rows: list[dict], total: int, limit: int = LIST_PREVIEW) -> str:
    """Numbered names and prices, in plain text.

    Plain, not markdown: the client types the reply out with textContent, so
    asterisks would arrive as asterisks.
    """
    # Atom, Cliff and Edge each come as a ceiling AND a wall mount. Cut to the
    # short name, an A-Z list showed "Atom" twice and read as a duplicate.
    seen = collections.Counter(short_name(r.get("title", "")) for r in rows)
    lines = []
    for i, r in enumerate(rows[:limit], 1):
        lo = int(r.get("price_min") or 0)
        hi = int(r.get("price_max") or lo)
        price = f"Rs{lo:,}" if lo == hi else f"Rs{lo:,} - Rs{hi:,}"
        title = r.get("title", "")
        name = short_name(title)
        if seen[name] > 1:
            rest = re.split(r"\s*[-\u2013]\s*", title, maxsplit=1)
            if len(rest) == 2 and rest[1]:
                name = f"{name} ({re.sub(r'^Stylish\s+', '', rest[1])})"
        size = _list_sizes(r)
        size = (size + " \u2014 ") if size else ""
        lines.append(f"{i}. {name} \u2014 {size}{price}")
    out = "\n".join(lines)
    if total > len(lines):
        out += f"\n\n...and {total - len(lines)} more."
    return out


# "alphabetically", "A to Z", "sorted by name".
ALPHA_ORDER = re.compile(
    r"\balphabetic(?:al)?(?:ly)?\b|\ba\s*(?:-|to)\s*z\b|"
    r"\b(?:sort(?:ed)?|order(?:ed)?|arrange[d]?)\s+(?:them\s+)?by\s+name\b|"
    r"\bby\s+name\b|\babc\s+order\b")

BROWSE_CUE = re.compile(
    r"\bshow\b|\blist\b|\bgive me\b|\bfind me\b|\bwhich fans\b|"
    r"\bwhat fans\b|\ball the\b|\bdo you have\b|\bi want\b|\bi need\b|"
    r"\bwhich models?\b|\bwhat models?\b|\bwhich ones\b|\bclassified as\b|"
    r"\brecommend\b|\bsuggest\b|\bneed a\b|\bwant a\b")


@lru_cache(maxsize=1)
def _filter_schema() -> dict:
    """FanQuery as a JSON schema, for grammar-constrained decoding.

    Derived from the model rather than written out, so a new filter field
    cannot silently go missing from what the parser is allowed to return.
    """
    return FanQuery.model_json_schema()


# Exclusions ("not the wooden ones", "other than white") are parsed here now,
# so sending them to the model only lost the running search: the model's
# answer is grounded against THIS turn's words, which a bare refinement does
# not repeat. What still needs the model is genuine comparison.
NEEDS_LLM = re.compile(
    r"\b(versus|vs|compare|difference|which is better)\b"
)


class FanQuery(BaseModel):
    """The only vocabulary the bot can filter on."""

    intent: Optional[Literal["search", "browse_all", "greeting", "capabilities",
                             "thanks", "farewell", "about_self", "company",
                             "unsupported_attribute", "not_product",
                             "escalate"]] = Field(
        None,
        description=(
            "'search' when the customer named at least one thing to filter on. "
            "'browse_all' ONLY when they explicitly want the whole range "
            "('show me everything', 'what do you sell'). "
            "'greeting' for hello and small talk, 'thanks' when they thank you, "
            "'farewell' when they are signing off. "
            "'capabilities' when they ask what you can do or how you can help. "
            "'unsupported_attribute' when they asked about a product attribute "
            "that has NO field below (noise in decibels, warranty length, colour "
            "temperature, voice assistants, stock, delivery time). "
            "'not_product' for anything else -- including general knowledge "
            "and questions about people, places or events we have nothing to do "
            "with ('who is dinesh', 'what is the capital of France', 'who won "
            "the match', 'how to code'). For those ALSO set out_of_scope_topic "
            "to what was asked about, in the customer's own words, so the reply "
            "can name it. Never treat such a question as a product search."
        )
    )
    unsupported_attribute: Optional[str] = Field(
        None, description="If intent is unsupported_attribute, the attribute in plain words."
    )
    out_of_scope_topic: Optional[str] = Field(
        None, description="If intent is not_product, what was asked about, in plain words."
    )
    unknown_model: Optional[str] = Field(
        None, description="A fan name the customer used that we do not stock."
    )
    room: Optional[RoomT] = None
    has_pullchain: Optional[bool] = Field(
        None, description="True for pull chain / pullchain / chain-operated fans."
    )
    remote: Optional[Literal["included", "optional", "none"]] = Field(
        None,
        description=(
            "'included' = remote in the box. 'optional' = can be integrated but is "
            "not included. Use 'included' when a customer asks for a fan 'with remote'."
        ),
    )
    light: Optional[Literal["included", "optional", "none"]] = Field(
        None, description="'none' when the customer wants a fan WITHOUT a light."
    )
    is_bldc: Optional[bool] = Field(None, description="BLDC / energy-efficient motor. A 'DC fan' is a BLDC fan.")
    summer_winter: Optional[bool] = Field(None, description="Reversible summer/winter mode.")
    is_new: Optional[bool] = Field(
        None, description="True for new arrivals / latest models / 'what's new'."
    )
    colour: Optional[str] = Field(
        None, description="A colour or finish word, e.g. black, walnut, brass, white."
    )
    cfm_min: Optional[int] = Field(
        None,
        description="Minimum airflow in CFM, e.g. 'over 8000 CFM'.",
    )
    colour_not: Optional[str] = Field(
        None,
        description=(
            "A finish the customer ruled OUT -- 'anything but white', 'other "
            "than teak'. Several are separated by '|'."
        ),
    )
    extra_not: Optional[str] = Field(
        None,
        description="A feature the customer ruled OUT, e.g. 'wooden'.",
    )
    connectivity: Optional[Literal["bluetooth", "smart_home"]] = Field(
        None,
        description=(
            "'bluetooth' for Bluetooth / app-paired fans, 'smart_home' for fans "
            "that work with a smart-home system or voice assistant."
        ),
    )
    extra: Optional[Literal[tuple(EXTRAS)]] = Field(  # type: ignore[valid-type]
        None,
        description=(
            "A stated feature: 'multicolour' (colour-changing LED), 'dimmable', "
            "'speaker' (built-in audio), 'reversible' (summer/winter), 'anti_dust'."
        ),
    )
    category: Optional[Literal[tuple(CATEGORIES)]] = Field(  # type: ignore[valid-type]
        None,
        description=(
            "The kind of fan asked for: exhaust, wall, pedestal (tripod/standing), "
            "recessed, hugger (low-ceiling), fandelier (chandelier), outdoor, "
            "smart, ceiling, table."
        ),
    )
    price_min: Optional[float] = None
    price_max: Optional[float] = None
    sweep_min_mm: Optional[int] = None
    sweep_max_mm: Optional[int] = None
    blades: Optional[int] = None
    blades_min: Optional[int] = Field(None, description="At least this many blades.")
    series: Optional[str] = Field(
        None,
        description=("Product series: classical, modern, wooden, exotic, tropical, "
                     "industrial, royal, smart, hugger, recessed."),
    )
    material: Optional[str] = Field(
        None,
        description=("Blade material as printed on the spec sheet: abs, acrylic, "
                     "alumini, wood, plywood, steel, rattan, cane, fib, "
                     "hand painted, handcrafted."),
    )
    watt_max: Optional[int] = Field(None, description="Power draw at most this many watts.")
    watt_min: Optional[int] = None
    product_type: Optional[Literal["Ceiling Fans", "Other Fans"]] = None
    product_name: Optional[str] = Field(
        None,
        description=(
            "A specific model the customer named, e.g. 'Salsa', 'Chakra', 'Vienna DC'. "
            "Set this whenever they ask about one fan by name."
        ),
    )
    ceiling_ft: Optional[float] = Field(
        None, description="Ceiling height in feet, if the customer mentions one."
    )
    room_sqft: Optional[float] = Field(
        None, description="Room area in square feet, if they give dimensions or an area."
    )
    want_all: Optional[bool] = Field(
        None, description="True when they ask to see 'all' results rather than a top few."
    )
    sort: Literal["price_asc", "price_desc", "name", "newest",
                  "sweep_asc", "sweep_desc", "airflow_desc",
                  "watt_asc"] = Field(
        "newest",
        description=(
            "Default 'newest'. Use 'price_asc' ONLY when the customer explicitly "
            "asks for the cheapest / least expensive / lowest price. Use 'name' "
            "when they ask for alphabetical, A to Z, or by-name order."
        ),
    )


def _system(active: dict | None) -> str:
    base = f"""You turn a customer's question about Acme fans into a search filter.

You are NOT answering the question. You never state product facts, prices or
model names -- a separate system does that from the real catalogue.

Rooms: {", ".join(ROOMS)}.
Sweep is in mm (52 inch = 1321 mm, 48 inch = 1219 mm, 56 inch = 1422 mm).
Prices are Indian Rupees; "20k" means 20000.

Customers misspell things ("pullcahin", "bedrom", "remot"). Read through the
typo to what they meant.

Fan physics, sizing rules, noise, mounting height, and questions about the
catalogue as a whole ("what sizes do you stock", "which fans come in two
sizes") are answered before you are called, from the real catalogue. If one
still reaches you, return 'search' with no fields rather than inventing one.

Anything mentioning blades, sweep, size, noise, height, airflow, CFM, ceiling,
motor, installation or a room is a fan question, however oddly it is phrased.
Never treat it as out of scope -- that is only for subjects with nothing to do
with fans or the home, like weather, sport or share prices.

Only use intent 'search' if the customer named at least one thing to filter on.
If they said something vague like "show me fans" or "any suggestions", use
'search' with no fields set -- the caller will ask them a follow-up question.
Never invent a filter the customer did not ask for, and never fall back to an
empty filter just because you did not understand: if they clearly asked about a
property you have no field for, use 'unsupported_attribute' instead.

A bare model name is a request to SEE that fan. Some names are also finishes
("Maple", "Cherry"); when a word is both, it is the model. Set product_name and
nothing else -- never answer a lone model name as a colour question, and never
return only text where the customer asked for a product.

If the question is not about fans at all -- a person, a place, an event, a
recipe, code, general knowledge ("who is dinesh", "what is the capital of
France", "who won the match") -- use intent 'not_product' and put what they
asked about in out_of_scope_topic. Do NOT treat an unfamiliar proper noun as a
model name, and do NOT return an empty search: an empty search makes the caller
ask "what kind of fan are you looking for?", which reads as if their question
was never heard.

Being unable to filter is completely different from there being no such fan."""

    if active:
        active = {k: v for k, v in active.items()
                  if k not in ("product_name", "want_all", "intent", "unsupported_attribute")}
    if active:
        base += (
            f"\n\nThis is a follow-up. The filter currently applied is:\n{json.dumps(active)}\n"
            "Carry those values forward and change only what the new message asks to "
            "change. If they clearly start a new search, drop the old filter."
        )
    return base


def _infer_intent(q: "FanQuery") -> str:
    """Fill in an omitted intent from what the model did give us."""
    if q.unsupported_attribute:
        return "unsupported_attribute"
    if q.product_name:
        return "search"
    if any(getattr(q, k, None) is not None for k in FILTER_FIELDS):
        return "search"
    return "search"  # no filters -> the caller asks a follow-up question


def _log_miss(question: str, q: FanQuery) -> None:
    """Unanswerable questions are the roadmap for what to add to Shopify next."""
    MISS_LOG.parent.mkdir(exist_ok=True)
    with MISS_LOG.open("a") as f:
        f.write(json.dumps({
            "ts": datetime.now(timezone.utc).isoformat(),
            "question": question,
            "intent": q.intent,
            "attribute": q.unsupported_attribute,
        }) + "\n")


def _describe(q: FanQuery, total: int) -> str:
    bits = []
    if q.room:
        bits.append(f"suited to a {ROOM_LABELS.get(q.room, q.room)}")
    if q.colour:
        # "teak|coffee" is how the filter stores an either/or, not how anyone
        # says it out loud.
        bits.append("in " + q.colour.replace("|", " or "))
    if q.series:
        label = {"classical": "Classical Vintage", "wooden": "Modern Wooden",
                 "exotic": "Exotic Fandelier", "tropical": "Trendy Tropical",
                 "industrial": "Refined Industrial", "royal": "Royal Tripods",
                 "simply modern": "Simply Modern"}.get(q.series, q.series.title())
        bits.append(f"from the {label} range")
    if q.material:
        label = {"alumini": "aluminium", "fib": "fibre", "abs": "ABS",
                 "wood": "wooden"}.get(q.material, q.material)
        bits.append(f"with {label} blades")
    if q.has_pullchain:
        bits.append("with a pull chain")
    elif q.has_pullchain is False:
        bits.append("without a pull chain")
    if q.remote == "included":
        bits.append("with a remote in the box")
    elif q.remote == "optional":
        bits.append("where a remote can be added")
    elif q.remote == "none":
        # Not "no remote option" -- most of these can take one, it just is
        # not in the box, and that is the difference the customer is asking
        # about.
        bits.append("that don't come with a remote")
    if q.light == "none":
        bits.append("without a light")
    elif q.light == "included":
        bits.append("with a light")
    elif q.light == "optional":
        bits.append("with an optional light kit")
    if q.extra:
        bits.append({"oscillating": "that oscillate",
                     "retractable": "with retractable blades",
                     "quiet": "with whisper-quiet operation",
                     "wooden": "with wooden blades",
                     "multicolour": "with a multicolour LED",
                     "dimmable": "with a dimmable light",
                     "speaker": "with a built-in speaker",
                     "reversible": "with summer/winter reverse",
                     "anti_dust": "with an anti-dust finish"}[q.extra])
    if q.connectivity == "bluetooth":
        bits.append("with Bluetooth")
    elif q.connectivity == "smart_home":
        bits.append("with smart-home control")
    if q.is_bldc:
        bits.append("with a BLDC motor")
    elif q.is_bldc is False:
        bits.append("with an AC motor")
    if q.summer_winter:
        bits.append("with summer/winter reverse")
    if q.blades:
        bits.append(f"with {q.blades} blades")
    if q.blades_min:
        bits.append(f"with {q.blades_min} or more blades")
    if q.watt_max:
        bits.append(f"drawing under {q.watt_max}W")
    if q.price_max and q.price_min:
        bits.append(f"between Rs{int(q.price_min):,} and Rs{int(q.price_max):,}")
    elif q.price_max:
        bits.append(f"under Rs{int(q.price_max):,}")
    elif q.price_min:
        bits.append(f"over Rs{int(q.price_min):,}")
    if q.sweep_min_mm or q.sweep_max_mm:
        lo, hi = q.sweep_min_mm or 0, q.sweep_max_mm or 9999
        # "884-944 mm" is the tolerance window we search with, not what they
        # asked for. Say it back in inches.
        if q.sweep_min_mm and q.sweep_max_mm:
            lo_in, hi_in = round(lo / 25.4), round(hi / 25.4)
            mid_in = round((lo + hi) / 2 / 25.4)
            bits.append(f"with a {mid_in}-inch sweep" if hi - lo <= 120
                        else f"with a {lo_in}-{hi_in} inch sweep")
        elif q.sweep_min_mm:
            bits.append(f"{round(lo / 25.4)} inches or larger")
        else:
            bits.append(f"{round(hi / 25.4)} inches or smaller")

    kind = {"twin": "twin-motor", "pedestal": "pedestal", "fandelier": "fandelier",
            "hugger": "low-ceiling",
            "wall": "wall-mounted", "exhaust": "exhaust", "recessed": "recessed",
            "outdoor": "outdoor", "smart": "smart", "ceiling": "ceiling",
            "table": "table"}.get(q.category or "", "")
    noun = ("new " if q.is_new else "") + (kind + " " if kind else "") + \
           "fan" + ("s" if total != 1 else "")
    tail = (" " + " ".join(bits)) if bits else ""
    if total == 0:
        return f"I couldn't find any {noun}{tail}."
    return f"Found {total} {noun}{tail}."


GREETING = ("I'm FanIQ, Acme's fan specialist. "
            "What are you looking for?")

THANKS = "You're welcome. Anything else you'd like to look at?"

ABOUT_SELF_REPLY = (
    "I'm FanIQ, Acme's fan specialist. I read the Acme catalogue and answer "
    "from it -- specs, sizes, finishes, prices and which fan suits a room. "
    "What can I help you find?")

COMPANY_REPLY = (
    "That's a question about Acme rather than the fans themselves, so it's "
    "outside what I can see -- but the team will gladly help:\n\n"
    f"  Email  {CONTACT_EMAIL}\n  Phone  {CONTACT_PHONE}\n\n"
    "I can help you find a fan in the meantime.")



def out_of_scope_reply(topic: str | None = None) -> str:
    """Answer the question that was asked, then offer what we can actually do."""
    tail = ("I can assist with Acme fan specifications, catalog searches, "
            "and room recommendations.")
    if topic == "__language__":
        return "I can only read English at the moment, but " + tail
    if topic:
        return f"I don't have information on {topic}, but {tail}"
    return f"I'm FanIQ. {tail}"


FAREWELL = "Any time. Come back whenever you need a fan."

_FALLBACK_CHIPS = ["Fans with a light", "Fans with a remote",
                   "For a bedroom", "Under Rs 25,000"]

CLARIFY = (
    "Tell me what matters most:\n\n"
    "- the room it's for (bedroom, living room, dining...)\n"
    "- with or without a light\n"
    "- remote or pull chain\n"
    "- a size, or a particular finish\n\n"
    "Or ask \"what's new?\" to see the latest arrivals."
)

# What a customer is actually asking about one named fan. Answer that first --
# a spec dump is not an answer to "how many blades does it have".
ATTR_QUESTIONS = [
    # Order is specificity, not importance. A question naming an explicit
    # measurement must beat the generic size rule: "the CFM rating of the Swan
    # 44-inch fan" was answered with Swan's sizes, because "inch" matched first.
    ("noise",   r"\bdecibels?\b|\bdb\b|how (loud|noisy)|noise level|sound level"),
    ("retract", r"(?<!how )(?<!how do )(?<!how does )"
                r"retractab\w*\s+blades?|blades?\s+retract|\bretractable\b"),
    ("blade_material", r"blades?\s+(?:are\s+)?made of|material.{0,24}\bblades?\b|"
                       r"\bblades?\b.{0,16}material|"
                       r"\b(abs|acrylic|aluminium|aluminum|wooden|wood|plywood|"
                       r"steel|metal|plastic|glass|fibre|fiber|hand[- ]painted)\b"
                       r".{0,24}\bblades?\b|"
                       r"\bblades?\b.{0,12}\b(abs|acrylic|aluminium|aluminum|"
                       r"wooden|wood|steel|metal|plastic)\b"),
    ("blade_finish", r"blades?\s+finish|finish.{0,10}\bblades?\b|blade colou?r"),
    ("height",  r"\bheight\b|how tall|\bdrop\b|top to bottom|\bdownrod\b"),
    ("airflow", r"\bairflow\b|\bair ?flow\b|\bcfm\b|air delivery"),
    ("reverse", r"reverse rotation|reversib|summer.{0,6}winter|winter mode|"
                r"reverse mode|reversible motor"),
    ("power",   r"\bwatt|\bwattage\b|\bpower\b|power consum|\belectricity\b|"
                r"\benergy (use|consum)"),
    ("price",   r"\bprices?\b|\bcosts?\b|how much (is|does|for|are)|how much\?|"
                r"\brate\b|\bmrp\b|\bbudget\b|\bexpensive\b"),
    # light before colour: "what colours does the light change to" is about the
    # light kit, and answering with the blade finish is a different question.
    ("light",   r"\blights?\b|\blamp\b|light kit|\bled\b(?!\s|$)|"
                r"(?<!minion )(?<!invento )(?<!wave brown )(?<!wave white )\bled\b"),
    ("colour",  r"\bcolou?rs?\b|\bfinish\b|\bshades?\b"),
    ("motor",   r"\bmotor\b|\bbldc\b|\b(dc|ac)\s+motor\b"),
    # connectivity before remote, or "app control" is read as "remote control"
    ("connectivity", r"\bapp\b|smart ?home|\balexa\b|google home|"
                     r"voice (control|assistant)|\bwi-?fi\b|\bbluetooth\b|\bsmart\b"),
    ("remote",  r"\bremotes?\b|\bcontrols?\b|pull ?chain"),
    ("blades",  r"\bblades?\b(?!\s*(?:sweep|size|span|diameter|width|length))"),
    ("sizes",   r"\binch|\bsweep\b|\bspan\b|\bsizes?\b|\bdiameter\b|\bmm\b|"
                r"how big|how many size|size options|sweep options|\bvariants?\b|"
                r"available in|comes in|how wide"),
    ("kind",    r"\bis it a\b|\bis this a\b|\bis \w+ an? (fandelier|hugger|ceiling|"
                r"exhaust|wall|pedestal|recessed|smart|outdoor)|"
                r"\b(tower|table|ceiling|wall|pedestal|standing|exhaust) fan or\b|"
                r"\bwhat (?:kind|type) of fan\b"),
    ("rooms",   r"\bsuited\b|\bsuitable\b|which room|best for|good for"),
]


def _cfm(text: str) -> float | None:
    """First CFM figure in an airflow string like \"48''- 7716 CFM | 60''- 11290 CFM\"."""
    m = re.search(r"(\d[\d,]{2,})\s*(?:cfm)?", str(text or "").replace(",", ""))
    return float(m.group(1)) if m else None


# Comparing two named fans is a distinct question from searching for one.
# Before this, "saturn vs avalon price" fell through to the clarify prompt, and
# "which is smaller minion or aari" answered about Minion alone -- an answer
# that looks complete while ignoring half of what was asked.
COMPARE_CUE = re.compile(
    r"\bvs\b|\bversus\b|\bcompare\b|\bcomparison\b|difference between|"
    r"\bor\b.*\bwhich\b|\bwhich\b.*\bor\b|\bcheaper\b|\bpricier\b|"
    r"\bsmaller\b|\blarger\b|\bbigger\b|\bbetter\b|\bquieter\b|"
    r"more powerful|less power|uses less|which one")

# axis -> (label, how to read it off a row, lower-is-better)
_COMPARE_AXES = [
    ("price",   "Price",    lambda r: r["price_min"],                    True),
    ("sweep",   "Sweep",    lambda r: max(r.get("sweep_mm") or [0]) or None, False),
    ("blades",  "Blades",   lambda r: r.get("blades_n"),                 False),
    ("airflow", "Airflow",  lambda r: _cfm(r.get("airflow")),            False),
    ("power",   "Power",    lambda r: min(r.get("watt_values") or [0]) or None, True),
]


def _fmt_axis(axis: str, v) -> str:
    if v is None:
        return "not recorded"
    if axis == "price":
        return f"Rs{int(v):,}"
    if axis == "sweep":
        return f"{round(v / 25.4)} in ({int(v)} mm)"
    if axis == "airflow":
        return f"{int(v):,} CFM"
    if axis == "power":
        return f"{int(v)}W"
    return str(int(v))


# ROUTING RULE 1 -- a specific question gets a specific answer in prose.
# These used to fall through to the full spec sheet, which answers a question
# nobody asked and buries the one they did ask.

ROOM_FIT_CUE = re.compile(
    r"\bcan\b.{0,40}\b(be (put|used|installed|fitted)|go|work|suit)|"
    r"\b(is|are|would)\b.{0,30}\b(ok|okay|fine|good|suitable|right|alright)\b|"
    r"\bsuitable for\b|\bwork(s)? (in|for)\b|\bfit (in|for)\b|"
    r"\bgood (for|in)\b|\bput .{0,20}\bin my\b")

SPECIAL_CUE = re.compile(
    r"what (is|are|makes).{0,25}\bspecial\b|\bspecial (at|about)\b|"
    r"what'?s? (so )?(special|unique|different)|why (should i )?(choose|pick|buy)|"
    r"\bstand ?out\b|\bunique\b|\busp\b|\bbest thing about\b|"
    r"what makes .{0,20} (good|different|better)")


# Rooms where moisture, grease or heat decide the answer, and what we actually
# stock for them. A bathroom question answered with "not recorded" is useless;
# the useful answer is which fans ARE built for it.
WET_ROOMS = {"bathroom", "kitchen", "utility", "outdoor", "balcony"}


# Questions about the catalogue AS A WHOLE. "What sizes do you have" names no
# fan, no room and no feature, so every filter rule missed it and the customer
# got the generic "tell me what matters most" -- for a question the catalogue
# answers exactly.
SWEEP_LIST_CUE = re.compile(
    r"(?:list|all|every|full range|how many|what|which)\b[^?]{0,30}"
    r"\b(?:sweep|size)s?\b[^?]{0,25}\b(?:available|have|stock|offer|are there|"
    r"in list|options|exist)|"
    r"\b(?:sweep|size)s?\b[^?]{0,20}\b(?:available|list|options)\b|"
    r"(?:show|give|tell)[^?]{0,25}\b(?:sizes|sweeps)\b")

MULTI_SIZE_CUE = re.compile(
    r"(?:multiple|more than one|several|different|two|both)\b[^?]{0,20}"
    r"\b(?:sweep|size)s?\b|"
    r"\b(?:sweep|size)s?\b[^?]{0,20}(?:for (?:the )?same fan|same model|"
    r"per (?:fan|model))|"
    r"(?:which|what|any)\b[^?]{0,20}(?:model|fan)s?\b[^?]{0,25}"
    r"(?:multiple|more than one|both|two)\b[^?]{0,15}\b(?:sweep|size)s?\b")

# "available in 20 and 24 inches" -- two explicit sizes, both wanted.
SIZES_BOTH = re.compile(
    r"(?<![\d,.])(\d{2,3})\s*(?:inch(?:es)?|\"|'')?\s*(?:and|&|,|\+)\s*"
    r"(\d{2,3})\s*(?:inch(?:es)?|\"|'')(?![\d,.])")


# A fan hung inside a false-ceiling tray or cove.
TRAY_CUE = re.compile(r"\b(?:cut ?out|tray|recess|cove|pocket|niche|soffit)\b")


def _tray_fit(bot, question: str) -> str | None:
    """Will a given fan fit inside a false-ceiling tray?

    This was answered "Yes" by reading the 4x4 ft CUTOUT as the room and
    reporting that a 52 inch fan covers 16 sq ft. Both halves were wrong: the
    room is the other number, and a 52 inch fan is 4.3 ft across, so it does
    not fit a 4 ft tray at all.
    """
    q = _fix_typos(question.lower())
    if not TRAY_CUE.search(q):
        return None
    # "52-inch" keeps its hyphen: the typo pass skips tokens carrying digits.
    m_sweep = re.search(r"(?<![\d,.])(\d{2,3})\s*-?\s*(?:inch|\"|'')", q)
    dims = re.findall(r"(?<![\d,.])(\d{1,3})\s*(?:feet|foot|ft|')?\s*"
                      r"(?:x|by)\s*(\d{1,3})(?![\d,.])", q)
    if not m_sweep or not dims:
        return None
    sweep_in = int(m_sweep.group(1))
    # The tray is the SMALLER of the two squares; the room is the larger.
    areas = sorted((int(a) * int(bq), int(a), int(bq)) for a, bq in dims)
    tray = areas[0]
    room = areas[-1] if len(areas) > 1 else None
    tray_ft = min(tray[1], tray[2])
    sweep_ft = sweep_in / 12

    lead = (f"No -- a {sweep_in} inch fan is {sweep_ft:.1f} ft across, and the "
            f"tray is {tray_ft} ft. The blades would not physically clear the "
            f"sides.")
    if sweep_ft + 1.5 <= tray_ft:
        lead = (f"It fits. A {sweep_in} inch fan is {sweep_ft:.1f} ft across "
                f"inside a {tray_ft} ft tray, leaving about "
                f"{(tray_ft - sweep_ft) * 12 / 2:.0f} inches at each blade tip.")
    body = (" Even where it does fit, a fan recessed inside a tray starves: it "
            "draws air from above the blades, and a close wall on every side "
            "chokes that intake and sends the air round in the tray instead of "
            "down into the room. The rule of thumb is at least 18 inches from "
            "the blade tips to any wall, and the same again above them. Hang "
            "the fan on a downrod so the blades sit BELOW the tray opening, "
            "level with the main ceiling or a little under it -- that is what "
            "the tray is for, and it looks deliberate rather than buried.")
    if room:
        band = recommended_sweep(room[0])
        body += (f" For the {room[1]}x{room[2]} ft room itself -- {room[0]} sq "
                 f"ft -- the guide calls for {band['min_in']}-{band['max_in']} "
                 f"inches, so the size you are asking about is right for the "
                 f"space; it is the tray that is the constraint.")
    return lead + body


def _catalog_aggregate(bot, question: str) -> str | None:
    """Answer a question about the catalogue as a whole, from the catalogue.

    These are aggregates -- "what sizes exist", "which fans come in more than
    one" -- so they are computed off the real variants every time rather than
    guessed by a model or kept in a list that goes stale.
    """
    q = _fix_typos(question.lower())

    m = SIZES_BOTH.search(q)
    if m and re.search(r"\b(model|fan)s?\b|available|come|comes|both", q):
        wanted = [int(m.group(1)), int(m.group(2))]
        hits = models_offering_sizes(bot.catalog.rows, wanted)
        if hits:
            lines = [f"- {n} -- " + ", ".join(f'{i}"' for i in sizes)
                     for n, sizes in hits[:12]]
            return (f"{len(hits)} fan{'s' if len(hits) > 1 else ''} come in both "
                    f"{wanted[0]}\" and {wanted[1]}\":\n\n" + "\n".join(lines))
        # Say what IS true rather than returning a range that looks like a hit.
        near = [(n, s) for n, s in models_with_multiple_sweeps(bot.catalog.rows)
                if any(abs(i - wanted[0]) <= 2 for i in s)
                or any(abs(i - wanted[1]) <= 2 for i in s)]
        extra = ("" if not near else
                 " Closest: " + "; ".join(f"{n} in " + ", ".join(f'{i}\"' for i in s)
                                          for n, s in near[:3]) + ".")
        return (f"No single fan is made in both {wanted[0]}\" and "
                f"{wanted[1]}\".{extra}")

    if MULTI_SIZE_CUE.search(q):
        multi = models_with_multiple_sweeps(bot.catalog.rows)
        if not multi:
            return None
        lines = [f"- {n} -- " + ", ".join(f'{i}"' for i in sizes)
                 for n, sizes in multi[:15]]
        return (f"{len(multi)} of our fans are made in more than one sweep:\n\n"
                + "\n".join(lines))

    # "What is the smallest sweep" wants one number, not the whole list.
    m_sup = re.search(r"\b(smallest|largest|biggest|widest|maximum|minimum|"
                      r"max|min)\b[^?]{0,30}\b(sweep|size)\b", q)
    if m_sup:
        sizes = sweep_inventory(bot.catalog.rows)
        if sizes:
            want_big = m_sup.group(1) in ("largest", "biggest", "widest",
                                          "maximum", "max")
            pick = sizes[-1] if want_big else sizes[0]
            named = [n for n, ss in
                     [(short_name(r["title"]),
                       {round(mm / 25.4) for mm in (r.get("sweep_mm") or [])})
                      for r in bot.catalog.rows] if pick in ss]
            who = (" -- " + ", ".join(sorted(named)[:4])) if named else ""
            return (f"The {'largest' if want_big else 'smallest'} sweep we make "
                    f"is {pick} inches{who}. The full range runs "
                    f"{sizes[0]}\" to {sizes[-1]}\".")

    # "Every finish for the Razor model" is a question about one fan. Only
    # answer catalogue-wide when no fan is named.
    _names_in_q = {w for w in re.findall(r"[a-z]{3,}", q)
                   if w in bot.catalog.model_words}
    if not _names_in_q and re.search(r"\b(list|all|every|what|which)\b[^?]{0,30}"
                                r"\b(finish|finishes|colou?rs?)\b", q):
        finishes = finish_inventory(bot.catalog.rows)
        if finishes:
            return (f"We stock {len(finishes)} finishes:\n\n"
                    + ", ".join(finishes)
                    + "\n\nName one and I'll show the fans in it.")

    # "Genuine wooden blades vs ABS wooden finishes" is two lists, not one.
    if re.search(r"(genuine|real|actual|solid|natural)\b[^?]{0,20}wood|"
                 r"wood\w*[^?]{0,25}(vs|versus|against|or)\b[^?]{0,20}"
                 r"(abs|plastic|finish)", q):
        real, look = wood_split(bot.catalog.rows)
        return (f"Two different things. {len(real)} fans have blades that are "
                f"actually timber -- natural wood, handcrafted wood, plywood or "
                f"cane: " + ", ".join(real[:14])
                + (" and more." if len(real) > 14 else ".")
                + f"\n\nAnother {len(look)} are ABS or acrylic finished to look "
                  f"like wood: " + ", ".join(look[:14])
                + (" and more." if len(look) > 14 else ".")
                + "\n\nThe timber ones are quieter and heavier; the ABS ones do "
                  "not swell in humidity and cost less.")

    if SWEEP_LIST_CUE.search(q):
        sizes = sweep_inventory(bot.catalog.rows)
        if not sizes:
            return None
        return ("We stock these sweeps, smallest to largest:\n\n"
                + ", ".join(f'{i}"' for i in sizes)
                + f"\n\n{len(sizes)} sizes in all, from {sizes[0]}\" to "
                  f"{sizes[-1]}\". Tell me a room or an area and I'll say "
                  "which of them fits.")
    return None


def _room_comparison(bot, question: str) -> tuple[str, list[dict], int] | None:
    """Answer "which is better for a nursery versus a study".

    Two rooms compared is a real question with a real answer, and both of the
    old outcomes were wrong: the out-of-scope guard turned it away, and the
    parser silently kept whichever room it saw first, so the customer got a
    confident answer about one of the two rooms they asked to compare.
    """
    t = _fix_typos(question.lower())
    m = ROOM_COMPARISON.search(t)
    if not m:
        return None
    a, b_ = _room_of(m.group(1)), _room_of(m.group(2))
    if not a or not b_ or a == b_:
        return None

    sq_a, sq_b = ROOM_TYPICAL_SQFT.get(a, 150), ROOM_TYPICAL_SQFT.get(b_, 150)
    la, lb = ROOM_LABELS.get(a, a), ROOM_LABELS.get(b_, b_)
    band_a, band_b = recommended_sweep(sq_a), recommended_sweep(sq_b)
    exposed = [l for r, l in ((a, la), (b_, lb)) if r in EXPOSED_ROOMS]

    if exposed:
        # Size is not what separates these two.
        lead = (f"Different fans, and not because of size: a {exposed[0]} is "
                f"exposed to weather, so it needs a rated outdoor fan with "
                f"sealed bearings. Indoors you can fit anything.")
        rows, total = bot.catalog.search(room=a, is_bldc=True, limit=12)
    elif band_a["min_in"] == band_b["min_in"]:
        lead = (f"The same fan suits both. A {la} and a {lb} are each around "
                f"{sq_a} and {sq_b} sq ft, which the size guide puts in the "
                f"same {band_a['min_in']}-{band_a['max_in']} inch band. Take "
                f"the BLDC motor for either -- it is the quiet one, and in a "
                f"{la} that matters more than anywhere else in the house.")
        rows, total = bot.catalog.search(
            room=a, is_bldc=True,
            sweep_min_mm=band_a["min_mm"] - 15, sweep_max_mm=band_a["max_mm"] + 15,
            limit=12)
    else:
        bigger, smaller = ((lb, band_b, sq_b), (la, band_a, sq_a)) \
            if sq_b > sq_a else ((la, band_a, sq_a), (lb, band_b, sq_b))
        lead = (f"They need different sizes. A {smaller[0]} runs about "
                f"{smaller[2]} sq ft -- a {smaller[1]['min_in']}-"
                f"{smaller[1]['max_in']} inch sweep. A {bigger[0]} is nearer "
                f"{bigger[2]} sq ft and wants {bigger[1]['min_in']}-"
                f"{bigger[1]['max_in']} inches to move the same air without "
                f"running fast enough to be heard.")
        rows, total = bot.catalog.search(
            is_bldc=True,
            sweep_min_mm=smaller[1]["min_mm"] - 15,
            sweep_max_mm=bigger[1]["max_mm"] + 15, limit=12)
    # Advice with nothing to look at is half an answer. The room tag is the
    # narrowest of these filters and the least important -- a 36 inch BLDC fan
    # suits a nursery whether or not the catalogue tagged it "kids".
    if not rows:
        rows, total = bot.catalog.search(
            is_bldc=True,
            sweep_min_mm=min(band_a["min_mm"], band_b["min_mm"]) - 15,
            sweep_max_mm=max(band_a["max_mm"], band_b["max_mm"]) + 15,
            limit=12)
    return lead, rows, total


def _room_fit(bot, question: str, row: dict, room: str | None) -> str | None:
    """"Can Phoenix go in my kitchen?" -- answered from what we actually list.

    The catalogue records where each fan is recommended. That is a real answer
    either way, and it is the honest one: inventing a yes for a room the maker
    did not list is how a customer ends up with the wrong fan.
    """
    if not room or not ROOM_FIT_CUE.search(question.lower()):
        return None
    name = short_name(row["title"])
    listed = row.get("rooms_raw") or []
    label = ROOM_LABELS.get(room, room)

    if room in (row.get("room_tags") or []):
        # Say WHY it suits the room, from its own specs.
        because = []
        if row.get("blade_material"):
            because.append(f"{row['blade_material'].lower()} blades")
        cfm = _cfm(row.get("airflow"))
        if cfm:
            because.append(f"{int(cfm):,} CFM of airflow")
        why = (" It has " + " and ".join(because) + "." if because else "")
        return (f"Yes -- {name} is recommended for {label} use.{why} "
                f"Acme list it for {', '.join(listed).lower()}.")

    # Not listed. Name what IS built for the room rather than trailing off.
    alt, n = bot.catalog.search(room=room, limit=3)
    if room in WET_ROOMS and not alt:
        alt = [r for r in bot.catalog.rows if "exhaust" in r["categories"]][:3]
        n = len(alt)
    where = (", ".join(listed).lower() if listed else "indoor rooms")
    tail = ""
    if alt:
        names = _join([short_name(r["title"]) for r in alt[:3]])
        if room in WET_ROOMS:
            tail = (f" For {label} use, which sees moisture and grease, we "
                    f"recommend {names}.")
        else:
            tail = f" For {label} we list {names}."
    return (f"{name} is designed for {where}, so it isn't the right pick for "
            f"{label}.{tail}")


FEATURE_CUE = re.compile(
    r"\bfeatures?\b|\bhighlights?\b|\bkey points?\b|"
    r"\bwhat\b.{0,30}\b(?:offer|have|come[sd]? with|include[sd]?|get)\b|"
    r"\bcomes? with\b|\bselling points?\b|\bwhat'?s good about\b|"
    r"\btell me the (?:key|main|top)\b|\bsum(?:mary|marise|marize)\b")


def _mark_matching_sweep(cards: list[dict], lo: int | None, hi: int | None) -> None:
    """Say WHICH size matched when a sweep filter is running.

    A fan qualifies if ANY of its sizes falls in the band, so Falcon (40, 52,
    60, 72) legitimately answers a 32-42 inch search on its 40 inch option.
    The card listed every size though, so a 72 inch figure appeared under a
    "32-42 inch" recommendation and read like the filter had leaked.
    """
    if lo is None and hi is None:
        return
    for c in cards:
        mm = [int(m.group(1)) for m in
              re.finditer(r"(\d{3,4})\s*mm", str(c.get("sweeps") or ""))]
        hits = [x for x in mm
                if (lo is None or x >= lo) and (hi is None or x <= hi)]
        if hits and len(mm) > 1:
            c["matched_sweep"] = "; ".join(
                f"{round(x / 25.4)}\u2033 ({x} mm)" for x in sorted(hits))


def _model_intro(row: dict) -> str:
    """One line above a product card: which fan this is, and its finishes.

    Deliberately one line. The card carries every spec, and a paragraph here
    is the duplication that made the old layout unreadable.
    """
    name = short_name(row["title"])
    finishes = [f.strip() for f in
                re.split(r"[;|]", str(row.get("blade_colour")
                                      or row.get("colors") or ""))
                if f.strip()]
    # strip the "Blades : " prefix Shopify variant labels sometimes carry
    finishes = [re.sub(r"^\s*blades?\s*[:\-]\s*", "", f, flags=re.I)
                for f in finishes]
    if finishes:
        return (f"Here are the details for the {name} fan model "
                f"(available in {_join(finishes)}):")
    return f"Here are the details for the {name} fan model:"


def _feature_summary(bot, question: str, row: dict) -> str | None:
    """The Features tab, verbatim.

    Acme write these themselves and they are what the product page shows,
    so the honest answer is to list them -- not to paraphrase them into a spec
    line. Summarising lost "Reversible dual-colour blades" and "Classic
    housing detailing" and replaced them with numbers already on the card.
    """
    if not FEATURE_CUE.search(question.lower()):
        return None
    # A question that names one field ("come with a remote?", "what light does
    # it have?") is answered by that field, not by a summary of everything.
    if _asked_attribute(question, bot.catalog.colour_words,
                         bot.catalog.model_words):
        return None

    feats = [f.strip().rstrip(".") for f in (row.get("features") or "").split(";")
             if f.strip()]
    if not feats:
        # Nothing on the Features tab -- say so rather than inventing a list
        # out of the spec table.
        return (f"Acme don't list features for "
                f"{short_name(row['title'])}; the specs are on the card below.")

    # No lead-in: the bullets ARE the answer, and a header just pushes the
    # card further down the screen.
    return "\n".join("- " + f for f in feats)


def _what_makes_special(bot, question: str, row: dict) -> str | None:
    """What sets this fan apart, from its own feature list and the range."""
    if not SPECIAL_CUE.search(question.lower()):
        return None
    name = short_name(row["title"])
    feats = [f.strip() for f in (row.get("features") or "").split(";") if f.strip()]
    if not feats:
        return None

    # A feature only a handful of fans have is what actually distinguishes it;
    # "whisper-quiet operation" is on almost everything and says nothing.
    def norm(s: str) -> str:
        return re.sub(r"[^a-z0-9 ]", " ", s.lower())

    def rarity(f: str) -> int:
        key = " ".join(norm(f).split())
        if not key:
            return len(bot.catalog.rows)
        return sum(1 for r in bot.catalog.rows
                   if key in " ".join(norm(r.get("features") or "").split()))

    ranked = sorted(feats, key=rarity)
    lead = ranked[0]

    rooms = row.get("rooms_raw") or []
    def phrase(f: str) -> str:
        # Lowercase a normal sentence-cased feature, but leave real names and
        # ratings alone: "Water-Proof" and "BLDC" must not become "water-Proof".
        return f if re.search(r"[A-Z]{2,}|[a-z][A-Z]|[a-z]-[A-Z]", f) else f[0].lower() + f[1:]

    bits = [f"{name} stands out for its {phrase(lead)}."]
    rest = [f for f in ranked if f != lead][:2]
    if rest:
        bits.append("It also offers " + ", ".join(phrase(f) for f in rest) + ".")
    if rooms:
        bits.append(f"Acme recommend it for {', '.join(rooms).lower()}.")
    price = (f"Rs{int(row['price_min']):,}" if row["price_min"] == row["price_max"]
             else f"Rs{int(row['price_min']):,}-Rs{int(row['price_max']):,}")
    bits.append(f"It's {price}.")
    return " ".join(bits)


# Architecture and engineering questions. These are not catalogue lookups and
# not product claims: they are the standard rules a fitter or an electrician
# would apply, stated plainly. Where a figure comes from our own range it is
# computed live so it cannot drift from the catalogue.
#
# The rule that governs this whole table: state general engineering guidance
# freely, but NEVER assert a capability of a specific fan that the catalogue
# does not record.

def _tech_stats(bot) -> dict:
    hug = [r for r in bot.catalog.rows if "hugger" in r["categories"]]
    std = [r for r in bot.catalog.rows if "hugger" not in r["categories"]]

    def avg_cfm(rows):
        v = [c for c in (_cfm(r.get("airflow")) for r in rows) if c]
        return sum(v) / len(v) if v else 0

    def avg_w(rows):
        v = [min(r["watt_values"]) for r in rows if r.get("watt_values")]
        return sum(v) / len(v) if v else 0

    drops = [int(m.group(1)) for r in bot.catalog.rows
             for m in [re.search(r"(\d{2,4})", str(r.get("height") or ""))] if m]
    return {
        "total": len(bot.catalog.rows),
        "bldc": sum(1 for r in bot.catalog.rows if r.get("is_bldc")),
        "hug_cfm": avg_cfm(hug), "std_cfm": avg_cfm(std),
        "bldc_w": avg_w([r for r in bot.catalog.rows if r["is_bldc"]]),
        "ac_w": avg_w([r for r in bot.catalog.rows if not r["is_bldc"]]),
        "drop_lo": min(drops) if drops else 0, "drop_hi": max(drops) if drops else 0,
        "multi": sum(1 for r in bot.catalog.rows if "multicolour" in r["extras"]),
        "retract": sum(1 for r in bot.catalog.rows if "retractable" in r["extras"]),
        "fandeliers": sum(1 for r in bot.catalog.rows if "fandelier" in r["categories"]),
    }


TECH_RULES = [
    ("fandelier_vs_fan",
     r"fandelier.{0,30}(differ|versus|vs\b|compared|difference)|"
     r"(differ|difference).{0,30}fandelier|what (is|are) (a )?fandelier",
     lambda s: (
         f"A Fandelier is a ceiling fan and a decorative light fitting in one "
         f"body -- it hangs and reads like a chandelier, and many have blades "
         f"that fold away so it looks like a light when it is off. A standard "
         f"LED ceiling fan puts function first: an exposed blade span sized for "
         f"airflow, with a light kit added underneath. We list {s['fandeliers']} "
         f"Fandeliers, {s['retract']} of them with retractable blades.")),

    ("blade_count_physics",
     r"(use|point|benefit|advantage|purpose|why|better|difference).{0,30}"
     r"\b(more|extra|number of|many|few|less|fewer|3|4|5|three|four|five)\b"
     r".{0,20}blades?|"
     r"blades?.{0,25}(count|number).{0,25}(matter|differ|better|use)|"
     r"(do|does|will).{0,20}(more|extra|additional|fewer|less).{0,10}blades?"
     r".{0,30}(slow|speed|faster|slower|reduce|affect)|"
     r"how many blades.{0,20}(should|best|better|need)",
     lambda s: (
         "Blade count trades speed of air against smoothness of it. Three "
         "blades meet less drag, so the motor spins them faster and they move "
         "more air per watt -- the higher CFM at top speed, and the choice for "
         "a living room or anywhere you want to feel the breeze. Four and five "
         "blades push a wider, steadier column with less turbulence and less "
         "noise, which is why they suit bedrooms and studies. On a BLDC motor "
         f"the gap narrows: {s['bldc']} of our {s['total']} fans use one, and "
         "the electronics hold speed steady whichever blade count you pick.")),

    ("sizing_principle",
     r"how.{0,25}(do|to|should|can|would).{0,25}(i|we|you).{0,25}"
     r"(select|choose|pick|decide|know|work out).{0,30}"
     r"(fan|blade|sweep|size)|"
     r"how.{0,20}(select|choose|pick).{0,25}(fan|blade|sweep).{0,20}size|"
     r"(what|which).{0,20}size.{0,20}(fan|blade).{0,20}(should|do|for).{0,20}room|"
     r"sizing (rule|guide|principle|logic)",
     lambda s: (
         "Match the sweep to the floor area, not to the ceiling. Acme's "
         "guide runs: under 90 sq ft take a 20-32 inch fan; 90-140 sq ft a "
         "32-42; 140-200 sq ft a 42-52; 200-280 sq ft a 52-72; and above 280 "
         "sq ft either a 72-100 inch fan or two fans spaced apart. Measure "
         "length by breadth and read off the band -- a fan sized down whines "
         "at full speed to do a job it is too small for, and one sized up "
         "runs slow and quiet. Then hang it over where people actually sit "
         "rather than dead centre.")),

    ("does_it_hum",
     r"(does|do|will|is|are).{0,25}(fan|it|they|this|these).{0,20}"
     r"(make|produce|have|create).{0,10}(noise|sound|hum)|"
     r"(is|are).{0,20}(it|they|the fan|this fan).{0,15}(noisy|loud|quiet|silent)|"
     r"how (loud|noisy|quiet).{0,20}(is|are)|"
     r"(why|what causes?|what makes?).{0,30}(motor|fan|it|they).{0,20}"
     r"(hums?|humming|buzz\w*|noisy|noise)|"
     r"(hum|humming|buzz\w*).{0,30}(eliminat|remove|avoid|stop|fix|prevent)|"
     r"(?:bldc|dc motor).{0,30}(?:eliminat|remove|stop|avoid).{0,20}"
     r"(?:hum|noise|buzz)|"
     r"(noise|sound) level.{0,20}(of|for).{0,15}(a |the )?fan",
     lambda s: (
         "It depends on the motor. An AC induction motor carries a mild hum -- "
         "the mains frequency in the windings -- which you notice in a quiet "
         "bedroom at low speed. A BLDC motor is driven by electronics rather "
         "than mains hum, and runs close to silent: roughly 35-40 dB at "
         f"working speed, below a fridge. {s['bldc']} of our {s['total']} fans "
         "are BLDC, and after that the sound you hear is air over the blades, "
         "not the motor. Wobble is not the motor either -- it is a loose "
         "canopy or an unbalanced blade, and it is fixable.")),

    ("which_direction",
     r"(clockwise|anti[- ]?clockwise|counter[- ]?clockwise)|"
     r"(which|what).{0,20}direction.{0,25}(fan|blades?|rotat|spin|turn)|"
     r"(fan|room).{0,30}(still |feels? )?(warm|hot).{0,30}(running|max|full|"
     r"top speed|highest)|"
     r"(direction|rotation).{0,20}(wrong|check|tell|know)",
     lambda s: (
         "In summer the blades should turn ANTICLOCKWISE seen from below, "
         "pushing air straight down -- that is the draught you feel. If the "
         "room feels warm at full speed, the fan is very likely still in its "
         "winter setting, turning clockwise and pulling air up: it is moving "
         "the same air but you feel almost none of it. Stand under the fan and "
         "look up. Blades sweeping right-to-left across the front is "
         "anticlockwise, which is what you want now. Reverse it with the "
         "button on the remote, or the small slider switch on the motor "
         "housing with the fan stopped. Remember a fan cools people, not "
         "rooms -- if nobody is under it, it will not help however it turns.")),

    ("wall_regulator_on_bldc",
     r"(third[- ]party|normal|standard|ordinary|existing|old|regular|"
     r"electronic|triac).{0,25}(wall )?(regulator|dimmer|speed controller|"
     r"fan regulator)|"
     r"(regulator|dimmer).{0,30}(bldc|dc motor|remote[- ]controlled fan)|"
     r"(bldc|dc).{0,25}(fan|motor).{0,25}(regulator|wall speed|dimmer)",
     lambda s: (
         "No -- and it can damage the fan. A BLDC fan has its own electronics "
         "between the mains and the motor, and it expects a clean, full 230 V "
         "supply. A conventional wall regulator works by chopping that "
         "waveform, which the driver board reads as an unstable supply: at "
         "best the fan ignores the regulator, at worst the board overheats and "
         "fails, and that failure is not a manufacturing fault. Leave the "
         "existing regulator turned fully on, or replace it with a plain "
         "switch, and control the fan from its remote. The remote is also "
         "where the summer/winter reverse and the light dimming live.")),

    ("fan_over_stove",
     r"(above|over|near|on top of).{0,25}(gas |cook|stove|burner|hob|"
     r"chimney|cooktop)|"
     r"(stove|burner|hob|cooktop).{0,30}(fan|blades?|install|mount|safe)",
     lambda s: (
         "Not directly over a burner. Two reasons, and neither is about the "
         "blades falling: rising heat and grease-laden vapour condense on the "
         "blades into a film that dust sticks to and that is very hard to "
         "clean off, and the same updraught fights the fan's downdraught so "
         "you get little airflow for it. Sustained heat also embrittles ABS "
         "over time. Put the ceiling fan over the working or dining side of an "
         "open kitchen rather than the hob, keep an exhaust fan or chimney "
         "directly above the burners, and choose a blade you can wipe -- ABS "
         "or aluminium rather than plywood.")),

    ("air_changes",
     r"\bach\b|air changes? per hour|air exchange|ventilation rate|"
     r"(fresh air|extract).{0,20}(rate|hour)",
     lambda s: (
         "A ceiling fan does not provide air changes at all -- that is a "
         "ventilation figure, and a ceiling fan recirculates the air already "
         "in the room rather than exchanging it with outside. ACH is set by "
         "your exhaust fan, windows or HVAC; for a home gym the usual target "
         "is 6-8 air changes an hour, which is an exhaust sizing question, not "
         "a ceiling fan one. What the ceiling fan gives you is air movement "
         "over the skin, and for a 200 sq ft gym that means a 42-52 inch "
         "sweep -- go to the top of the band, since a gym wants more air "
         "movement than a bedroom of the same size.")),

    ("headroom",
     r"(?:low|short)\w*.{0,30}ceiling.{0,45}(?:tall|head|hit|bump|duck)|"
     r"ceiling.{0,25}(?:low|short)\w*.{0,45}(?:tall|head|hit|bump|duck)|"
     r"(?:tall|head|hit my head|bump|duck|lose my head).{0,45}"
     r"(?:low|short)\w*.{0,25}ceiling|don'?t want to lose my head",
     lambda s: (
         "Then you want a hugger. It mounts flush to the ceiling with no "
         "downrod, so on an 8 ft ceiling the blades sit around 7 ft 4 -- above "
         "the safety minimum, and above anyone's head. A standard fan on even "
         "a 6 inch rod brings the blades to about 7 ft, which is legal and "
         "still feels close if you are tall. Tell me the room and I'll show "
         "you the huggers that fit it.")),

    ("remote_beep",
     r"\bbeep\w*|\bchime\b|\bclick(?:ing)?\b.{0,25}(?:remote|start|turn)|"
     r"(?:remote|fan).{0,25}\bbeeps?\b",
     lambda s: (
         "That beep is the receiver acknowledging the remote, not the motor. "
         "On most of our remotes it can be muted -- hold the speed and light "
         "buttons together for a few seconds until it stops confirming. If "
         "the noise is at start-up rather than at the button press, that is "
         "the motor kicking in, and a BLDC one ramps up silently where an AC "
         "motor jolts. For a nursery both are worth having.")),

    ("looks_like_light",
     r"(?:doesn'?t|does not|not).{0,20}look like a fan|"
     r"hide the blades|blades? (?:hidden|out of sight)|"
     r"looks? like a (?:light|chandelier|lamp)",
     lambda s: (
         f"That is a retractable-blade Fandelier. The blades fold inside the "
         f"body when the fan is off, so it reads as a light fitting, and swing "
         f"out when the motor spins up. We list {s['retract']} of them. Say a "
         f"room or a budget and I'll show you which.")),

    ("air_stuck_corner",
     r"(?:air|cool air|cooling).{0,30}(?:one corner|stays in|doesn'?t reach|"
     r"not reach|hot spot)|"
     r"(?:room|it).{0,20}(?:stays like an oven|gets? (?:very )?hot|like an oven)|"
     r"(?:afternoon|west).{0,15}sun.{0,30}(?:hot|oven|warm)",
     lambda s: (
         "That is an air-distribution problem, not a cooling one. An air "
         "conditioner cools a volume; it does not move it, so the cold air "
         "settles where the vent points. A ceiling fan sized to the room "
         "stirs the whole volume and evens it out -- which also lets you set "
         "the AC two or three degrees higher for the same comfort. Size it "
         "generously for a room that takes afternoon sun: go to the top of "
         "the band, and pick the higher CFM of two fans the same size.")),

    ("twin_head",
     r"two heads?|double[- ]?head\w*|twin[- ]?(?:head|motor|fan)|"
     r"(?:two|2) (?:motors?|fans?) (?:on|in) one|both (?:heads?|sides) spin",
     lambda s: (
         "You mean a twin-motor fan -- one fixture with two motor heads on a "
         "crossbar, each with its own blade set, often aimed independently. "
         "They suit a long room or a high foyer where one central fan leaves "
         "the ends still. Say the room and the budget and I'll show you what "
         "we list.")),

    ("dusty_blades",
     r"(?:hate|tired of|sick of|always|every week).{0,30}(?:clean|dust)|"
     r"dust (?:off|on).{0,15}blades?|blades? (?:get|gets) dusty|"
     r"anti[- ]?dust",
     lambda s: (
         "Two things help. Retractable blades fold inside the housing when "
         "the fan is off, so they collect far less; and a smooth ABS or "
         "acrylic blade wipes clean in one pass where a textured or "
         "hand-painted timber blade holds dust in the grain. Some of our "
         "models also carry an anti-dust coating. Height matters more than "
         "either: a hugger you can reach is cleaned, and a fan at 14 ft is "
         "not.")),

    ("tropical_leaf",
     r"palm ?leaf|leaf[- ]?shaped|banana leaf|tropical (?:vibe|look|style|feel)|"
     r"blades? (?:that )?look like (?:palm|leaves|leaf)",
     lambda s: (
         "You are after our tropical styling -- broad, leaf-profile blades, "
         "usually in a natural or antique timber finish, made for a verandah "
         "or a resort-style room. Tell me the sweep or the room and I'll show "
         "you what we list in that shape.")),

    ("motion_sensor",
     r"motion sensor|turns? on (?:automatically|by itself)|"
     r"when i walk in|occupancy sensor|senses? (?:me|movement)",
     lambda s: (
         "Not on its own -- our fans have no occupancy sensor built in. The "
         "way people do this is to put the fan on a smart switch or a "
         "home-automation relay and let the sensor drive that. Note the "
         "caveat: cutting mains power to a BLDC fan resets it, so it will "
         "come back at its default speed rather than the one you left it on. "
         "For a fan you want to come and go automatically, an AC fan on a "
         "relay behaves more predictably.")),

    ("max_wind",
     r"(?:maximum|max|most|highest|strong\w*).{0,20}(?:wind|air|airflow|breeze)|"
     r"(?:gym|workout|sweat\w*).{0,30}(?:fan|air|wind)|"
     r"need.{0,15}(?:powerful|strong) (?:fan|airflow)",
     lambda s: (
         "For maximum air on people, chase sweep and CFM rather than speed. A "
         "wide fan at moderate RPM moves far more air than a small one "
         "spinning hard, and it does it without the noise. In a gym go one "
         "band above the room's size, take the highest CFM in that band, and "
         "put it over where people actually work rather than the centre. Tell "
         "me the room size and I'll list the highest-airflow fans that fit.")),

    ("light_dimming_memory",
     r"\bdim\w*\b.{0,25}(?:light|brightness|led)|"
     r"(?:light|brightness|led).{0,25}\bdim\w*\b|"
     r"(?:remember|retain|memor\w*|save[sd]?).{0,40}"
     r"(?:light|setting|colou?r|brightness|temperature)|"
     r"(?:wall switch|mains).{0,30}(?:remember|reset|default|setting)",
     lambda s: (
         f"Yes on dimming: our LED models dim from the fan's own remote, "
         f"usually by holding the light button, and {s['multi']} of them also "
         f"cycle warm, neutral and cool white. Memory is the honest caveat -- "
         f"the fan remembers the last setting while it has power, so the "
         f"remote's off button brings it back as you left it, but cutting the "
         f"supply at the wall switch resets it to default on the next "
         f"power-up. If you switch at the wall out of habit, expect to reset "
         f"the colour each time; if you leave the wall switch on and use the "
         f"remote, it holds.")),

    ("coastal_install",
     r"\bseaside\b|\bsea air\b|\bsalt air\b|\bbeach house\b|"
     r"\bnear the sea\b|\bcoastal\b",
     lambda s: (
         "Near the sea the blade material is the decision. ABS neither "
         "corrodes nor swells, so it outlasts everything else in salt air; a "
         "timber blade takes up the humidity and warps, and steel or "
         "aluminium pits. Beyond the blade, look for a damp-rated fan -- IP44 "
         "or better -- with sealed bearings and a powder-coated housing, and "
         "treat even a covered verandah as exposed, because salt carries "
         "further than rain. Tell me the room and the budget and I'll show "
         "you what fits.")),

    ("statement_piece",
     r"(?:super |really |very )?(?:fancy|luxurious|luxury|opulent|grand|"
     r"statement|showpiece|impressive|premium)\b.{0,40}"
     r"(?:room|villa|home|guests?|hall|foyer|lobby)|"
     r"(?:impress|wow|show off to).{0,20}(?:guests?|visitors?|clients?)|"
     r"(?:centre|center)piece",
     lambda s: (
         f"For a room meant to be looked at, the Fandelier range is the one -- "
         f"a fan and a decorative light fitting in one body, and on {s['retract']} "
         f"of them the blades fold away so it reads as a chandelier when it is "
         f"off. They run from around Rs45,000 upward, with hand-cut crystal and "
         f"metalwork at the top of the range. Tell me the room size and the "
         f"budget and I'll show you the ones that suit the ceiling you have.")),

    ("what_is_hugger",
     r"what (is|are) (a |an )?hugger|hugger fan.{0,20}(is|mean|explain)|"
     r"(what|when).{0,25}hugger.{0,25}(fan|install|use|suit|choose)|"
     r"hugger.{0,20}(vs|versus|compared).{0,20}(standard|normal|regular)",
     lambda s: (
         "A Hugger mounts flush to the ceiling with no downrod, so the blades "
         "sit roughly 8-10 inches below it instead of the usual 12-18. It is "
         "the fan for a ceiling under about 9 ft, where a standard fan on a rod "
         "would bring the blades below safe head height. The trade is airflow: "
         "with less gap above them the blades draw air less freely, so a hugger "
         "moves somewhat less than the same sweep on a rod. Above 9 ft there is "
         "no reason to choose one.")),

    ("fan_and_temperature",
     r"(does|do|can|will).{0,30}(fan|fans).{0,30}(lower|reduce|drop|cool down|"
     r"decrease|change).{0,20}(room )?(temperature|temp|heat)|"
     r"(fan|fans).{0,20}(actually|really).{0,20}(cool|lower|reduce)|"
     r"(lower|reduce).{0,20}room temperature",
     lambda s: (
         "No -- a fan does not lower the air temperature at all. It cools the "
         "people in the room, not the room. Moving air lifts the layer of warm, "
         "humid air sitting against your skin and speeds evaporation, which "
         "feels like a drop of 2-4 degrees C while you are in the draught. The "
         "thermometer on the wall does not move; the motor even adds a few "
         "watts of heat. That is why a fan in an empty room is wasted, and why "
         "running one alongside an air conditioner lets you set the AC several "
         "degrees higher for the same comfort.")),

    ("blade_material_noise",
     r"(why|do|does|are).{0,30}(wood\w*|timber|ply\w*).{0,25}blades?"
     r".{0,30}(quiet\w*|silent|nois\w*|sound)|"
     r"(wood\w*|timber).{0,20}(vs|versus|than|compared).{0,20}"
     r"(metal|aluminium|aluminum|steel).{0,25}(blades?|nois\w*|quiet)|"
     r"(metal|aluminium|aluminum).{0,20}blades?.{0,25}(nois\w*|loud|quiet)",
     lambda s: (
         "Density and damping. Wood and plywood are internally damping -- they "
         "absorb vibration rather than ringing with it -- so the small "
         "flutters that every blade makes die away inside the material. "
         "Aluminium and steel are stiff and elastic, so the same flutter rings "
         "on as a faint tone, and a thin metal blade can drum at certain "
         "speeds. Wood is also heavier, which steadies the rotating mass and "
         "reduces wobble. The difference is real but small: blade pitch, "
         "balance and the motor matter more than the material.")),

    ("wobble",
     r"(why|what causes?|what makes?|reason).{0,35}(fan|it|blades?)"
     r".{0,25}(wobbl\w*|shak\w*|vibrat\w*|swing\w*|unsteady)|"
     r"(wobbl\w*|shaking|vibrating).{0,25}(at|on) (high|full|top) speed|"
     r"\btick[- ]?tick\w*|\bticking\b|\bclicking\b|\brattl\w*|\bknock\w*|"
     r"(?:makes?|making).{0,25}(?:tick|click|rattl|knock|grind|groan|moan)|"
     r"(?:sound|noise) like a (?:ghost|groan|moan)|"
     r"(fan|blades?).{0,20}(wobbl\w*|shak\w*|vibrat\w*)",
     lambda s: (
         "Wobble is almost never the motor. In order of likelihood: the "
         "mounting bracket or canopy screws have worked loose; the blades are "
         "not all at the same pitch, so one bites more air than the others; "
         "one blade is heavier, usually from uneven dust; or the downrod is "
         "not seated square in the bracket. Check the bracket screws first, "
         "then wipe every blade, then measure each blade tip to the ceiling -- "
         "they should be within about 3 mm of each other. A balancing kit "
         "fixes the rest. Wobble does not mean the fan is about to fall, but "
         "it does loosen fixings over time, so it is worth correcting.")),

    ("sloped_ceiling",
     r"(slant\w*|slop\w*|angl\w*|vault\w*|pitch\w*|cathedral)"
     r".{0,20}(ceiling|roof)|"
     r"(ceiling|roof).{0,15}(slant\w*|slop\w*|angl\w*|vault\w*)|"
     r"(install|fit|mount).{0,30}(slant|slope|vault|angle)|"
     # Mid-conversation people give just the number: "the angle is 20
     # degrees". Guarded on the word angle or pitch so it is not a
     # temperature.
     r"(?:angle|pitch|slope)\s+(?:is|of|at)?\s*\d{1,2}\s*(?:degree|deg\b|°)|"
     r"\b\d{1,2}\s*(?:degree|deg\b|°)\w*\s*(?:angle|pitch|slope|roof|ceiling)",
     lambda s: (
         "Yes, on a slope, with the right hardware. A ceiling fan hangs from a "
         "ball-and-socket joint at the top of the downrod, and a standard "
         "canopy accommodates a slope of roughly 15-20 degrees on its own. "
         "Steeper than that needs a sloped-ceiling adapter, and a longer "
         "downrod so the blades clear the high side of the ceiling as they "
         "turn. A flush-mount hugger cannot be used on a slope at all -- it "
         "has no joint to pivot on. Our team can size the rod and adapter for "
         "your ceiling angle.")),

    ("ip_rating",
     r"\bip\s?\d{2}\b|\bip rating\b|ingress protection|"
     r"(weather|water|rain|moisture|damp)[- ]?(proof|rated|resistan\w*)"
     r".{0,25}(fan|outdoor|patio|balcony)|"
     r"(outdoor|patio|balcony).{0,25}(rating|rated|weather|water|damp)",
     lambda s: (
         "For a covered patio or balcony -- roofed, but open to moving air and "
         "blown rain -- look for a damp-rated fan, typically IP44: protected "
         "against splashing water from any direction. Fully exposed to rain "
         "means a wet-rated fan at IP55 or better, with sealed bearings and a "
         "stainless or powder-coated housing. An indoor fan outdoors fails at "
         "the bearings and the winding varnish long before the finish goes. "
         "The practical rule near the coast is to treat even a covered "
         "verandah as wet-rated, because salt carries further than rain.")),

    ("abs_durability",
     r"(are|is|how).{0,25}(abs|plastic|acrylic).{0,20}blades?.{0,30}"
     r"(durab\w*|last|strong|good|hold up|reliab\w*|warp)|"
     r"(abs|plastic).{0,20}blades?.{0,25}(humid|moist|damp|monsoon|coastal|"
     r"bathroom|kitchen)|"
     r"(humid|moist|damp|monsoon|coastal).{0,30}(abs|plastic|blades?)|"
     r"(?:sea|salt|coastal|seaside|beach)\s*(?:air|breeze|spray)?"
     r".{0,40}(?:rust\w*|corro\w*|eats?|destroys?|ruins?)|"
     r"rust\w*.{0,30}(?:everything|six months|a year|quickly)",
     lambda s: (
         "ABS is the right choice in humidity. It does not absorb water, so it "
         "cannot swell, warp or delaminate the way plywood can in a coastal or "
         "monsoon climate, and it does not corrode like a metal blade. It is "
         "also light, which is easy on the bearings. The real enemy of ABS is "
         "ultraviolet, not water -- in years of direct sun it can chalk or "
         "grow brittle -- so it is ideal for a bathroom, kitchen or covered "
         "balcony, and less so fully exposed to the sun. For a humid indoor "
         "room it will outlast a wooden blade.")),

    ("dimmer_on_ac",
     r"(dimmer|dimming).{0,40}(switch|wall|regulator)|"
     r"(ac motor|fan).{0,30}dimmer|dimmer.{0,30}(ac motor|fan motor)",
     lambda s: (
         "Don't. A light dimmer chops the mains waveform, and an AC induction "
         "motor fed that way hums, runs hot and can fail early -- dimmers are "
         "rated for lighting loads, not motors. Use the fan's own remote, or a "
         "fan-rated capacitor or electronic regulator; BLDC fans must always be "
         "run from their supplied controller, never from a wall dimmer.")),

    ("blade_pitch",
     r"blade pitch|pitch.{0,24}(angle|blade|air)|angle of (the )?blades?",
     lambda s: (
         "Pitch is the angle of the blade to the horizontal, and it is what "
         "actually pushes air down. Steeper pitch moves more air per turn but "
         "loads the motor harder, so it needs more torque and draws more power "
         "to hold the same speed. That is the trade-off behind sweep and CFM: "
         "our range averages "
         f"{s['std_cfm']:,.0f} CFM, and a well-pitched fan reaches that at lower "
         "RPM and lower noise than a flat-bladed one spinning faster.")),

    ("downrod_length",
     r"(maximum|max|longest|how long).{0,30}down ?rod|"
     r"down ?rod.{0,24}(length|extension|high ceiling)",
     lambda s: (
         "Size the downrod so the blades finish about 8-9 ft above the floor -- "
         "that is where airflow reaches you. The usual rule is to add roughly a "
         "foot of rod for every foot of ceiling above 8 ft, so a 12 ft ceiling "
         "takes about 3-4 ft of rod. Beyond about 6 ft the rod needs a heavier "
         "gauge and a properly braced mounting point; our own fans drop between "
         f"{s['drop_lo']} mm and {s['drop_hi']} mm as supplied.")),

    ("clearance",
     r"(floor|ground).{0,16}(to|-).{0,16}blade|blade.{0,16}clearance|"
     r"clearance height|how high.{0,24}(mount|hang|install)|"
     r"minimum height.{0,20}(fan|blade)|"
     # "what ceiling height do I need" is the same question asked from the
     # other end, and was falling through to the generic prompt.
     r"(what|which|how much).{0,20}ceiling height.{0,20}(do|does|is|need|"
     r"required|should)|ceiling height.{0,15}(needed|required|for a fan)",
     lambda s: (
         "Keep the blades at least 7 ft (2.1 m) above the floor -- that is the "
         "standard safety minimum and what the National Electrical Code and "
         "most local codes require. 8-9 ft is the comfortable working height, "
         "and you want 18 inches or more between the blade tips and the nearest "
         "wall. On an 8 ft ceiling a flush-mount (hugger) fan is the only way to "
         "hold that clearance.")),

    ("flush_mount_airflow",
     r"(flush ?mount|hugger|low ?profile).{0,40}(reduce|less air|coverage|"
     r"airflow|air distribution)|"
     r"(reduce|less).{0,24}(air|coverage).{0,24}(flush ?mount|hugger)",
     lambda s: (
         "Yes, a little. A flush-mount sits close to the ceiling, so the blades "
         "have less room to draw air from above and some of the flow spills "
         "sideways along the ceiling instead of coming straight down. Across our "
         f"range low-ceiling fans average {s['hug_cfm']:,.0f} CFM against "
         f"{s['std_cfm']:,.0f} CFM for downrod-mounted fans. On an 8 ft ceiling "
         "it is still the right choice -- the clearance matters more than the "
         "few percent of airflow.")),

    ("false_ceiling",
     r"(plasterboard|false ceiling|gypsum|pop ceiling|drywall|suspended ceiling)"
     # "Will it fall down?" and "can it take the weight?" are the same
     # question as "how do I mount it", asked by someone who is worried.
     r".{0,60}(install|support|mount|fix|hang|fall|hold|take the weight|"
     r"safe|heavy|weight|come down|collapse)|"
     r"(install|mount|hang|fix|support|fall|collapse)"
     r".{0,40}(plasterboard|false ceiling|gypsum|drywall)",
     lambda s: (
         "No -- never hang a fan from the board itself. Plasterboard and gypsum "
         "false ceilings carry their own weight only; a running fan adds live "
         "load and vibration that will pull a fixing straight through. The fan "
         "must bolt to the structural slab or to a steel channel spanning the "
         "joists above, with the rod passing through a clearance hole in the "
         "false ceiling so the board carries nothing.")),

    ("inverter_ups",
     r"\b(ups|inverter|generator)\b|power (cut|outage|backup)|battery backup",
     lambda s: (
         f"Generally yes. Our BLDC fans draw about {s['bldc_w']:.0f}W on average "
         f"against {s['ac_w']:.0f}W for AC models, so a fan is a small load on a "
         "home inverter. The caveat is waveform: a BLDC controller and an "
         "electronic regulator both prefer a pure sine wave, and a cheap "
         "square-wave inverter can make an AC fan hum or a controller run warm. "
         "Sine-wave inverters run either type without trouble.")),

    ("surge",
     r"(surge|spike|fluctuat|stabili[sz]er).{0,30}(bldc|controller|electronics)|"
     r"(bldc|controller).{0,30}(surge|spike|fluctuat)",
     lambda s: (
         "A BLDC fan has a controller board, and electronics dislike repeated "
         "surges more than a plain induction motor does. The motor itself is "
         "fine; it is the driver that fails. On a supply that spikes or swings "
         "often, put the fan behind a voltage stabiliser or a surge-protected "
         "circuit -- the same protection you would give a television.")),

    ("blade_count_speed",
     r"(why|reason).{0,40}(\d).{0,10}blades?.{0,30}(faster|quicker|more air|"
     r"better)|(\d)[- ]blades?.{0,24}(faster|quicker) than",
     lambda s: (
         "Fewer blades mean less drag, so the same motor spins them faster and "
         "they feel breezier. More blades move air more evenly and quietly at a "
         "lower speed, which is why 5-blade fans read as calmer. Neither wins "
         "outright -- total airflow comes from sweep, pitch and motor torque "
         "together, and in our own range 3-blade and 5-blade fans average within "
         "a few percent of each other.")),

    # "will a 44-inch fan do for a 12x12 room" -- a real sizing question, and
    # arithmetic we can do rather than a spec to look up.
    ("sweep_for_room",
     r"(?:will|is|does|would)\b.{0,40}?(\d{2,3})\s*[- ]?inch.{0,50}?"
     r"(?:for|in)\b.{0,30}?(\d{1,3})\s*(?:x|by|\*)\s*(\d{1,3})|"
     r"(\d{1,3})\s*(?:x|by)\s*(\d{1,3}).{0,40}(\d{2,3})\s*[- ]?inch",
     None),

    ("coverage_of_sweep",
     r"(?:how much|what)\s+(?:area|space|coverage|room)\b.{0,40}\d{2,3}\s*[- ]?inch|"
     r"\d{2,3}\s*[- ]?inch.{0,40}(?:cover|coverage|reach|area it covers)|"
     r"(?:cover|coverage|reach)\b.{0,30}\d{2,3}\s*[- ]?inch|"
     r"coverage (?:area|of) .{0,20}\d{2,3}",
     None),

    ("multi_head",
     r"(head|heads).{0,30}(adjust|angle|direction|aim|tilt|swivel|independent"
     r"|individual)|(adjust|angle|direct|aim|tilt).{0,24}(head|heads)",
     lambda s: (
         "On a multi-head fan each head has its own motor, so the heads run "
         "together off one control rather than being aimed one at a time. Our "
         "spec sheets record the motor count and wattage per head but not an "
         "articulation range, so I can't promise a given model tilts -- the "
         "product page photographs show the fixed geometry.")),

    ("retract_mechanism",
     r"(how|do|does|when|why).{0,30}retractab\w*\s+blades?|"
     r"retractab\w*\s+blades?.{0,30}(open|close|extend|fold|work|automatic)|"
     r"blades?\s+(?:automatically\s+)?(extend|fold|retract)",
     lambda s: (
         "Yes, automatically. The blades sit folded inside the body while the "
         "fan is off, so it reads as a light fitting; when the motor spins up "
         "they swing out under centrifugal force, and they fold back in as it "
         "slows to a stop. There is no separate motor for the blades and "
         f"nothing to operate by hand. {s['retract']} of our fans work this way.")),

    ("placement",
     r"\bwhere\b.{0,30}(place|position|put|install|mount|hang|fit)\b|"
     r"(place|position|mount|hang)\b.{0,24}(where|in the room|in my room)|"
     r"\b(centre|center|centre of|middle of)\b.{0,20}(room|ceiling)|"
     r"best (place|position|spot|location).{0,20}(for|to).{0,16}fan|"
     r"should (the )?fan be (in the )?(centre|center|middle)",
     lambda s: (
         # Acme's approved wording. Kept verbatim so the bot, the size
         # guide PDF and the website all say the same thing.
         "For optimal comfort, position the fan directly over key activity "
         "zones\u2014like your bed, dining table, or sofa\u2014rather than "
         "strictly centering it in the room, as central mounting concentrates "
         "airflow in the middle.")),

    ("blade_care",
     r"(maintenance|clean|care|dust).{0,40}(wood|abs|acrylic|blades?)|"
     r"(wood|abs|acrylic).{0,30}(blades?).{0,30}(maintenance|clean|care)",
     lambda s: (
         "ABS and acrylic blades want a dry or barely damp microfibre wipe; they "
         "are stable in humidity and need nothing else. Solid and veneered wood "
         "blades should never be cleaned wet -- water raises the grain and can "
         "warp or delaminate them, so dust them dry and use a barely-damp cloth "
         "only on marks. Keep either type balanced by cleaning all blades "
         "equally; uneven dust is the usual cause of a wobble.")),

    ("colour_temperature",
     r"(colour|color) temperature|warm white|cool white|change.{0,24}light "
     r"(colour|color)|(3000k|4000k|6500k)|"
     # How customers actually say it: "bright white for reading, warm yellow
     # at night". No one says "colour temperature".
     r"(?:bright|cool|day)\w*\s+white.{0,40}(?:warm|yellow|soft|night)|"
     r"(?:warm|yellow|soft)\s+(?:white|yellow|light).{0,40}(?:bright|cool|white|read)|"
     r"tri[- ]?colou?r|\bcct\b|three colou?r",
     lambda s: (
         f"On our multicolour LED models -- {s['multi']} of them -- the light "
         "cycles between warm, neutral and cool white from the fan's own remote, "
         "usually by pressing the light button repeatedly. There is no wall "
         "setting and no app for it. Fans with a single-temperature LED are "
         "fixed and cannot be changed.")),
]


def _technical_answer(bot, question: str) -> str | None:
    """Standard engineering guidance, for questions the catalogue cannot answer."""
    q = _fix_typos(question.lower())
    stats = None
    for name, pat, build in TECH_RULES:
        m = re.search(pat, q)
        if not m:
            continue
        if stats is None:
            stats = _tech_stats(bot)
        # These three answer the general case. Where a more specific rule
        # exists -- the decibel figures we do not record, the Fandelier's own
        # drop, the measured CFM across blade counts -- it must win.
        if name == "does_it_hum" and re.search(r"\bdecibel\w*|\bdb\b", q):
            continue
        if name == "clearance" and "fandelier" in q:
            continue
        if name == "blade_count_physics" and re.search(
                r"\bcfm\b|\bairflow\b|\bair ?flow\b|air delivery", q):
            continue
        if name == "sizing_principle" and re.search(
                r"(?<![\d,.])\d{2,4}\s*(?:sq|square)|"
                r"(?<![\d,.])\d{1,3}\s*(?:x|by)\s*\d{1,3}", q):
            # They gave an actual area. That gets the specific band and the
            # matching fans, not the general principle.
            continue
        if name == "coverage_of_sweep":
            m_in = re.search(r"(?<![\d,.])(\d{2,3})\s*[- ]?inch", q)
            if not m_in:
                continue
            sweep = int(m_in.group(1))
            cov = coverage_for_sweep(sweep)
            if not cov:
                continue
            room = ("280 sq ft and above" if cov["room_max"] > 10**6
                    else f"up to {cov['room_max']} sq ft")
            return (f"A {sweep} inch fan covers {cov['coverage']} directly -- "
                    f"that is the area the airflow actually reaches. It suits a "
                    f"room of {room}, because a room is larger than the patch a "
                    f"fan cools hardest. Acme group {cov['min_in']}-"
                    f"{cov['max_in']} inch fans together for {cov['label']}.")

        if name == "sweep_for_room":
            nums = [int(g) for g in m.groups() if g]
            if len(nums) < 3:
                continue
            # whichever number is a plausible sweep is the fan; the other two
            # are the room
            sweep = next((n for n in nums if 20 <= n <= 100), None)
            dims = [n for n in nums if n is not sweep]
            if sweep is None or len(dims) < 2:
                continue
            area = dims[0] * dims[1]
            band = recommended_sweep(area)
            lo, hi = band["min_in"], band["max_in"]
            if sweep >= lo:
                return (f"Yes. At {dims[0]}x{dims[1]} ft that room is about "
                        f"{area} sq ft, and Acme's size guide puts it in the "
                        f"{lo}-{hi} inch band -- a {sweep} inch fan covers it.")
            return (f"It will run, but it is undersized. {dims[0]}x{dims[1]} ft "
                    f"is about {area} sq ft, and the size guide calls for "
                    f"{lo}-{hi} inches; at {sweep} inches you will feel the air "
                    f"under the fan but not out at the walls.")
        return build(stats)
    return None


def _recommendation(bot, q: "FanQuery", rows: list[dict], total: int,
                    sizing: str = "") -> str:
    """Lead with why, then name a shortlist -- never a bare count and one card."""
    where = ROOM_LABELS.get(q.room, q.room) if q.room else None
    # Three different fans. Atom comes as a ceiling and a wall mount, and in
    # A-Z order both landed in the shortlist: "Astra, Atom or Atom".
    picks, seen = [], set()
    for r in rows:
        n = short_name(r["title"])
        if n not in seen:
            seen.add(n)
            picks.append(r)
        if len(picks) == 3:
            break
    names = [short_name(r["title"]) for r in picks]

    if where:
        head = f"For {where} I'd start with " + _join(names) + "."
    else:
        head = "I'd start with " + _join(names) + "."

    why = []
    for r in picks:
        bits = []
        feats = [f.strip() for f in (r.get("features") or "").split(";") if f.strip()]
        if feats:
            bits.append(feats[0][0].lower() + feats[0][1:]
                        if not re.search(r"[A-Z]{2,}|[a-z]-[A-Z]", feats[0]) else feats[0])
        # Quote the size that fits what they asked for. Astra comes in 42"
        # and 52", and a "32-42 inch" recommendation quoted the 52".
        sizes = r.get("sweep_mm") or [0]
        lo, hi = q.sweep_min_mm or 0, q.sweep_max_mm or 10**6
        sweep = max([x for x in sizes if lo <= x <= hi] or sizes)
        if sweep:
            bits.append(f"{round(sweep / 25.4)} inch sweep")
        bits.append(f"Rs{int(r['price_min']):,}")
        why.append(f"- {short_name(r['title'])} — " + ", ".join(bits))

    tail = ""
    if total > len(picks):
        tail = f"\n\nThere are {total} in all — say the word and I'll show the rest."
    return ((sizing + "\n\n") if sizing else "") + head + "\n\n" + "\n".join(why) + tail


def _join(items: list[str]) -> str:
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " or " + items[-1]


# Words that follow a model name when someone names one: "the Venice model",
# "the Angel Fandelier". They are how we tell a model name the customer made
# up from an ordinary noun in the sentence.
_MODEL_TAIL = re.compile(
    r"\b((?:[A-Z][a-z0-9'-]+\s+){1,2})(?:[Mm]odels?|[Ff]ans?|[Ff]andeliers?)\b")


def _join_names(names: list[str]) -> str:
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + " and " + names[-1]


def _unstocked_models(bot, question: str, seen: set) -> list[str]:
    """Model names the customer used that we do not sell."""
    out = []
    for m in _MODEL_TAIL.finditer(question):
        name = m.group(1).strip()
        # "Compare the Venice model" -- drop the article the regex swept up.
        name = re.sub(r"^(?:The|A|An)\s+", "", name).strip()
        if not name or name.lower() in NAME_STOPWORDS:
            continue
        hits = find_by_name(bot.catalog.rows, name, min_score=70)
        if len(hits) == 1 and hits[0]["handle"] in seen:
            continue        # this one we DID place
        if hits:
            continue        # ambiguous or matched -- not ours to call missing
        if name not in out:
            out.append(name)
    return out


def _model_comparison(bot, question: str) -> str | None:
    """Compare two named fans side by side, on the axis they asked about."""
    ql = _fix_typos(question.lower())
    if not COMPARE_CUE.search(ql):
        return None

    # Find every distinct fan named in the question.
    words = [w for w in re.findall(r"[a-z0-9']{3,}", ql) if w not in NAME_STOPWORDS]
    found, seen, n = [], set(), 0
    while n < len(words):
        step = 1
        for size in (2, 1):
            if n + size > len(words):
                continue
            phrase = " ".join(words[n:n + size])
            hits = find_by_name(bot.catalog.rows, phrase, min_score=70)
            if len(hits) == 1 and hits[0]["handle"] not in seen:
                seen.add(hits[0]["handle"])
                found.append(hits[0])
                step = size      # skip the words this name used up
                break
        n += step
    if len(found) < 2:
        # They named models by name and we could not place them. Saying "I
        # don't have information on <the whole question>" reads as though the
        # subject were off-topic; it is not, we simply do not sell those fans.
        # Naming them back is the only honest answer -- and inventing specs
        # for a fan we do not stock would be far worse.
        unknown = _unstocked_models(bot, question, seen)
        if unknown:
            miss = _join_names(unknown)
            if found:
                have = short_name(found[0]["title"])
                return (f"{miss} {'is' if len(unknown) == 1 else 'are'} not in the "
                        f"Acme range, so there is nothing to compare against. "
                        f"Of the models you named I only carry {have} -- ask me "
                        f"about it on its own and I'll give you the full spec.")
            return (f"{miss} {'is' if len(unknown) == 1 else 'are'} not in the "
                    "Acme range, so I can't compare them. Tell me the room or "
                    "the size you have in mind and I'll show you what we do make.")
        return None
    found = found[:3]

    # Which axis did they ask about? Default to the useful summary.
    asked = None
    for axis, cue in (("price", r"price|cost|cheap|expensive|pricier|afford"),
                      ("sweep", r"size|sweep|small|large|big|inch|span"),
                      ("power", r"power|watt|energy|efficien|consum"),
                      ("airflow", r"airflow|cfm|air|breeze|strong"),
                      ("blades", r"blade")):
        if re.search(cue, ql):
            asked = axis
            break

    axes = [a for a in _COMPARE_AXES if a[0] == asked] if asked else _COMPARE_AXES
    names = [short_name(r["title"]) for r in found]

    lines = []
    for axis, label, get, lower_better in axes:
        vals = [get(r) for r in found]
        row = "  ".join(f"{n}: {_fmt_axis(axis, v)}" for n, v in zip(names, vals))
        lines.append(f"- {label} -- {row}")

    verdict = ""
    if asked:
        axis, label, get, lower_better = axes[0]
        pairs = [(n, get(r)) for n, r in zip(names, found) if get(r) is not None]
        if len(pairs) >= 2:
            # Honour the direction they asked in. "which uses LESS power" and
            # "which is SMALLER" must name the low one; a default only applies
            # when the question states no direction at all.
            wants_low = re.search(r"\bsmaller\b|\bsmallest\b|\bcompact\b|\bfewer\b|"
                                  r"\bless\b|\blower\b|\bquieter\b|\bcheaper\b|"
                                  r"\bcheapest\b|\bleast\b", ql)
            wants_high = re.search(r"\bbigger\b|\blarger\b|\blargest\b|\bmore\b|"
                                   r"\bhigher\b|\bstronger\b|\bbetter\b|"
                                   r"\bexpensive\b|\bpricier\b|\bmost\b", ql)
            want_low = (True if wants_low else False if wants_high else lower_better)
            win = (min if want_low else max)(pairs, key=lambda p: p[1])
            # Each phrasing is a full sentence, so no clause gets glued into
            # "Saturn is the draws more power of the two".
            said = {
                ("price", True):    f"{win[0]} is the cheaper of the two.",
                ("price", False):   f"{win[0]} is the more expensive of the two.",
                ("sweep", True):    f"{win[0]} is the smaller of the two.",
                ("sweep", False):   f"{win[0]} is the larger of the two.",
                ("power", True):    f"{win[0]} uses less power.",
                ("power", False):   f"{win[0]} draws more power.",
                ("airflow", True):  f"{win[0]} moves less air.",
                ("airflow", False): f"{win[0]} moves more air.",
                ("blades", True):   f"{win[0]} has fewer blades.",
                ("blades", False):  f"{win[0]} has more blades.",
            }[(axis, want_low)]
            verdict = ("\n\nThey are the same on " + label.lower() + "."
                       if len({v for _, v in pairs}) == 1 else "\n\n" + said)
    return " vs ".join(names) + ":\n\n" + "\n".join(lines) + verdict


def _blade_comparison(bot, question: str) -> str | None:
    """"3 blade vs 5 blade -- which moves more air?" answered from the catalogue."""
    q = question.lower()
    if not re.search(r"compare|versus|\bvs\b|which .*(more|better|gives)|"
                     r"difference|differ|\bbetween\b", q):
        return None
    counts = sorted({int(n) for n in re.findall(r"(\d)\s*[- ]?blade", q)})
    if len(counts) < 2:
        return None
    parts, data = [], {}
    for n in counts:
        rows = [r for r in bot.catalog.rows if r.get("blades_n") == n]
        vals = [v for v in (_cfm(r.get("airflow")) for r in rows) if v]
        if vals:
            data[n] = sum(vals) / len(vals)
            parts.append(f"{n}-blade fans in our range average "
                         f"{data[n]:,.0f} CFM across {len(vals)} models")
    if len(data) < 2:
        return None
    best = max(data, key=data.get)
    return (" and ".join(parts).capitalize() + ". So in our catalogue the "
            f"{best}-blade fans move more air on average. Blade count alone does not "
            "decide airflow though -- motor, pitch and sweep matter more, which is why "
            "some of our 3-blade fans out-perform larger 5-blade ones.")


# Only these ask for the whole spec sheet. Everything else gets one sentence.
WANTS_FULL = re.compile(
    # "spec" only asks for the sheet on its own -- "what motor spec does Drift
    # use" is a motor question, and answering it AND pasting the sheet under it
    # buries the answer.
    r"\bdetails?\b|(?<!motor )(?<!light )(?<!blade )\bspecs?\b|"
    r"\bspecification|tell me (all )?about|show me\b|"
    r"\bfull\b|everything about|more about|\boverview\b")


def _size_label(s: str) -> str:
    """'1067 mm - (48\")' -> '48 inches (1067 mm)'"""
    mm = re.search(r"(\d{3,4})\s*mm", s)
    inch = re.search(r"\((\d{2,3})", s)
    if mm and inch:
        return f"{inch.group(1)} inches ({mm.group(1)} mm)"
    return s.strip()


def _variant_breakdown(r: dict) -> str | None:
    """Size by size, with the colours each size actually comes in."""
    table = variant_table(r)
    if not table:
        return None
    name = short_name(r["title"])
    all_cols = {c for row in table for c in row["colours"]}
    same = all(set(row["colours"]) == all_cols for row in table)

    if len(table) == 1:
        row = table[0]
        cols = ", ".join(row["colours"]) or "one finish"
        return (f"{name} comes in one size, {_size_label(row['sweep'])}, "
                f"in {cols} -- Rs{int(row['price_min']):,}.")

    if same:
        sizes = " and ".join([", ".join(_size_label(x["sweep"]) for x in table[:-1]),
                              _size_label(table[-1]["sweep"])]) if len(table) > 2 else \
                " and ".join(_size_label(x["sweep"]) for x in table)
        return (f"{name} comes in {len(table)} sizes -- {sizes} -- and every size is "
                f"available in {', '.join(sorted(all_cols))}.")

    # sizes differ in what they offer, so spell each one out
    lines = [f"{name} comes in {len(table)} sizes, and the finishes differ by size:"]
    for row in table:
        price = (f"Rs{int(row['price_min']):,}" if row["price_min"] == row["price_max"]
                 else f"Rs{int(row['price_min']):,}-Rs{int(row['price_max']):,}")
        lines.append(f"- {_size_label(row['sweep'])}: "
                     f"{', '.join(row['colours']) or 'one finish'} ({price})")
    return "\n".join(lines)


def _motor_comparison(bot, question: str) -> str | None:
    """AC vs BLDC power draw, averaged over what we actually stock."""
    q = question.lower()
    if not re.search(r"difference|compare|versus|\bvs\b|\bbetween\b", q):
        return None
    if not (re.search(r"\bbldc\b", q) and re.search(r"\bac\b|induction", q)):
        return None
    groups = {}
    for kind, rows in (("BLDC", [r for r in bot.catalog.rows if r.get("is_bldc")]),
                       ("AC", [r for r in bot.catalog.rows if not r.get("is_bldc")])):
        vals = [w for r in rows for w in r.get("watt_values", [])]
        if vals:
            groups[kind] = sum(vals) / len(vals)
    if len(groups) < 2:
        return None
    return (f"Across our range, BLDC fans average {groups['BLDC']:.0f}W and AC fans "
            f"average {groups['AC']:.0f}W -- so a BLDC motor typically draws "
            f"{max(0, groups['AC'] - groups['BLDC']):.0f}W less for comparable airflow. "
            "BLDC also runs quieter and gives finer speed control; AC motors cost less "
            "up front.")


def _asked_attribute(question: str, known_colours: set[str] | None = None,
                     model_words: set[str] | None = None) -> str | None:
    q = _fix_typos(question.lower())
    for name, pat in ATTR_QUESTIONS:
        if re.search(pat, q):
            return name
    # "does vienna have brown?" never says "colour" -- the colour name is the cue.
    if known_colours:
        skip = {"blade", "blades", "colour", "colours", "matte", "finish", "light",
                "dark", "medium", "bright", "hand", "metal", "modern", "natural"}
        # "multi head fan" describes the layout; answering with the finish
        # ("Trinity doesn't come in multi") answers a different question.
        if re.search(r"multi[\s-]?heads?|\bheads?\b|twin motor|dual motor", q):
            skip |= {"multi", "head", "heads", "twin", "dual"}
        # A word that is ALSO a model name is not a colour cue: "maple" is a
        # fan we sell, and a finish, and the fan has to win or the customer
        # gets "Maple comes in Maple" instead of the product.
        if any(w in known_colours and w not in skip
               and not (model_words and w in model_words)
               for w in re.findall(r"[a-z]{3,}", q)):
            return "colour"
    return None


# Typical areas, so "a nursery versus a study" can be answered rather than
# quietly resolved to whichever room the parser saw first. These are the
# planning figures the size guide assumes, not measurements of any one home.
ROOM_TYPICAL_SQFT = {
    "compact": 70, "bathroom": 60, "utility": 60, "dressing": 80,
    "kids": 120, "study": 120, "foyer": 120, "studio": 140,
    "bedroom": 150, "dining": 180, "living": 240, "theatre": 240,
    "commercial": 320, "villa": 320, "suite": 260, "kitchen": 100,
    "outdoor": 200, "large": 320,
}

# Rooms whose answer is decided by weather rather than by size.
EXPOSED_ROOMS = {"outdoor", "bathroom", "utility"}

# "Which is better for a nursery versus a study" compares two ROOMS. It was
# being read as an out-of-scope comparison, or silently collapsed to one of
# the two -- both of which answer a question nobody asked.
ROOM_COMPARISON = re.compile(
    r"\b([a-z]{3,}(?:\s+room)?)\s*(?:,\s*)?(?:vs\.?|versus|or|compared (?:to|with)|"
    r"against)\s+(?:a\s+|an\s+|the\s+|my\s+)?([a-z]{3,}(?:\s+room)?)\b")


def _room_of(phrase: str) -> str | None:
    """The catalogue room a word names, or None if it names no room."""
    for name, pat in ROOM_RULES:
        if re.search(pat, phrase):
            return name
    return None


def _asked_attributes(question: str, known_colours: set[str] | None = None,
                      model_words: set[str] | None = None) -> list[str]:
    """Every field a conjoined question asks about, in the order it asks.

    "Sweep size AND blade material of the Phoenix" is two questions in one
    sentence. `_asked_attribute` returns whichever rule is listed first, so the
    other half was silently dropped. Only conjoined questions get here -- a
    plain one keeps its single, pointed answer.
    """
    q = _fix_typos(question.lower())
    if not re.search(r"\band\b|,|&|\bplus\b|\balso\b", q):
        return []
    hits = []
    for name, pat in ATTR_QUESTIONS:
        m = re.search(pat, q)
        if m:
            hits.append((m.start(), name))
    hits.sort()
    names = list(dict.fromkeys(n for _, n in hits))
    # "blade material" and "blade finish" both contain "blades", which is the
    # rule for how MANY blades. Answering that too volunteers a fact nobody
    # asked for.
    if names.count("blades") and ({"blade_material", "blade_finish"} & set(names)):
        names.remove("blades")
    return names[:3] if len(names) > 1 else []


def _sizes_of(r: dict) -> list[str]:
    return [s.strip() for s in (r.get("sweeps") or "").split(";") if s.strip()]


def _attribute_reply(r: dict, attr: str, question: str = "",
                     known_colours: set[str] | None = None,
                     full_name: bool = False) -> str | None:
    """One sentence answering exactly what was asked, from catalogue values."""
    name = r["title"] if full_name else short_name(r["title"])
    if attr == "sizes":
        breakdown = _variant_breakdown(r)
        if breakdown:
            return breakdown
        sizes = _sizes_of(r)
        if not sizes:
            return None

        def say(s: str) -> str:
            mm = re.search(r"(\d{3,4})\s*mm", s)
            inch = re.search(r"\((\d{2,3})", s)
            if mm and inch:
                return f"{inch.group(1)} inches ({mm.group(1)} mm)"
            return s.strip()

        nice = [say(s) for s in sizes]
        if len(nice) == 1:
            return f"The {name} fan has a sweep of {nice[0]}."
        return (f"{name} comes in {len(nice)} sweeps: "
                + ", ".join(nice[:-1]) + f" and {nice[-1]}.")
    if attr == "blades" and r.get("blades_n"):
        return f"{name} has {r['blades_n']} blades."
    if attr == "price":
        return (f"{name} is Rs{int(r['price_min']):,}." if r["price_min"] == r["price_max"]
                else f"{name} runs Rs{int(r['price_min']):,} to Rs{int(r['price_max']):,}, "
                     f"depending on the size.")
    if attr == "airflow" and r.get("airflow"):
        return f"{name} delivers {r['airflow']}."
    if attr == "power" and r.get("watts"):
        w = [x.strip() for x in r["watts"].split(";") if x.strip()]
        if len(w) == 1:
            return f"{name} draws {w[0]}."
        return (f"{name} draws {', '.join(w[:-1])} or {w[-1]}, "
                f"depending on the size you pick.")
    if attr == "motor" and r.get("motor"):
        kind = "a BLDC motor" if r.get("is_bldc") else "an AC motor"
        watt = f" It draws {r['watts']}." if r.get("watts") else ""
        return f"{name} uses {kind} -- {r['motor']}.{watt}"
    if attr == "light":
        return {"included": f"Yes, {name} comes with a light kit"
                            + (f" ({r['light_kit']})." if r.get("light_kit") else "."),
                "optional": f"{name} can take an optional light kit.",
                "none":     f"No, {name} has no light."}[r["light"]]
    if attr == "remote":
        if re.search(r"pull ?chain", question.lower()):
            if r["has_pullchain"]:
                return f"Yes, {name} has a pull chain."
            ctrl = {"included": "a remote in the box",
                    "optional": "a remote that can be added",
                    "none": "no remote"}[r["remote"]]
            return f"No, {name} has no pull chain -- it comes with {ctrl}."
        parts = {"included": "a remote in the box", "optional": "a remote that can be added",
                 "none": "no remote"}[r["remote"]]
        chain = " It also has a pull chain." if r["has_pullchain"] else ""
        return f"{name} comes with {parts}.{chain}"
    if attr == "colour":
        # If they named a size, answer for that size only.
        size_hint = next((s for s in re.findall(r"\b(\d{2,3})\b", question)
                          if colours_for_size(r, s)), None)
        if size_hint:
            cols = colours_for_size(r, size_hint)
            asked_col = [w for w in re.findall(r"[a-z]{3,}", question.lower())
                         if known_colours and w in known_colours
                         and w not in ("blade","blades","colour","colours","matte","finish")
                         and w not in r["title"].lower()]
            joined = ", ".join(cols)
            if asked_col:
                want = asked_col[0]
                if any(want in c.lower() for c in cols):
                    return f"Yes -- the {size_hint}\" {name} comes in {joined}."
                return (f"No, the {size_hint}\" {name} doesn't come in {want}. "
                        f"That size comes in {joined}.")
            return f"The {size_hint}\" {name} comes in {joined}."

        breakdown = _variant_breakdown(r)
        table = variant_table(r)
        # colours differ across sizes -> the size-by-size answer is the honest one
        if table and len({tuple(x["colours"]) for x in table}) > 1 and breakdown:
            return breakdown

        table = variant_table(r)
        all_cols = [c for row in table for c in row["colours"]]
        seen, uniq = set(), []
        for col in all_cols:
            if col.lower() not in seen:
                seen.add(col.lower()); uniq.append(col)
        finish = ", ".join(uniq) if uniq else (
            r.get("blade_colour") or r.get("colors") or "").strip()
        if not finish:
            return None
        # If they named a colour, answer whether it exists rather than listing.
        asked = [w for w in re.findall(r"[a-z]{3,}", question.lower())
                 if known_colours and w in known_colours and w not in
                 ("blade", "blades", "colour", "colours", "matte", "finish")
                 # "Wave Brown" is the model's name, not a colour request --
                 # otherwise we tell them a fan called Brown has no brown.
                 and w not in r["title"].lower()]
        if asked:
            want = asked[0]
            if want in finish.lower():
                return f"Yes -- {name} comes in {finish}."
            return (f"No, {name} doesn't come in {want}. It comes in {finish}.")
        return f"{name} comes in {finish}."
    if attr == "height" and r.get("height"):
        return f"{name} drops {r['height']} from the ceiling."
    if attr == "kind":
        cats = r.get("categories") or []
        asked = re.findall(r"\b(fandelier|chandelier|hugger|ceiling|exhaust|wall|"
                           r"pedestal|recessed|smart|outdoor|tower|table)\b",
                           question.lower())
        # "Is Alaska a Fandelier?" wants yes or no, not a list of its categories.
        for a in asked:
            want = "fandelier" if a == "chandelier" else a
            if want in cats:
                return (f"Yes -- {name} is a {want} fan"
                        + (f" ({', '.join(c for c in cats if c != want)})."
                           if len(cats) > 1 else "."))
            if want in ("tower", "table"):
                return (f"{name} is a {' and '.join(cats) or 'ceiling'} fan -- "
                        f"we don't make {want} fans.")
        if asked:
            return (f"No -- {name} is a {', '.join(cats)} fan." if cats
                    else f"No -- {name} is a {r.get('type', 'ceiling fan')}.")
        return (f"{name} is a {', '.join(cats)} fan." if cats
                else f"{name} is a {r.get('type','ceiling fan')}.")
    if attr == "retract":
        has = "retractable" in (r.get("extras") or [])
        return (f"Yes, {name}'s blades retract -- they fold into the body when "
                f"it's off." if has else
                f"No, {name} doesn't have retractable blades.")

    if attr == "noise":
        if r.get("noise_level"):
            return f"{name} is rated at {r['noise_level']}."
        return (f"I don't have a decibel figure for {name}. Its features list "
                f"whisper-quiet operation, but that isn't a measured number."
                if "quiet" in (r.get("extras") or []) else
                f"I don't have a decibel figure for {name}.")

    if attr == "blade_material":
        # The spec table carries this for every fan; prefer it over the prose.
        material = (r.get("blade_material") or "").strip()
        if not material:
            feats = [f.strip() for f in (r.get("features") or "").split(";")]
            hit = next((f for f in feats
                        if re.search(r"blades?", f, re.I)
                        and re.search(r"abs|acrylic|alumini?um|wood|steel|metal|"
                                      r"plastic|glass|fibre|fiber|platane|ply",
                                      f, re.I)), None)
            if hit:
                return f"{name}: {hit}."
            return (f"I don't have the blade material listed for {name} -- its "
                    f"blades are finished in {r['blade_colour']}."
                    if r.get("blade_colour") else
                    f"I don't have the blade material listed for {name}.")

        # "Phoenix acrylic blades?" names a material. Answer THAT question:
        # confirming or correcting it beats reciting the spec back.
        asked = re.search(r"\b(abs|acrylic|alumini?um|wooden|wood|plywood|steel|"
                          r"metal|plastic|glass|fibre|fiber|mdf)\b",
                          question.lower())
        if asked:
            want = asked.group(1)
            if re.search(re.escape(want), material, re.I) or (
                    want in ("wood", "wooden")
                    and re.search(r"wood", material, re.I)):
                return f"Yes -- {name} uses {material} blades."
            return (f"No -- {name} uses {material} blades, not {want}.")
        return f"{name} has {material} blades."

    if attr == "blade_finish":
        if r.get("blade_colour"):
            return (f"{name}'s blades come in "
                    f"{r['blade_colour'].replace(' | ', ', ')}.")
        return f"I don't have a blade finish listed for {name}."

    if attr == "connectivity":
        conn = r.get("connectivity") or []
        if conn:
            label = {"smart_home": "smart-home control (Alexa / Google Home)",
                     "bluetooth": "Bluetooth", "wifi": "Wi-Fi",
                     "app": "app control"}
            return (f"Yes -- {name} supports "
                    + ", ".join(label.get(c, c) for c in conn) + ".")
        return (f"{name} has no app or smart-home control recorded"
                + (" -- it comes with a remote in the box."
                   if r.get("remote") == "included" else "."))
    if attr == "reverse":
        return (f"Yes, {name} has summer/winter reverse." if r.get("summer_winter")
                else f"No, {name} doesn't list summer/winter reverse.")
    if attr == "rooms" and r.get("rooms_raw"):
        return f"{name} is best suited for {', '.join(r['rooms_raw'])}."
    return None


def _fits_ceiling(r: dict, ft: float) -> str:
    """A direct yes/no on whether a named fan works at a given ceiling height."""
    name = short_name(r["title"])
    hugger = "hugger" in r.get("categories", [])
    if ft <= 8.5 and not hugger:
        return (f"Not really. At {ft:g} ft you want a low-ceiling (hugger) fan that mounts "
                f"flush -- {name} hangs on a downrod, which would bring the blades too low. "
                f"I can show you our hugger fans instead.")
    if ft <= 8.5 and hugger:
        return (f"Yes. {name} is a hugger (low-ceiling) fan, which is exactly right for "
                f"a {ft:g} ft ceiling.")
    if ft <= 10:
        return (f"Yes, {name} suits a {ft:g} ft ceiling on a short downrod -- blades sit "
                f"around 8-9 ft, which is where the airflow works best.")
    return (f"Yes, though at {ft:g} ft ask for a longer downrod so {name}'s blades come "
            f"down to roughly 9 ft.")


def _detail_reply(r: dict) -> str:
    """A readable summary of one fan, assembled only from catalogue values."""
    price = (f"Rs{int(r['price_min']):,}" if r["price_min"] == r["price_max"]
             else f"Rs{int(r['price_min']):,}-Rs{int(r['price_max']):,}")
    lines = [f"{r['title']} - {price}"]

    spec = []
    if r.get("blades_n"):
        spec.append(f"{r['blades_n']} blades")
    if r.get("sweeps"):
        spec.append(r["sweeps"])
    if r.get("motor"):
        spec.append(f"motor {r['motor']}")
    if r.get("airflow"):
        spec.append(f"airflow {r['airflow']}")
    if r.get("watts"):
        spec.append(f"{r['watts']}")
    if spec:
        lines.append(" | ".join(spec))

    ctrl = [
        "pull chain" if r["has_pullchain"] else None,
        {"included": "remote included", "optional": "remote can be added",
         "none": None}[r["remote"]],
        {"included": "light included", "optional": "optional light kit",
         "none": "no light"}[r["light"]],
    ]
    ctrl = [c for c in ctrl if c]
    if ctrl:
        lines.append("Controls: " + ", ".join(ctrl))

    if r.get("rooms_raw"):
        lines.append("Best suited for: " + ", ".join(r["rooms_raw"]))
    if r.get("ceiling_note"):
        lines.append("Ceiling: " + r["ceiling_note"])
    return "\n".join(lines)


def _sizing_note(q: "FanQuery") -> str:
    """Turn a ceiling height or room area into real guidance.

    Sweep-to-room and drop-to-ceiling are standard fan sizing practice, not
    anything read from the catalogue -- so it is phrased as a recommendation
    and the products shown still come from the filter.
    """
    bits = []
    if q.ceiling_ft:
        h = q.ceiling_ft
        if h <= 8.5:
            bits.append(
                f"At {h:g} ft a low-ceiling (hugger) fan is the right choice -- it mounts "
                f"flush so the blades stay a safe height above the floor.")
        elif h <= 10:
            bits.append(
                f"A {h:g} ft ceiling suits a standard fan on a short downrod; blades sit "
                f"around 8-9 ft, which is the sweet spot for airflow.")
        else:
            bits.append(
                f"At {h:g} ft you want a longer downrod to bring the blades down to "
                f"roughly 9 ft -- otherwise the air never reaches you.")
    if q.room_sqft:
        a = q.room_sqft
        band = recommended_sweep(a)
        if band["multi"]:
            # The guide's advice above 280 sq ft: one very large fan, or two
            # working together. Well beyond that a count is more use than a
            # bracket -- 10,000 sq ft is not a two-fan job.
            if a > MULTI_FAN_SQ_FT * 3:
                n = max(3, round(a / 250))
                bits.append(
                    f"At {a:g} sq ft no single fan will cover the space. The "
                    f"guide's largest bracket is a {band['min_in']}-"
                    f"{band['max_in']} inch sweep; for an area this size plan "
                    f"on roughly {n} of them spaced evenly.")
            else:
                bits.append(
                    f"At {a:g} sq ft you are into the largest bracket -- the "
                    f"guide calls for a {band['min_in']}-{band['max_in']} inch "
                    f"sweep, or two fans mounted apart for even coverage. Our "
                    f"largest single fan sweeps 100 inches.")
        elif a < 40:
            bits.append(
                f"{a:g} sq ft is below the chart, which starts at 40 sq ft. "
                f"A {FAN_SIZE_CHART[0][1]}-{FAN_SIZE_CHART[0][2]} inch fan is "
                f"the smallest we make and will more than cover it.")
        else:
            # Acme's approved sizing line. Kept verbatim.
            bits.append(
                f"For about {a:g} sq ft, {band['min_in']}\u2013{band['max_in']} "
                f"inch sweep fans are best suited ({band['label']}).")
    return " ".join(bits)


CAPABILITIES_FULL = (
    "I'm FanIQ -- I know the whole Acme range and can find fans by:\n\n"
    "- room (bedroom, living, dining, study, kitchen, outdoor...)\n"
    "- light: with a light kit, an optional one, or none\n"
    "- controls: remote included, remote optional, or a pull chain\n"
    "- connectivity: Bluetooth or smart-home\n"
    "- motor: BLDC or AC, and summer/winter reverse\n"
    "- size: sweep in inches or mm, and number of blades\n"
    "- finish and colour, price, and what's newly arrived\n"
    "- type: ceiling, hugger, fandelier, wall, pedestal, exhaust, recessed\n\n"
    "I can also pull up one fan by name (\"tell me about Chakra\"), and suggest a "
    "size if you tell me your ceiling height or room dimensions.\n\n"
    "What I can't tell you: warranty, delivery, stock, customisation or noise "
    "ratings."
)


CAPABILITIES = (
    "I can look up fans by room, light, remote, pull chain, motor type, size, "
    "finish and new arrivals."
)


def _suggestions(bot, q: "FanQuery", f: dict, total: int) -> list[str]:
    """Follow-up chips. Only ever offers refinements that really return results,
    so a suggestion can never lead to an empty screen."""
    if not total:
        return []
    out: list[str] = []

    def viable(label: str, **extra):
        if len(out) >= 4 or any(extra.get(k) is not None and f.get(k) is not None for k in extra):
            return
        _, n = bot.catalog.search(**{**f, **extra}, limit=0)
        if 0 < n < total:
            out.append(label)

    if q.light is None:
        viable("Without a light", light="none")
    if q.remote is None:
        viable("Remote included", remote="included")
    if q.room is None:
        # offer the rooms that are actually common in this result set
        rows, _ = bot.catalog.search(**f, limit=400)
        counts = collections.Counter(t for r in rows for t in r["room_tags"])
        for room, _n in counts.most_common(3):
            if room in ("compact", "large"):
                continue
            viable(f"For a {ROOM_LABELS.get(room, room)}", room=room)
            break
    if q.is_bldc is None:
        viable("BLDC motor", is_bldc=True)
    if q.has_pullchain is None:
        viable("With a pull chain", has_pullchain=True)
    if q.is_new is None:
        viable("New arrivals", is_new=True)
    # Price is offered last and only if nothing else filled the row -- we lead
    # on what the fan is, not on what it costs.
    if q.price_max is None and len(out) < 2:
        viable("Under Rs20,000", price_max=20000)
    return out[:4]


class Bot:
    def __init__(self, catalog: Catalog, client: anthropic.Anthropic | None = None):
        self.catalog = catalog
        self._client = client
        # Customers ask the same handful of things. Cache the parse, keyed by
        # the question plus any follow-up context.
        self._cache: dict[tuple[str, str], FanQuery] = {}

    @property
    def client(self) -> anthropic.Anthropic:
        if self._client is None:
            self._client = anthropic.Anthropic()
        return self._client

    # --- offline keyword parser (dev only) --------------------------------
    def _parse_stub(self, question: str, active: dict | None) -> FanQuery:
        q = _fix_typos(question.lower().strip())
        f: dict = dict(active or {})
        f.pop("intent", None)
        f.pop("unsupported_attribute", None)
        f.pop("unknown_model", None)
        # A product lookup answers one question; it is not a standing filter.
        f.pop("product_name", None)
        f.pop("want_all", None)

        if ABOUT_SELF.search(q):
            return FanQuery(intent="about_self")
        if COMPANY.search(q):
            return FanQuery(intent="company")
        # Topics we knowingly don't hold (discounts, returns, showrooms) are
        # checked BEFORE the generic redirect -- a discount question deserves
        # the discount answer, not "I only help with fans".
        HELD_BY_SOME = {"noise level": "noise_level",
                        "blade material": "blade_material"}
        if OUT_OF_SCOPE_FIRST.search(q) and not FAN_DOMAIN.search(q):
            topic = _general_knowledge_topic(q, self.catalog) or _topic_phrase(q)
            return FanQuery(intent="not_product", out_of_scope_topic=topic)

        superlative = re.search(r"\b(smallest|largest|biggest|widest|cheapest|"
                                r"quietest|best|most|highest|lowest)\b", q)
        for pat, label in UNSUPPORTED_TOPICS.items():
            if not re.search(pat, q):
                continue
            # "How many sweeps are available" is a catalogue question that
            # happens to contain "available". Answering it with "I don't have
            # stock availability recorded" refuses a question we can answer.
            if label == "stock availability" and (
                    SWEEP_LIST_CUE.search(q) or MULTI_SIZE_CUE.search(q)):
                continue
            # "20x20 ft living room, what sweep should I install?" is a sizing
            # question. Refusing it for the word "install" answers a question
            # nobody asked.
            if re.search(r"(?<![\d,.])\d{2,4}\s*(?:sq|square)|"
                         r"(?<![\d,.])\d{1,3}\s*(?:x|by)\s*\d{1,3}", q):
                continue
            # "List all models that offer a flush-mount kit" is a request for
            # a LIST. Answering "we don't record installation" refuses a
            # question the catalogue can answer, on a word in the question
            # rather than on what was asked.
            if (BROWSE_CUE.search(q)
                    and label in ("installation", "speed settings",
                                  "servicing", "stock availability")):
                continue
            if label == "stock availability" and superlative:
                continue
            field = HELD_BY_SOME.get(label)
            if field:
                named = best_name_match(
                    self.catalog.rows,
                    [w for w in re.findall(r"[a-z0-9']{3,}", q)
                     if w not in NAME_STOPWORDS],
                    min_score=60)[1]
                if len(named) == 1 and named[0].get(field):
                    break        # we DO have it for this fan -- answer it
            return FanQuery(intent="unsupported_attribute",
                            unsupported_attribute=label)
        if _looks_non_english(q):
            return FanQuery(intent="not_product",
                            out_of_scope_topic="__language__")
        # "Will a heavy fan fall out of my gypsum false ceiling?" reads as an
        # escalation because of "fall down", but we have the actual answer --
        # never the board, always the slab -- and it ends with the same
        # advice to get it checked. Answer first, escalate inside it.
        if ESCALATE.search(q) and not re.search(
                r"false ceiling|gypsum|plasterboard|\bpop\b|\bcut ?out\b|"
                r"\btray\b|\bslab\b", q):
            return FanQuery(intent="escalate")
        topic = _general_knowledge_topic(q, self.catalog)
        if topic:
            return FanQuery(intent="not_product", out_of_scope_topic=topic)
        if OUT_OF_SCOPE.search(q):
            return FanQuery(intent="not_product", out_of_scope_topic=_topic_phrase(q))
        if re.search(r"\b(bye|goodbye|good bye|cya|see (you|ya)|catch you later|"
                     r"take care|signing off|that'?s all|i'?m done)\b", q):
            return FanQuery(intent="farewell")
        if re.match(r"^(thanks|thank you|thankyou|thx|tysm|ty\b|much appreciated|"
                    r"appreciate it)", q):
            return FanQuery(intent="thanks")
        if re.match(r"^(hi|hii+|hey|hello|helo|yo|hiya|namaste|greetings|"
                    r"good (morning|afternoon|evening|day))\b", q):
            return FanQuery(intent="greeting")
        if re.search(r"what (can|do) you do|how (can|do) you help|what are you|"
                     r"what do you know|your capabilit|help me with|what can i ask|"
                     r"^\s*help\s*!?\s*$|^\s*\?+\s*$|^\s*menu\s*$|"
                     r"^\s*(what|how) now\s*\??$", q):
            return FanQuery(intent="capabilities")
        if re.search(r"\b(everything|all (your )?fans|full range|what do you (sell|have))\b", q):
            # "Show me all fans" is the whole range. "Show all fans under Rs
            # 25,000" is a filtered request that wants the complete list --
            # returning here dropped the filter and offered 137 fans.
            if not re.search(r"\d|\bunder\b|\bover\b|\babove\b|\bbelow\b|"
                             r"\bwith\b|\bwithout\b|\bfor\b|\bin\b|\bbldc\b|"
                             r"\bremote\b|\blight\b|\bblade|\binch|\bcolou?r|"
                             r"\bwood|\bblack\b|\bwhite\b|\bseries\b", q):
                # Returning here skips the sort words further down, so
                # "list all fans a to z" came back newest first.
                if ALPHA_ORDER.search(q):
                    return FanQuery(intent="browse_all", sort="name")
                return FanQuery(intent="browse_all")

        hit = False

        # Work out the seasonal and series intent first: both decide whether a
        # word like "summer" or "classic" is naming a FEATURE or a PRODUCT, and
        # the model matcher runs before either of them otherwise.
        wants_seasonal = bool(SEASONAL_CUE.search(q))
        wants_series = next((name for name, pat in SERIES_RULES
                             if re.search(pat, q)), None)
        generic_request = bool(GENERIC_REQUEST.search(q))

        # No room is ten inches across. When a room or ceiling is given in
        # inches at a plausible feet value, read it as feet -- that is what was
        # meant, and answering the literal reading helps nobody.
        m = re.search(r"\b(?:room|ceiling|height|roof|space)\b[^.]{0,20}?"
                      r"(?<![\d,.])(\d{1,2})\s*(?:inch(?:e|es)?|\bin\b)(?![\d,.])", q)
        if m and 7 <= int(m.group(1)) <= 20:
            q = re.sub(r"(?<![\d,.])" + re.escape(m.group(1)) + r"\s*(?:inch(?:e|es)?|\bin\b)",
                       m.group(1) + " feet", q, count=1)

        # ceiling height -- "9 feet", "9ft ceiling", "low ceiling"
        m = re.search(r"(?<![\d,.])(\d{1,2}(?:\.\d)?)\s*(?:feet|foot|ft|')(?![\d,.])", q)
        if m and re.search(r"ceiling|height|high|tall|room is|roof", q):
            f["ceiling_ft"], hit = float(m.group(1)), True
        elif re.search(r"low[- ]ceiling|false ceiling|low roof", q):
            f["ceiling_ft"], hit = 8.0, True
        if f.get("ceiling_ft") and f["ceiling_ft"] <= 8.5:
            f["category"] = "hugger"

        # room area -- "12x12", "144 sq ft"
        # "x" and "by" are how people write room dimensions; "*" is not, and
        # accepting it made "{{7*7}}" parse as a 49 sq ft room.
        # A feet mark on the first number is still a floor plan: "10' x 12'"
        # was read as a 10 ft CEILING, because the apostrophe broke the pair.
        m = re.search(r"(?<![\d,.{}\[\]*/+])(\d{1,3})\s*(?:feet|foot|ft|')?"
                      r"\s*(?:x|by)\s*(\d{1,3})"
                      r"(?![\d,.{}\[\]*/+])\s*(?:feet|foot|ft|')?", q)
        # "20x20 ft double-height living room" is a 400 sq ft floor. The guard
        # here is meant to catch a stated CEILING height, and "double-height"
        # is a description of the room, not one.
        # ...and the typo pass strips the hyphen, so it arrives as
        # "doubleheight".
        if m and not re.search(r"ceiling|(?<!double)(?<!double[- ])height", q):
            f["room_sqft"], hit = float(m.group(1)) * float(m.group(2)), True
            # The first number of "10' x 12'" is a wall, not the ceiling. It
            # had already been read as a 10 ft ceiling, and the ceiling answer
            # then replaced the sizing answer they actually asked for.
            f.pop("ceiling_ft", None)
            if f.get("category") == "hugger":
                f.pop("category", None)
        else:
            m = re.search(r"(?<![\d,.])(\d[\d,]*)(?![\d,])\s*(?:sq\.?\s*(?:ft|feet)|square (?:feet|foot))", q)
            if m:
                f["room_sqft"], hit = float(m.group(1).replace(",", "")), True
        if f.get("room_sqft"):
            band = recommended_sweep(f["room_sqft"])
            # a small tolerance so a 52" fan still answers a "42-52" band
            f["sweep_min_mm"] = band["min_mm"] - 15
            f["sweep_max_mm"] = band["max_mm"] + 15

        if re.search(r"\ball\b|\bevery\b|\bfull list\b|\blist all\b", q):
            f["want_all"] = True
        if re.search(r"\b(new|latest|recent|just (arrived|launched))\b", q):
            f["is_new"], f["sort"], hit = True, "newest", True
        # Rooms come from the same rules the catalogue uses, so any word it
        # knows ("hall" -> living) the parser knows too. Real rooms win over the
        # size qualifiers, which are only a fallback.
        SIZE_ONLY = ("compact", "large")
        for pool in (SIZE_ONLY[:0] or [n for n, _ in ROOM_RULES if n not in SIZE_ONLY],
                     list(SIZE_ONLY)):
            for name in pool:
                pat = dict(ROOM_RULES)[name]
                if re.search(pat, q):
                    f["room"], hit = name, True
                    break
            if f.get("room"):
                break
        # tolerate the commonest pull-chain misspellings
        # Word-anchored: "suitable" must not match table, "outstanding" must
        # not match standing. Substring matching here produced confident wrong
        # categories on ordinary sentences.
        exact_models = {short_name(r["title"]).lower() for r in self.catalog.rows}
        names_in_q = {w for w in re.findall(r"[a-z]+", q) if w in exact_models}
        for cat, pat in [("twin", r"\btwin|\bdual motor|\bdouble motor|\b2 motor|"
                                  r"\btwo motor|\bdouble fan"),
                         ("exhaust",   r"\bexhaust"),
                         ("wall",      r"\bwall[- ]?(mount|fan)"),
                         ("pedestal",  r"\bpedestal|\btripod|\bstanding fan"),
                         ("table",     r"\btable\b"),
                         ("recessed",  r"\brecessed"),
                         ("hugger",    r"\bhugger|low[- ]ceiling|flush[- ]?mount(?:ed)?|"
                                       r"no down ?rod|without (?:a )?down ?rod"),
                         ("fandelier", r"\bfandelier|\bchandelier"),
                         ("outdoor",   r"\boutdoor fan|\bgarden fan|\boutdoor ceiling"),
                         ("ceiling",   r"\bceiling fan")]:
            # "A comparative sales table" is a document. Reading it as a
            # table fan answered a spreadsheet request with "we don't stock
            # table fans".
            if cat == "table" and re.search(
                    r"(?:sales|comparison|comparative|price|spec|data|"
                    r"summary|breakdown|pivot|excel)\s+table|"
                    r"table\s+(?:showing|of|with|for)", q):
                continue
            if cat == "table" and SPATIAL_TABLE.search(q):
                # A place to hang a fan, not a kind of fan.
                if re.search(r"\bdining\b", q) and not f.get("room"):
                    f["room"], hit = "dining", True
                continue
            if re.search(pat, q) and cat not in names_in_q:
                f["category"], hit = cat, True
                break
        for ex, pat in [("retractable", r"retract|hidden blade|hides? the blade|"
                                        r"doesn'?t look like a fan|invisible blade"),
                        ("quiet",       r"silent|whisper|quiet|noiseless"),
                        ("speaker",     r"speaker|audio|music|bluetooth speaker"),
                        ("multicolour", r"multi[- ]?colou?r|multi colou?r|muticolor|"
                                        r"rgb|colou?r chang|changing colou?r"),
                        ("dimmable",    r"dimm"),
                        ("anti_dust",   r"anti ?dust|dust ?proof|easy clean")]:
            if re.search(pat, q):
                f["extra"], hit = ex, True
                break
        if re.search(r"oscillat|swivel|360|multi[- ]angle|turn(s)? side to side|"
                     r"sweep(s)? the room", q):
            f["extra"], hit = "oscillating", True
        elif re.search(r"reverse|reversib|dual[- ]direction|both direction|winter mode|"
                       r"summer.{0,6}winter", q):
            f["summer_winter"], hit = True, True
        # A noise complaint is a specification. Without this, "anything that
        # hums while she sleeps" matched no rule at all and came back as the
        # generic "tell me what matters most", which reads as not listening.
        if ACOUSTIC_CUE.search(q):
            f["extra"], hit = "quiet", True
            # An induction motor hums by construction; BLDC is the answer to
            # the complaint, not merely a fan that happens to be quiet.
            f["is_bldc"] = True
            if SLEEP_CUE.search(q) and not f.get("room"):
                f["room"] = "bedroom"
        if re.search(r"wooden|wood grain|natural wood", q) and not f.get("extra"):
            f["extra"], hit = "wooden", True
            if f.get("colour") in ("wooden", "wood"):
                f.pop("colour", None)
        # What they ruled OUT. Parsed after the positive rules so the
        # reconciliation below can strip a filter that both set.
        for m_neg in NEGATION.finditer(q):
            for w in re.findall(r"[a-z]{3,}", m_neg.group(1)):
                if w in _NEG_STOPWORDS:
                    continue
                if w in ("wooden", "wood"):
                    f["extra_not"], hit = "wooden", True
                elif w in self.catalog.colour_words:
                    prev = f.get("colour_not")
                    f["colour_not"] = f"{prev}|{w}" if prev and w not in prev else (
                        prev or w)
                    hit = True
        if re.search(r"blue ?to+th|bluetooh|app control|phone control", q):
            f["connectivity"], hit = "bluetooth", True
        elif re.search(r"smart ?home|alexa|google home|voice control|voice assistant", q):
            f["connectivity"], hit = "smart_home", True
        if re.search(r"pull ?ch?a?i?n|pullcahin|pull ?cord", q):
            f["has_pullchain"], hit = True, True
        # "without ANY light kit" missed this rule and then matched the
        # positive one below on the words "light kit" -- the customer was
        # shown exactly the fans they had ruled out.
        if re.search(r"\bwithout\s+(?:a|an|any|the)?\s*lights?\b|"
                     r"\bno lights?\b|\bnot? light kit\b|light[- ]?less", q):
            f["light"], hit = "none", True
        elif re.search(r"with (?:an?\s+)?(?:integrated |built[- ]in |inbuilt |"
                       r"warm |cool |white |dimmable |soft |bright )?lights?\b|"
                       r"\bintegrated lights?\b|\blight kit\b|\bled\b", q):
            f["light"], hit = "included", True
        # Negation first. A bare "remot" substring test set "included" on
        # every mention, so "fans WITHOUT remote" returned the 107 fans that
        # come with one -- the exact opposite of the request.
        if re.search(r"\bwithout\s+(?:a|an|any|the)?\s*remotes?\b|"
                     r"\bno remotes?\b|\bnot?\s+remote\b|"
                     r"remotes?\s+(?:is\s+)?not (?:needed|required|wanted)|"
                     r"don'?t (?:want|need)\s+(?:a\s+)?remote|"
                     r"remote[- ]?less", q):
            f["remote"], hit = "none", True
        elif re.search(r"remote[^.]{0,24}(can be integrated|integrated|optional|can be added)|"
                       r"(optional|integrated)[^.]{0,12}remote", q):
            f["remote"], hit = "optional", True
        elif "remot" in q:
            f["remote"], hit = "included", True
        # Customers say "DC fan" for BLDC as often as they say BLDC.
        if "bldc" in q or re.search(r"\bdc\s+(?:motors?|fans?|ceiling)\b|"
                                    r"\bdc\b(?![\s-]*(?:volt|power|supply|adapter))", q):
            f["is_bldc"], hit = True, True
        elif re.search(r"\bac motors?\b|\bac fans?\b|induction motor", q):
            f["is_bldc"], hit = False, True
        # Any finish the catalogue actually stocks, rather than a short list
        # that quietly missed "brown".
        generic = {"blade", "blades", "colour", "colours", "matte", "finish", "light",
                   "dark", "medium", "bright", "hand", "metal", "modern", "natural",
                   "glossy", "premium", "quality", "grain", "wood",
                   "dual", "twin", "single", "double", "summer", "winter"}
        # Two-word finishes are the norm here ("Antique Copper", "Dark
        # Walnut"). Matching a single word turned "antique copper" into every
        # Antique-anything, so try the pair first.
        cwords = re.findall(r"[a-z]{3,}", q)
        pairs = getattr(self.catalog, "colour_pairs", ())
        found: list[str] = []
        i = 0
        while i < len(cwords) - 0:
            a = cwords[i]
            bb = cwords[i + 1] if i + 1 < len(cwords) else ""
            pair = f"{a} {bb}"
            # "wood finish" is two generic words and describes nothing, but it
            # appears in the catalogue often enough to look like a real pair.
            if bb and pair in pairs and not (a in generic and bb in generic):
                found.append(pair)
                i += 2
                continue
            if a in self.catalog.colour_words and a not in generic:
                found.append(a)
            i += 1
        if found:
            # "black or white" is a request for either. Without an explicit
            # "or" the extra words are usually incidental, so take the first.
            if re.search(r"\bor\b|/", q) and len(found) > 1:
                f["colour"] = "|".join(dict.fromkeys(found[:3]))
            else:
                f["colour"] = found[0]
            hit = True
        # "under 36 inches" / "less than 35W" are not prices
        m = re.search(r"(?:under|below|less than|upto|up to)\s*(?:rs\.?|inr|₹)?\s*"
                      r"(\d[\d,]*)(?![\d,])\s*(k)?(?!\s*(?:inch|\"|''|mm\b|w\b|watt|blade|sq|ft\b|feet|foot|cfm\b|rpm\b|cubic|m3\b|db\b|decibel|degree|hour))", q)
        if m and not re.search(r"(?:under|below|less than)\s*\d+\s*"
                               r"(?:inch|\"|''|mm\b|w\b|watt|blade)", q):
            f["price_max"], hit = _money(m.group(1), m.group(2)), True
        m = re.search(r"(?:under|below|less than|upto|up to)\s*(?<![\d,.])(\d{1,3})\s*"
                      r"(?:inch|\"|'')(?![\d,.])", q)
        if m:
            mm_ = round(int(m.group(1)) * 25.4)
            f["sweep_max_mm"], hit = mm_, True
        m = re.search(r"(?:above|over|larger than|bigger than|more than|greater than|"
                      r"at least|from)\s*(?<![\d,.])(\d{1,3})[\s-]*(?:inch|inches|\"|'')(?![\d,.])", q)
        if m:
            f["sweep_min_mm"], hit = round(int(m.group(1)) * 25.4), True
        # "50 inch to 54 inch" is a range, not two separate sizes
        m = re.search(r"(?<![\d,.])(\d{2,3})\s*(?:inch|inches|\"|'')?\s*"
                      r"(?:to|-|and|through|upto|up to)\s*(\d{2,3})\s*"
                      r"(?:inch|inches|\"|'')(?![\d,.])", q)
        if m and int(m.group(1)) < int(m.group(2)):
            f["sweep_min_mm"] = round(int(m.group(1)) * 25.4) - 15
            f["sweep_max_mm"], hit = round(int(m.group(2)) * 25.4) + 15, True

        # an explicit mm figure is exact, not a starting point
        m2 = re.search(r"(?<![\d,.])(\d{3,4})\s*mm\b(?![\d,.])", q)
        if m2 and "sweep_min_mm" not in f:
            mm_ = int(m2.group(1))
            f["sweep_min_mm"], f["sweep_max_mm"], hit = mm_ - 15, mm_ + 15, True

        m = re.search(r"(?<!under )(?<!below )(?<!than )(?<!over )(?<!above )(?<!least )"
                      r"(?<![\d,.])(\d{2,3})[\s-]*(?:inch|inches|\"|'')(?![\d,.])", q)
        if m and "sweep_max_mm" not in f and "sweep_min_mm" not in f:
            mm = round(int(m.group(1)) * 25.4)
            f["sweep_min_mm"], f["sweep_max_mm"], hit = mm - 30, mm + 30, True
        m = re.search(r"(\d{1,2})\s*(?:\+|or more|and (?:above|up))\s*blades?|"
                      r"(?:at least|minimum)\s*(\d{1,2})\s*blades?", q)
        if m:
            f["blades_min"], hit = int(m.group(1) or m.group(2)), True
        else:
            m = re.search(r"(?<![\d,.])(\d{1,2})\s*[- ]?blades?\b", q)
            if m:
                f["blades"], hit = int(m.group(1)), True

        # Blade material is on the spec sheet of every ceiling fan, so "ABS
        # blades" and "hand-painted blades" are real searches, not decoration.
        mat = re.search(r"\b(abs|acrylic|alumini?um|plywood|wooden|wood|steel|"
                        r"rattan|cane|fib(?:re|er)|hand[\s-]?painted|"
                        r"hand[\s-]?crafted|handwoven)\b[^.]{0,24}\bblades?\b|"
                        r"\bblades?\b[^.]{0,24}\b(abs|acrylic|alumini?um|plywood|"
                        r"wooden|wood|steel|rattan|cane|fib(?:re|er)|"
                        r"hand[\s-]?painted|hand[\s-]?crafted)\b", q)
        if mat:
            word = (mat.group(1) or mat.group(2)).replace("-", " ")
            f["material"], hit = {
                "aluminum": "alumini", "aluminium": "alumini",
                "wooden": "wood", "fiber": "fib", "fibre": "fib",
                "handpainted": "hand painted", "hand painted": "hand painted",
                "hand crafted": "handcrafted", "handcrafted": "handcrafted",
            }.get(word, word), True

        m = re.search(r"(?:under|below|less than|upto|up to|max)\s*(?<![\d,.])(\d{1,3})\s*w\b", q)
        if m:
            f["watt_max"], hit = int(m.group(1)), True
        m = re.search(r"(?:between|from)\s*(?:rs\.?|inr|₹)?\s*(\d[\d,]*)\s*k?\s*(?:and|to|-)\s*"
                      r"(?:rs\.?|inr|₹)?\s*(\d[\d,]*)\s*(k)?", q)
        if m:
            k = m.group(3)
            lo_p, hi_p = _money(m.group(1), k), _money(m.group(2), k)
            # "between Rs 50,000 and Rs 10,000" is the same request written
            # backwards -- answering it with nothing helps nobody.
            f["price_min"], f["price_max"], hit = min(lo_p, hi_p), max(lo_p, hi_p), True
        # "over 8,000 CFM" / "exceeding 7,000 CFM" is airflow, not rupees.
        m_cfm = re.search(r"(?:over|above|more than|exceed\w*|at least|minimum(?: of)?)"
                          r"\s*(\d[\d,]{2,})\s*(?:cfm|cubic)", q)
        if m_cfm:
            f["cfm_min"], hit = int(m_cfm.group(1).replace(",", "")), True
        m = re.search(r"(?:above|over|more than|from)\s*(?:rs\.?|inr|₹)?\s*(\d[\d,]*)(?![\d,])\s*(k)?"
                      r"(?!\s*(?:inch|\"|''|mm\b|w\b|watt|blade|sq|ft\b|feet|foot|cfm\b|rpm\b|cubic|m3\b|db\b|decibel|degree|hour))", q)
        if m and "price_min" not in f:
            f["price_min"], hit = _money(m.group(1), m.group(2)), True
        if re.search(r"\b(biggest|largest|widest)\b|largest (fan|sweep)|"
                     r"\bmax(?:imum)? (?:size|sweep)\b", q):
            f["sort"], hit = "sweep_desc", True
        elif re.search(r"\b(smallest|tiniest|narrowest)\b|"
                       r"\bmin(?:imum)? (?:size|sweep)\b", q):
            f["sort"], hit = "sweep_asc", True
        if re.search(r"high(?:est)? (?:airflow|air ?flow|cfm)|"
                     r"most air|strongest air|max(?:imum)? (?:airflow|cfm)|"
                     r"\bhigh cfm\b", q):
            f["sort"], hit = "airflow_desc", True
        if re.search(r"(?:lowest|least|minimum|low)\s+(?:power|wattage|watts?|"
                     r"consumption|energy)|most (?:efficient|economical)|"
                     r"sort by.{0,20}(?:power|watt|consumption|energy)", q):
            f["sort"], hit = "watt_asc", True
        if re.search(r"\b(cheapest|cheap|budget|affordable|lowest)\b", q):
            f["sort"] = "price_asc"
        elif re.search(r"\b(expensive|premium|luxury|highest|costly|most expensive)\b", q):
            f["sort"], hit = "price_desc", True
        # "list all the ac fans alphabetically" -- the catalogue could always
        # sort by name, but nothing asked it to, so the list came back newest
        # first and read as random.
        if ALPHA_ORDER.search(q):
            f["sort"], hit = "name", True

        # A model name can sit alongside other words ("hawk black", "chakra price"),
        # so look for one in whatever the filter rules did not consume -- not only
        # when nothing else matched.
        _models = {short_name(r["title"]).lower() for r in self.catalog.rows}
        raw_tokens = re.findall(r"[a-z0-9']{3,}", q)
        residual = [w for w in raw_tokens
                    if w not in NAME_STOPWORDS or w in _models]
        models = {short_name(r["title"]).lower() for r in self.catalog.rows}
        # A colour is a colour, not a model -- unless a fan is named that
        # ("Cherry", "Maple"). Short words must match almost exactly or "car"
        # starts claiming Caribbean.
        cands = [w for w in residual
                 if not (w in self.catalog.colour_words and w not in models)
                 # 4 is enough: "slsa", "clif" and "dak" are real attempts at
                 # real names. Shorter words are still filtered by the score,
                 # and stopwords never reach here.
                 and (len(w) >= 4 or w in models)
                 # a word that named a room or a category is that room, not a fan
                 and not (_is_rule_word(w) and w not in models)
                 and (w not in FAN_DESCRIPTORS or w in models)]
        if cands:
            # Exact/prefix matches always count; a fuzzy one only when the
            # question is actually about a fan, or is just the name itself.
            # A room-suitability question ("can X go in the kitchen?") names a
            # fan just as plainly as a spec question does, and naming a room is
            # itself the cue.
            fuzzy_ok = (bool(ATTR_CUE.search(q)) or len(q.split()) <= 2
                        or bool(ROOM_FIT_CUE.search(q)) or f.get("room") is not None)
            # "<name> fan" / "<name> ceiling fan" is how people point at a model
            before_fan = set(re.findall(
                r"\b([a-z][a-z'-]{2,})\s+(?:ceiling\s+|designer\s+|luxury\s+|"
                r"multi[- ]?head\s+|decorative\s+)?fans?\b", q))
            word, found = best_name_match(self.catalog.rows, cands, min_score=48,
                                          allow_fuzzy=fuzzy_ok, raw_words=raw_tokens,
                                          strong_words=residual, prefer=before_fan)
            top = max((name_score(word, short_name(r["title"]))
                        for r in found), default=0) if found else 0
            # "i want summer fans" asks for a KIND of fan. Routing it to the
            # one product whose name starts with that word answers a question
            # nobody asked, so a generic request keeps the name only when it
            # identifies the model outright.
            exact = any(short_name(r["title"]).lower() == word for r in found)
            generic_collapse = (generic_request and not exact
                                and (wants_seasonal or wants_series))
            # A fuzzy score in the 40-55 band is noise, not a match: 18,000
            # ordinary English words score 40 or better against some model.
            # That is how "DALI automation" opened Bali, "models along with
            # their MRPs" opened Avalon, and "oil filter" found a fan in oil.
            # Below 56 the word has to be backed by a real attribute cue --
            # which is what distinguishes a typo the customer meant ("sautn
            # have light?") from a word that merely rhymes with a fan.
            weak = top < 56
            if weak and not ATTR_CUE.search(q):
                found = []
            # A weak match on a SHORT token is an acronym or an abbreviation,
            # not a misspelling: "DALI automation" opened Bali. A real typo of
            # a model name is longer than four characters.
            if weak and len(word or "") <= 4:
                found = []
            # A finish word alone does not choose a model. "A light that goes
            # from bright WHITE to warm yellow" opened White Knight.
            if (word and word in self.catalog.colour_words
                    and not any(short_name(r["title"]).lower() == word
                                for r in found)):
                found = []
            # ...and a connective is never a model, however it scores:
            # "blades that LOOK like palm leaves" was answered "Loop has 3
            # blades".
            # best_name_match can return a two-word name ("baby neptune"),
            # so check every word of it: "warm yellow for NIGHT TIME" was
            # matched to a model on that pair.
            if any(w in _COMMON_WORDS for w in (word or "").split()):
                found = []
            if found and not generic_collapse and not (top < 55 and len(found) > 1):
                f["product_name"], hit = word, True
            elif ATTR_CUE.search(q):
                # A name-shaped word we do not stock. Saying so is the whole
                # answer: silently searching the rest of the question instead
                # ("Is the Grace fan AC or BLDC?" -> 66 ceiling fans) reads as
                # confirmation that we sell a Grace.
                named_before_fan = set(re.findall(
                    r"\b([a-z][a-z'-]{3,})\s+(?:ceiling\s+|designer\s+|luxury\s+)?"
                    r"fans?\b", q))
                # ...and the name can follow instead: "a fan named Dinesh".
                named_before_fan |= set(re.findall(
                    r"\bfans?\s+(?:called|named|model)\s+([a-z][a-z'-]{3,})", q))
                unknown = next(
                    (w for w in cands
                     if (w in named_before_fan or w == word)
                     and w not in FAN_DESCRIPTORS
                     # "all 52-inch fan models ALONG with their MRPs" is not
                     # a customer asking for a fan called Along.
                     and w not in _COMMON_WORDS
                     # An attempt at a real name lands NEAR one. A word that
                     # resembles nothing we sell is a description, so ignore it
                     # and answer the rest of the question instead of denying a
                     # product exists.
                     and max((name_score(w, short_name(r["title"]))
                              for r in self.catalog.rows), default=0) >= 40
                     and not any(ch.isdigit() for ch in w)
                     and len(w) >= 4 and w not in ATTR_VOCAB
                     and w not in self.catalog.colour_words
                     and not _is_rule_word(w)
                     # a word that names a spec is not a model name:
                     # "power consumption of the Grace fan" is not a fan
                     # called Power.
                     and not any(re.search(p, w) for _, p in ATTR_QUESTIONS)
                     and not find_by_name(self.catalog.rows, w, min_score=60)),
                    None)
                if unknown:
                    f["unknown_model"], hit = unknown, True
        else:
            # Multi-word names such as "baby neptune" or "king edward".
            phrase = " ".join(residual)
            # The same guards as the single-word path: "warm yellow for NIGHT
            # TIME" was matched to a model, and "night" and "time" are words
            # in a sentence, not a fan.
            ordinary = any(w in _COMMON_WORDS or w in self.catalog.colour_words
                           for w in residual)
            if (phrase and len(residual) <= 3 and not ordinary
                    and find_by_name(self.catalog.rows, phrase, min_score=70)):
                f["product_name"], hit = phrase, True

        # --- seasonal / series reconciliation -----------------------------
        # These have to run last: whether "summer" is a FEATURE or the fan
        # called Summer Garden depends on what the name matcher found, and the
        # name matcher runs after the feature rules.
        named = (f.get("product_name") or "").lower()
        named_exactly = named in exact_models

        # A generic request for a kind of fan beats a single product, even when
        # that product's name matches exactly: "show me classic fans" wants the
        # Classical Vintage range, not the one fan called Classic.
        if generic_request and wants_series and named and named in q.split():
            f.pop("product_name", None)
            named, named_exactly = "", False

        # "Besides the wooden ones" matched the wooden rule as well, which
        # returned exactly what they ruled out. The exclusion wins.
        if f.get("extra_not") and f.get("extra") == f["extra_not"]:
            f.pop("extra", None)
        # "Wooden" is both a blade material and a finish, so ruling it out has
        # to clear both -- otherwise "besides the wooden ones" returned the
        # wooden ones.
        if f.get("extra_not") == "wooden" and (f.get("colour") or "").lower() in (
                "wooden", "wood"):
            f.pop("colour", None)
        if f.get("colour_not") and f.get("colour"):
            ruled_out = set(f["colour_not"].split("|"))
            if set(f["colour"].split("|")) <= ruled_out:
                f.pop("colour", None)

        # "Winter fans" asks for the reversing FEATURE. The name matcher had
        # already claimed the word for the nearest model -- "summer" opened
        # Summer Garden, "winter" opened Twister -- so one product card
        # answered a question about 92 fans.
        if wants_seasonal and not named_exactly and named and \
                named.lower() in ("winter", "summer", "seasonal", "reversible"):
            f.pop("product_name", None)
            named = ""

        if wants_seasonal and not named_exactly:
            f["summer_winter"], hit = True, True
        if wants_series and not named_exactly:
            f["series"], hit = wants_series, True

        # A named product is a lookup: a feature or series filter alongside it
        # only narrows the one fan they asked for, and can hide it entirely.
        if named_exactly:
            f.pop("series", None)
            if wants_seasonal:
                f.pop("summer_winter", None)
            for k in ("colour", "room", "category"):
                if k in f and not re.search(r"\b(?:in|for|with)\b", q):
                    f.pop(k, None)

        # Reconcile at the end, once every rule has had its say: "wooden" is a
        # blade material, so it must not ALSO sit in the finish filter -- setting
        # both matched nothing.
        # "outdoor fans": the room and the category say the same thing, but the
        # category is title-based and far narrower. Keep the room.
        if f.get("category") and f.get("category") == f.get("room"):
            f.pop("category", None)

        # Don't state the same fact twice: "wooden blades" is either the extra
        # or the material, not both. And a motor mode is never a finish.
        if f.get("material") == "wood":
            f.pop("extra", None) if f.get("extra") == "wooden" else None
            if str(f.get("colour", "")).lower() in ("wooden", "wood"):
                f.pop("colour", None)
        # A word that names both a fan and something else is a FILTER once
        # the customer has stacked other constraints on it. "White hugger fans
        # for a bedroom" opened the fan called Hugger and answered "Hugger
        # comes in Mud Brown"; "5-blade fans in Brazilian Cherry" answered
        # about Mini Cherry.
        _name = str(f.get("product_name") or "").lower()
        # ...but only when they are BROWSING. "Does Hugger have a light?" and
        # "What is the price of Cherry Mini?" are questions about one fan, and
        # the answer is that fan's spec, not a filtered list.
        # There is a fan called Max, but "at max speed" is not asking for it.
        if _name and re.search(
                r"\b" + re.escape(_name) + r"\s+(?:speed|setting|mode|rating|"
                r"power|level|rpm)\b", q):
            f.pop("product_name", None)
            _name = ""
        if _name and re.match(r"\s*(?:does|do|is|are|was|were|what|which|"
                              r"how|can|could|has|have|will|price of|tell)\b", q):
            _name = ""
        if _name:
            _others = sum(1 for k in ("room", "colour", "price_min", "price_max",
                                      "is_bldc", "blades", "material", "series",
                                      "light", "remote", "has_pullchain", "extra")
                          if f.get(k) is not None)
            _head = _name.split()[0]
            if _name in CATEGORIES and (_others >= 1 or BROWSE_CUE.search(q)):
                f["category"] = _name
                f.pop("product_name", None)
            elif _head in self.catalog.colour_words and f.get("colour"):
                f.pop("product_name", None)
            elif (_others >= 1 and BROWSE_CUE.search(q)
                  and f.get("category") and re.search(r"\b\w+s\b", q)):
                # "Show me crystal chandeliers above Rs 45,000" is a browse
                # with a style word, not a lookup of the fan called Crystal.
                f.pop("product_name", None)

        if str(f.get("colour", "")).lower() in ("reversible", "retractable",
                                                "dimmable", "multicolour"):
            f.pop("colour", None)

        # A blade you can flip to show a different finish -- the catalogue
        # lists it as "Reversible Blades". Nothing to do with the motor
        # reversing, which is what a bare "reversible" means, so this is set
        # last, after the rule that strips that word.
        if re.search(r"reversib\w*\s+blades?|blades?\s+(?:are\s+)?reversib\w*|"
                     r"dual[\s-]?colou?r|dualcolou?r|two[\s-]?tone", q):
            f["colour"], hit = "reversible blades", True
            f.pop("summer_winter", None)

        if f.get("extra") and str(f.get("colour", "")).lower().rstrip("s") in (
                str(f["extra"]).lower().rstrip("s"), "wood"):
            f.pop("colour", None)

        if not hit:
            # Genuinely not understood -- say so rather than showing everything.
            for k in FILTER_FIELDS:
                f.pop(k, None)
            f.pop("want_all", None)
        f["intent"] = "search"
        return FanQuery(**f)

    def _keyword_fastpath(self, question: str, active: dict | None) -> FanQuery | None:
        """Answer common phrasings without touching the model at all.

        The keyword parser costs microseconds where the model costs seconds, so
        anything it recognises with confidence should never reach the model.
        It only claims a question when it positively matched something, and it
        stands aside for negation/comparison, which it reads wrongly.
        """
        q = _fix_typos(question.lower().strip())

        # Bare refinements of the current search. These are among the commonest
        # things anyone types, and they had no rule at all -- so every one of
        # them cost a round trip to the model, and once that call was capped
        # they started coming back as "what matters most to you?".
        if active:
            refine = {
                r"^(show me |got |any |something |anything )?(cheap(er)?|"
                r"lower priced|less expensive|more affordable)( ones| options| fans)?\??$":
                    ("sort", "price_asc"),
                r"^(show me |got |any |something |anything )?(more expensive|pricier|"
                r"dearer|premium|higher priced|luxury)( ones| options| fans)?\??$":
                    ("sort", "price_desc"),
                r"^(show me |got |any )?(bigger|larger)( ones| options| fans)?\??$":
                    ("sort", "sweep_desc"),
                r"^(show me |got |any )?(smaller|compact(er)?)( ones| options| fans)?\??$":
                    ("sort", "sweep_asc"),
                r"^(show me |any )?(more|others?|any others?|more options|"
                r"show more|next)( ones| fans)?\??$": ("want_all", True),
            }
            for pat, (field, value) in refine.items():
                if re.fullmatch(pat, q.strip()):
                    carried = {k: v for k, v in active.items()
                               if k in FILTER_FIELDS and v is not None}
                    return FanQuery(intent="search", **carried, **{field: value})

        if NEEDS_LLM.search(q):
            return None
        # Length is not a reason to skip the keyword parser -- a long question
        # that plainly names a room, a size or a model is answered exactly and
        # instantly. Anything it does not recognise still falls through below.
        cand = self._parse_stub(question, active)
        if cand.intent in ("greeting", "browse_all", "thanks", "farewell",
                           "about_self", "company", "not_product", "capabilities",
                           "unsupported_attribute", "escalate") or cand.product_name \
                or cand.unknown_model:
            return cand
        if any(getattr(cand, k, None) is not None for k in FILTER_FIELDS):
            return cand
        if cand.ceiling_ft is not None or cand.room_sqft is not None:
            return cand   # sizing advice is an answer in its own right
        if cand.sort != "newest":
            return cand   # they asked for an ordering -- that is a real request

        # Nothing matched. If there is no substance here ("what", "hmm", "ok"),
        # ask rather than hand it to the model, which will invent a filter.
        words = [w for w in re.findall(r"[a-z0-9]+", q) if w not in FILLER]
        if not words:
            return cand   # no filters set -> the caller asks a follow-up
        # A single unrecognised word ("asdfgh") is not worth a model call either:
        # it matches no product and no attribute, so there is nothing to find.
        if len(words) == 1 and not find_by_name(self.catalog.rows, words[0], min_score=58):
            return cand
        return None
        return None  # understood nothing -- let the model try

    def parse(self, question: str, active: dict | None = None) -> FanQuery:
        if KIND == "stub":
            return self._parse_stub(question, active)

        fast = self._keyword_fastpath(question, active)
        if fast is not None:
            return fast

        if KIND == "openai":
            system = _system(active) + "\n\n" + parsers.FIELD_GUIDE.format(
                rooms=", ".join(ROOMS))
            # Ollama gets its native endpoint so reasoning can be switched off.
            call = (parsers.ollama_parse if "11434" in BASE_URL
                    else parsers.openai_parse)
            try:
                if call is parsers.ollama_parse:
                    data = call(system, question, BASE_URL, MODEL,
                                schema=_filter_schema())
                else:
                    data = call(system, question, BASE_URL, MODEL)
                data.pop("unsupported_attribute", None) if data.get(
                    "intent") != "unsupported_attribute" else None
                return FanQuery(**data)
            except (ValidationError, ValueError, KeyError, TypeError) as e:
                # A malformed reply means "not understood", which asks a
                # follow-up. It must never become "here is the whole catalogue".
                print(f"[parse] {type(e).__name__}: {e}")
                return FanQuery(intent="search")
            except Exception as e:  # network, rate limit, provider outage
                print(f"[parse] backend error: {type(e).__name__}: {e}")
                return FanQuery(intent="search")

        resp = self.client.messages.parse(
            model=MODEL,
            max_tokens=2000,
            # The system prompt and schema are identical on every request, so
            # caching them cuts the per-question cost by roughly two thirds.
            # cache_control belongs ON the system block -- passed as a
            # top-level argument it is not a parameter of messages.parse(),
            # and every LLM-routed question died in the fallback branch.
            system=[{"type": "text", "text": _system(active),
                     "cache_control": {"type": "ephemeral"}}],
            output_config={"effort": "low"},  # a parse, not a reasoning task
            messages=[{"role": "user", "content": question}],
            output_format=FanQuery,
        )
        return resp.parsed_output

    def _ground(self, q: "FanQuery", question: str) -> "FanQuery":
        """Drop any filter the question shows no evidence for.

        A small model handed a vague question will confidently fill the schema
        with things nobody asked for ("hmm" -> room=bedroom). Requiring a
        lexical trace in the question keeps invention out of the results.
        """
        # Check evidence against the same corrected text the parser used --
        # otherwise a fixed typo ("kichen" -> kitchen) is parsed correctly and
        # then thrown away here for having no trace in the raw question.
        t = _fix_typos(question.lower())
        evidence = {
            "room":          lambda: bool(re.search(
                                r"\bbedroom|\bliving|\blounge|\bhalls?\b|\bdining|\bstudy\b|"
                                r"\boffice|\bkitchen|\bkids?\b|\bchild|\bnursery|\bstudio|"
                                r"\bdressing|\bfoyer|\bentry|\bbalcon|\boutdoor|\bpatio|"
                                r"\bterrace|\bbath|\bcafe|\brestaurant|\bshop|\broom|"
                                r"\bvillas?\b|\bsuite|\btheat|\butility\b|\bsmall\b|"
                                r"\bcompact\b|\blarge\b|\bspacious|\bresort|\bhotel|"
                                r"\blobby\b|\bcommercial", t)),
            "has_pullchain": lambda: bool(re.search(r"pull|chain|cord", t)),
            "light":         lambda: bool(re.search(r"light|led|lamp|lumin", t)),
            "remote":        lambda: bool(re.search(r"remote|control|integrat", t)),
            "is_bldc":       lambda: bool(re.search(r"bldc|\bdc\b|energy|efficien|inverter", t)),
            "summer_winter": lambda: bool(re.search(r"summer|winter|revers", t)),
            "is_new":        lambda: bool(re.search(r"new|latest|recent|arriv", t)),
            "colour":        lambda: bool(re.search(r"colou?r|black|white|wood|walnut|brass|gold|"
                                                    r"chrome|silver|grey|brown|beige|finish", t)),
            "connectivity":  lambda: bool(re.search(r"blue ?to+th|bluetooh|smart|alexa|"
                                                    r"google|voice|app|wifi|wi-fi", t)),
            # word-anchored: "suitable" must not count as evidence for table
            "category":      lambda: bool(re.search(r"\bexhaust|\bwall|\bpedestal|\btripod|"
                                                    r"\bstanding\b|\btable\b|\brecess|"
                                                    r"\bhugger|\bfandelier|\bchandelier|"
                                                    r"\boutdoor|\bsmart|\bceiling|\btwin|"
                                                    r"\bdual\b|\bdouble\b|\bmotor", t)),
            "price_min":     lambda: bool(re.search(r"\d|price|cost|budget|cheap|"
                                                    r"expensive|\brs\b|\binr\b|₹", t)),
            "price_max":     lambda: bool(re.search(r"\d|price|cost|budget|cheap|"
                                                    r"expensive|\brs\b|\binr\b|₹", t)),
            "sweep_min_mm":  lambda: bool(re.search(r"\d|inch|mm|sweep|size|span|small|large", t)),
            "sweep_max_mm":  lambda: bool(re.search(r"\d|inch|mm|sweep|size|span|small|large", t)),
            "blades":        lambda: bool(re.search(r"\d|blade", t)),
            "blades_min":    lambda: bool(re.search(r"\d.*blade|blade.*\d", t)),
            "watt_max":      lambda: bool(re.search(r"\d\s*w\b|watt|power|energy", t)),
            "watt_min":      lambda: bool(re.search(r"\d\s*w\b|watt|power|energy", t)),
            "extra":         lambda: bool(re.search(r"speaker|audio|music|multi|colou?r|"
                                                    r"rgb|dimm|dust|clean|reversible|"
                                                    r"summer|winter|retract|hidden|silent|"
                                                    r"whisper|quiet|wood|oscillat|360|"
                                                    r"swivel|angle", t)),
            "summer_winter": lambda: bool(re.search(r"summer|winter|revers|dual[- ]direction|"
                                                    r"both direction|360", t)),
            "ceiling_ft":    lambda: bool(re.search(r"\d|ceiling|height|low|roof", t)),
            "room_sqft":     lambda: bool(re.search(r"\d|room|hall|area|size|sq", t)),
            "want_all":      lambda: bool(re.search(r"\ball\b|every|everything|full (list|range)|complete", t)),
        }
        # "multi colour" is a light feature, not a finish
        if q.colour and re.search(r"multi|rgb|chang", q.colour.lower()):
            q.extra, q.colour = q.extra or "multicolour", None
        # and any other colour we do not actually stock is dropped rather than
        # quietly returning nothing
        if q.colour and not any(w in self.catalog.colour_words
                                for w in re.findall(r"[a-z]{3,}", q.colour.lower())):
            q.colour = None

        if q.extra == "wooden" and (q.colour or "").lower() in ("wooden", "wood"):
            q.colour = None
        for field, has in evidence.items():
            if getattr(q, field, None) is not None and not has():
                setattr(q, field, None)
        if q.want_all and not evidence["want_all"]():
            q.want_all = None

        # A model asked "how many blades does it have" answered product_name
        # "blades" -- and the reply named a real fan ("Propeller has 3 blades"),
        # which is a wrong-fan answer dressed as a correct one. A name the
        # customer never typed, or one that is plainly a filter word, is not a
        # product name.
        if q.product_name:
            name = q.product_name.strip().lower()
            words = set(re.findall(r"[a-z0-9']{2,}", name))
            if (not words
                    or words <= NAME_STOPWORDS
                    or not all(w in t for w in words)
                    or not find_by_name(self.catalog.rows, name, min_score=70)):
                q.product_name = None

        # A named fan is a lookup, not a filtered search: "what about Avalon?"
        # after "in white" was still carrying colour=white into the answer.
        if q.product_name:
            for field in FILTER_FIELDS:
                if field != "product_name":
                    setattr(q, field, None)
        return q

    # --- the answer -------------------------------------------------------
    MAX_QUESTION = 400          # characters; ~60 words is a long fan question

    def ask(self, question: str, active: dict | None = None, limit: int = 12,
            skip_layout: bool = False) -> dict:
        """skip_layout: the customer has already chosen text or cards, so do
        not ask again -- this is the re-run of their held question."""
        t0 = time.perf_counter()
        # Unbounded input is a free trip to the model for whoever sends it.
        # Truncate rather than reject: a long question usually has a real one
        # inside it, and the parse is over a filter vocabulary anyway.
        question = _normalise_symbols(
            " ".join(str(question or "").split())[:self.MAX_QUESTION])
        # The referent travels separately from the filter, so pull it out first.
        referent = (active or {}).pop("_last_product", None)
        # How they want results shown is a preference for the whole
        # conversation, not part of the running filter, so it has to survive
        # a fresh search -- which is exactly what starting a new one wipes.
        layout_pref = (active or {}).get("_layout")
        held_list = (active or {}).get("_pending_list")
        if active and FRESH_SEARCH.search(question.lower()):
            active = None      # they named a fan -- start a new search
        # "does it have a light" is a question about the fan just discussed.
        # Rewriting it to name that fan means every downstream rule -- the
        # attribute matcher, the fast path -- works with no special casing.
        # Intent boundary: if this turn names a room, a size, a budget or a
        # category, it is a new search and the sticky model is dropped.
        if referent and NEW_SUBJECT.search(_fix_typos(question.lower())):
            referent = None
        if referent and PRONOUN_REF.search(question.lower()):
            named, _ = best_name_match(
                self.catalog.rows,
                [w for w in re.findall(r"[a-z0-9']{3,}", question.lower())
                 if w not in NAME_STOPWORDS], min_score=70)
            if not named:
                question = re.sub(PRONOUN_REF, referent, question, count=1)
                active = None      # a question about one fan, not a filter
        key = (" ".join(question.lower().split()), json.dumps(active, sort_keys=True))
        if " ".join(question.strip().lower().split()) in (
                LIST_CHOICE.lower(), CARD_CHOICE.lower(),
                FULL_LIST_CHOICE.lower()):
            # A button press, not a question. Parsing "Expand full list" sent
            # it to the model, which on the server's qwen took 20-60 s and
            # usually timed out -- the button sat on "Loading..." meanwhile.
            # The layout branch below answers it without a parse.
            q = FanQuery(intent="search")
        else:
            cached = self._cache.get(key)
            if cached is not None:
                q = cached.model_copy()
            else:
                # The keyword parser only fires on patterns it can point at, so its
                # output is trusted. Grounding exists to catch the model inventing
                # filters -- applying it to the parser discards good matches (a
                # question saying "doesn't look like a fan" has no word "retract").
                fast = self._keyword_fastpath(question, active)
                if fast is not None:
                    q = fast
                    q.intent = q.intent or _infer_intent(q)
                else:
                    q = self.parse(question, active)
                    q.intent = q.intent or _infer_intent(q)
                    if q.intent == "search":
                        q = self._ground(q, question)
                if len(self._cache) < 2000:
                    self._cache[key] = q.model_copy()
        parse_ms = int((time.perf_counter() - t0) * 1000)

        def _run_pending(pending_q: str, as_text: bool, cap: int,
                         pref: str | None = None):
            """Re-run the held question and render it the way they chose."""
            inner = self.ask(pending_q, active=None, limit=cap,
                             skip_layout=True)
            if not as_text:
                if pref:
                    inner["active"] = {**(inner.get("active") or {}),
                                       "_layout": pref}
                return inner
            cards = inner.get("products") or []
            if not cards:
                # Not a list -- a clarify prompt, a refusal, a sizing answer.
                # Cutting it to its first line and appending an empty list
                # left "Tell me what matters most:" and nothing after it.
                return inner
            total_n = inner.get("total") or len(cards)
            body = _as_text_list(cards, total_n, limit=cap)
            head = inner.get("reply", "").split("\n")[0].strip()
            inner["reply"] = (head + "\n\n" + body) if head else body
            inner["products"] = []          # text list, so no carousel
            more = total_n > min(cap, len(cards))
            inner["suggestions"] = ([FULL_LIST_CHOICE] if more else []) + [CARD_CHOICE]
            # The client adds its own "Show all N" whenever total exceeds the
            # cards on screen. In text mode there are no cards, so it appeared
            # next to "Expand full list" offering the same thing twice.
            inner["text_list"] = True
            inner["active"] = {"_pending_list": pending_q,
                               **({"_layout": pref} if pref else {})}
            return inner

        def out(reply, products=(), total=0, carry=None, **extra):
            # `carry` was set on ONE return path, so the client reset its state
            # to null after every product lookup and no follow-up could resolve.
            # The referent rides along on any answer about a specific fan.
            about = extra.get("answered_about") or (
                products[0].get("title") if extra.get("detail") and products else None)
            forward = dict(carry) if carry else {}
            if layout_pref:
                forward["_layout"] = layout_pref
            if about:
                forward["_last_product"] = short_name(about)
            elif carry and referent:
                forward["_last_product"] = referent
            return {
                "reply": reply, "products": list(products), "total": total,
                "filter": q.model_dump(exclude_none=True),
                # What the next question should refine. None = start fresh.
                "active": forward or None,
                "parse_ms": parse_ms, **extra,
            }

        _nq = _fix_typos(question.lower())
        not_stocked = (None if NOT_STOCKED_EXEMPT.search(_nq)
                       else NOT_STOCKED.search(_nq))
        if not_stocked:
            item = not_stocked.group(0)
            plural = item if item.endswith("s") else item + "s"
            also = ""
            if q.category or q.product_name:
                kind = q.category or "fan"
                rows_k, n_k = self.catalog.search(category=q.category, limit=3)
                if rows_k:
                    also = (f" We do make {kind} fans -- "
                            + _join([short_name(r["title"]) for r in rows_k])
                            + f", {n_k} in all." if n_k > len(rows_k)
                            else f" We do make {kind} fans: "
                            + _join([short_name(r["title"]) for r in rows_k]) + ".")
            return out(
                f"Acme doesn't make {plural} -- fans are the whole range."
                + (also or " I can help you find a ceiling, pedestal, wall, "
                           "exhaust or recessed fan instead."))

        # Engineering and architecture questions are answered from standard
        # practice, before anything tries to make them a catalogue lookup.
        # "Show luxury Fandeliers with retractable blades above Rs 40,000" is a
        # SEARCH that happens to name a feature. The technical layer explains
        # how features work, so it must stand aside when the customer is
        # plainly browsing with filters attached.
        # Before the aggregates: "lumen output and CRI of the LED kits" was
        # answered with the list of every finish we stock, because it asks
        # about light and the aggregate saw a list request.
        _note = physics_notes.note_for(question)
        if _note and not BROWSE_CUE.search(question.lower()):
            if physics_notes.needs_human(question):
                return out(_note + _contact_block(question), needs_human=True)
            return out(_note)

        tray = _tray_fit(self, question)
        if tray:
            return out(tray)

        # A question about the catalogue as a whole, answered from it.
        agg = _catalog_aggregate(self, question)
        if agg:
            return out(agg)

        # Two rooms compared is advice, not a product search and not
        # out of scope.
        rc = _room_comparison(self, question)
        if rc:
            lead, rows, total = rc
            return out(lead, [detail(r) for r in rows], total)

        # A browse is a request for PRODUCTS. "I want a light that changes
        # from white to warm yellow" carries a filter and a browse verb but
        # names no product, and it is asking how the light works.
        # --- the customer answering "text or cards?" ---------------------
        _held = held_list
        _pref = layout_pref
        # Narrowing a search already on screen: "show me options under Rs
        # 35,000" is a refinement, and stopping to ask how to display it
        # loses the thread.
        _refining = bool(active) and any(
            k in FILTER_FIELDS for k in (active or {}))
        if _held:
            # Match the buttons, not merely the words in them: "list 52inch
            # fans" is a new question that happens to contain "list", and a
            # substring test re-ran the held one instead.
            _c = " ".join(question.strip().lower().split())
            if _c == CARD_CHOICE.lower():
                return _run_pending(_held, as_text=False, cap=limit, pref="cards")
            if _c == FULL_LIST_CHOICE.lower():
                return _run_pending(_held, as_text=True, cap=ALL_LIMIT, pref="text")
            if _c == LIST_CHOICE.lower():
                return _run_pending(_held, as_text=True, cap=LIST_PREVIEW, pref="text")
            # Anything else means they moved on, so the held question is
            # spent -- leaving it set would block the remembered preference
            # from applying to the NEW question.
            _held = None
        elif " ".join(question.strip().lower().split()) in (
                LIST_CHOICE.lower(), CARD_CHOICE.lower(),
                FULL_LIST_CHOICE.lower()):
            # A layout button with no question behind it -- a page from
            # before a deploy drops the held question. Treated as a question
            # of its own, "List (text names only)" came back as a clarify
            # prompt cut down to its first line.
            return out("Which fans would you like to see? Tell me a type, a "
                       "room or a size -- for example \"all BLDC fans\" or "
                       "\"fans for a bedroom\".", needs_input=True,
                       suggestions=_FALLBACK_CHIPS)

        # They named the format outright, or told us last time.
        _stated = _format_stated(_fix_typos(question.lower()))
        # _wants_list() is false once a format IS stated, so requiring it here
        # made "just the names of bldc fans" fall through to cards -- the one
        # phrasing that says outright which format it wants.
        if not skip_layout and (
                _stated == "text"
                or (_pref == "text" and not _stated and _wants_list(question))):
            return _run_pending(question, as_text=True, cap=LIST_PREVIEW,
                                pref="text")

        browsing = (BROWSE_CUE.search(question.lower())
                    and re.search(r"\bfans?\b|\bmodels?\b|\bfandelier|"
                                  r"\bhugger\b|\bchandelier|\boptions?\b|"
                                  r"\bpieces?\b", question.lower())
                    and any(getattr(q, k, None) is not None for k in FILTER_FIELDS))
        # Specs the catalogue does not carry -- decibels, weight, IP rating,
        # canopy pitch, LED life, power factor. Checked BEFORE the technical
        # rules, because a neighbouring rule answers a neighbouring question:
        # "what voltage fluctuation can the driver take" was met with advice
        # about surge protection, which is related and is not the answer.
        if not browsing:
            note = physics_notes.note_for(question)
            if note:
                if physics_notes.needs_human(question):
                    return out(note + _contact_block(question), needs_human=True)
                return out(note)

        tech = None if browsing else _technical_answer(self, question)
        if tech:
            return out(tech)

        if q.intent == "greeting":
            return out(GREETING)

        if q.intent == "thanks":
            return out(THANKS)

        if q.intent == "farewell":
            return out(FAREWELL)

        if q.intent == "about_self":
            return out(ABOUT_SELF_REPLY)

        if q.intent == "company":
            return out(COMPANY_REPLY, needs_human=True)

        if q.intent == "capabilities":
            return out(CAPABILITIES_FULL)

        if q.product_name is None and q.unknown_model:
            near = find_by_name(self.catalog.rows, q.unknown_model, min_score=40)
            tail = (" Did you mean "
                    + " or ".join(short_name(r["title"]) for r in near[:2]) + "?"
                    if near else "")
            return out(
                f"We don't have a fan called {q.unknown_model.title()}.{tail}",
                needs_input=True, suggestions=_FALLBACK_CHIPS)

        if (q.category and _asked_attribute(question, self.catalog.colour_words,
                                       self.catalog.model_words)
                == "price" and not q.product_name):
            rows_c, n = self.catalog.search(category=q.category, limit=0)
            all_c = [r for r in self.catalog.rows if q.category in r["categories"]]
            if all_c:
                lo = min(r["price_min"] for r in all_c)
                hi = max(r["price_max"] for r in all_c)
                cheapest = min(all_c, key=lambda r: r["price_min"])
                dearest = max(all_c, key=lambda r: r["price_max"])
                return out(
                    f"Our {len(all_c)} {q.category} fans run from "
                    f"Rs{int(lo):,} to Rs{int(hi):,} -- "
                    f"{short_name(cheapest['title'])} is the least expensive and "
                    f"{short_name(dearest['title'])} the most.")

        if q.intent == "escalate":
            _log_miss(question, q)
            return out(
                "That one needs a person -- it's about installation, service or "
                f"a custom order rather than the catalogue.\n\n{CONTACT}",
                needs_human=True)

        cmp_reply = (_model_comparison(self, question)
                     or _blade_comparison(self, question)
                     or _motor_comparison(self, question))
        if cmp_reply:
            return out(cmp_reply)

        # "how does reverse rotation help in winter" is a how-it-works question
        if re.search(r"how does .*(reverse|winter)|why .*(reverse|winter mode)|"
                     r"what does reverse", question.lower()):
            return out(
                "In summer the blades turn anticlockwise and push air down, giving you "
                "the wind-chill effect. In winter you reverse them: the fan turns "
                "clockwise and pulls air up, pushing the warm air trapped at ceiling "
                "level back down the walls without a draught. "
                f"{sum(1 for r in self.catalog.rows if r.get('summer_winter'))} of our "
                "fans have that reverse mode.")

        ql = question.lower()

        # "12x12 bedroom versus a 15x20 living room" -- two rooms in one question.
        # Answering only the first one silently ignores half the question.
        areas = [float(x) * float(y) for x, y in
                 re.findall(r"(\d{1,3})\s*(?:x|\*|by)\s*(\d{1,3})", ql)]
        areas += [float(x) for x in re.findall(
            r"(\d{2,4})\s*(?:sq\.?\s*(?:ft|feet)|square (?:feet|foot))", ql)]
        if len(areas) >= 2:
            def sweep_for(a: float) -> str:
                for cap, s in ((75, "36-42 inch"), (110, "48 inch"), (170, "52 inch"),
                               (250, "56 inch")):
                    if a <= cap:
                        return s
                return "60 inch or larger, or two fans"
            lines = [f"- {a:g} sq ft: {sweep_for(a)}" for a in areas]
            return out("Sizing them separately:\n\n" + "\n".join(lines)
                       + "\n\nTell me which room to start with and I'll show you "
                         "what we have in that size.", needs_input=True)

        # "what ceiling height do I need for a Fandelier" -- we hold the drop for
        # every fan, so this is answerable arithmetic, not a missing field.
        m_cat = re.search(r"\bfandelier|\bchandelier|\bhugger|low[- ]ceiling|ceiling fan", ql)
        # "Suggest fans for a 250 sq ft bedroom with low ceiling height" is a
        # request for fans, in which the ceiling is a constraint. Answering it
        # with our range of drop heights answers a question nobody asked.
        _browse_req = (BROWSE_CUE.search(ql)
                       and (q.room_sqft or q.room or q.category or q.colour))
        if m_cat and not _browse_req and re.search(
                r"ceiling height|height (?:required|needed)|how (?:high|tall)|"
                r"what height|minimum height", ql):
            cat = ("hugger" if re.search(r"hugger|low[- ]ceiling", ql)
                   else "fandelier" if re.search(r"fandelier|chandelier", ql) else "ceiling")
            drops = [int(x.group(1)) for r in self.catalog.rows
                     if cat in r["categories"]
                     for x in [re.search(r"(\d{3,4})", str(r.get("height") or ""))] if x]
            if drops:
                lo, hi = min(drops), max(drops)
                need = round((2134 + hi) / 304.8, 1)   # 7 ft clearance under the blades
                return out(
                    f"Our {cat} fans drop between {lo} mm and {hi} mm "
                    f"({lo / 25.4:.0f}-{hi / 25.4:.0f} inches) below the ceiling. "
                    f"Keeping the blades at the standard 7 ft above the floor, the "
                    f"deepest one needs about {need:g} ft of ceiling; the shallowest "
                    f"works at {(2134 + lo) / 304.8:.1f} ft. Tell me which model and "
                    f"I'll give you its exact drop.", needs_input=True)

        # "how do retractable blades work" is asking for the mechanism, not for
        # a list of every retractable fan we sell.
        if re.search(r"(how|what|why)\b.{0,30}retractab", ql) and not re.search(
                r"\bshow\b|\blist\b|which fans|what fans", ql):
            n = sum(1 for r in self.catalog.rows if "retractable" in r["extras"])
            return out(
                "The blades sit folded inside the body while the fan is off, so it "
                "reads as a light fitting rather than a fan. When you switch it on "
                "the motor spins up and the blades swing out under centrifugal force; "
                "switch it off and they fold back in as it slows. There is no separate "
                "motor for the blades and nothing to operate by hand. "
                f"{n} of our fans are built this way.")

        # CFM vs RPM -- a real buying concept, worth explaining even though we
        # hold no RPM figure.
        if re.search(r"\bcfm\b.{0,40}\brpm\b|\brpm\b.{0,40}\bcfm\b|"
                     r"\brpm\b.{0,40}(?:airflow|air ?flow|air delivery|cooling|"
                     r"better|more air)|"
                     r"(?:higher|faster|more)\s+rpm\b|"
                     r"\bcfm\b.{0,30}(?:affect|mean|matter|important|tell)", ql):
            return out(
                "CFM is the air the fan actually moves; RPM is only how fast it spins. "
                "Blade pitch, span and profile change how much air a turn shifts, so a "
                "wide, well-pitched fan at low RPM often outperforms a small fan spinning "
                "much faster -- and does it more quietly. CFM is the figure to compare, "
                "and we list it for every fan.")

        if q.intent == "not_product":
            _log_miss(question, q)
            return out(out_of_scope_reply(q.out_of_scope_topic), needs_human=True,
                       suggestions=_FALLBACK_CHIPS)

        # The model sometimes labels an attribute we DO hold as missing
        # ("wattage"). If the question is answerable, treat it as a normal one.
        if q.intent == "unsupported_attribute":
            asked_now = _asked_attribute(question, self.catalog.colour_words,
                                       self.catalog.model_words)
            topic_is_real = any(re.search(p, _fix_typos(question.lower()))
                                for p in UNSUPPORTED_TOPICS)
            if asked_now and not topic_is_real:
                q.intent = "search"
                q.unsupported_attribute = None
                if not q.product_name:
                    raw = re.findall(r"[a-z0-9']{3,}",
                                     _fix_typos(question.lower()))
                    word, found = best_name_match(
                        self.catalog.rows,
                        [w for w in raw if w not in NAME_STOPWORDS],
                        min_score=48, raw_words=raw,
                        strong_words=[w for w in raw if w not in NAME_STOPWORDS])
                    if found:
                        q.product_name = word

        if q.intent == "unsupported_attribute":
            # A model will happily name the customer's own typo as the missing
            # attribute ("I don't have romate recorded"). Only say that about a
            # topic we have actually decided we do not hold.
            attr = (q.unsupported_attribute or "").strip().lower()
            asked = _fix_typos(question.lower())
            matched = [label for p, label in UNSUPPORTED_TOPICS.items()
                       if re.search(p, asked)]
            known = bool(matched)
            if matched:
                # several can apply: "CFM and decibel rating for your top seller"
                q.unsupported_attribute = " or ".join(dict.fromkeys(matched))
            if not known and attr and attr not in question.lower():
                q.unsupported_attribute = None
                attr = ""
            if not known and not attr:
                _log_miss(question, q)
                return out(CLARIFY, needs_input=True, suggestions=_FALLBACK_CHIPS)
            _log_miss(question, q)
            attr = q.unsupported_attribute or "that"
            # A field we do not record is not the same as a question we cannot
            # answer. Decibels, weight, IP rating, canopy pitch: the catalogue
            # is silent, fan engineering is not, and saying only "not recorded"
            # reads as not knowing our own product.
            note = physics_notes.note_for(question)
            if note:
                # Warranty, servicing and load ratings end with a person
                # whatever the engineering says, so keep the contact details.
                if physics_notes.needs_human(question):
                    return out(note + _contact_block(question), needs_human=True)
                return out(note)
            return out(
                f"I don't have {attr} recorded for our fans, so I can't answer that "
                f"one -- and that doesn't mean the answer is no."
                f"{_contact_block(question)}\n\n"
                f"I can search by room, light, remote, pull chain, motor, "
                f"size, colour and price.",
                needs_human=True,
            )

        # Smaller models sometimes fill product_name with a generic word.
        # "fans" is not a model name.
        if q.product_name and re.fullmatch(
            r"(ceiling |exhaust |wall )?fans?|products?|models?|all", q.product_name.strip().lower()
        ):
            q.product_name = None

        # "Tell me about Salsa" -- answer about that one fan.
        if q.product_name:
            # same threshold the parser used, or a name it resolved is lost here
            matches = find_by_name(self.catalog.rows, q.product_name, min_score=48)
            other_filters = any(
                getattr(q, k, None) is not None for k in FILTER_FIELDS
            )
            if not matches and not other_filters:
                _log_miss(question, q)
                return out(
                    f"I couldn't find a fan called \"{q.product_name}\". "
                    "Check the spelling, or tell me what you need and I'll suggest something."
                )
            if not matches:
                # A bad name guess must not throw away usable filters.
                q.product_name = None
            # "vienna 48" -- a size named in the question picks the model
            if len(matches) > 1:
                sizes = re.findall(r"\b(\d{2,4})\b", question)
                narrowed = [m for m in matches
                            if any(s in (m.get("sweeps") or "") for s in sizes)]
                if len(narrowed) == 1:
                    matches = narrowed

            # "cliff wall mount" -- only words that DISTINGUISH the candidates
            # help. "mount" is in both Cliff titles; "wall" is in one.
            if len(matches) > 1:
                qwords = [w for w in re.findall(r"[a-z]{2,}", question.lower())
                          if w not in FILLER]
                discriminating = [
                    w for w in qwords
                    if sum(1 for m in matches if w in m["title"].lower()) == 1
                ]
                narrowed = [m for m in matches
                            if any(w in m["title"].lower() for w in discriminating)]
                if len(narrowed) == 1:
                    matches = narrowed

            # Still ambiguous, but they asked something specific? Answer it for
            # each model rather than making them choose first.
            if len(matches) > 1:
                attr = _asked_attribute(question, self.catalog.colour_words,
                                       self.catalog.model_words)
                if attr:
                    lines = []
                    for m in matches[:4]:
                        a = _attribute_reply(m, attr, question,
                                             self.catalog.colour_words)
                        if a:
                            # short names collide ("Cliff" twice) -- lead with
                            # the full title so the two are distinguishable
                            short = short_name(m["title"])
                            a = a.replace(short, m["title"], 1) if a.startswith(short) else a
                            lines.append("- " + a)
                    if lines:
                        return out("\n".join(lines), [], 0)

            if matches and len(matches) > 1:
                names = ", ".join(m["title"] for m in matches[:5])
                return out(
                    f"I found {len(matches)} models matching \"{q.product_name}\": {names}. "
                    "Which one did you mean?",
                    [card(m) for m in matches], len(matches),
                )
            if matches:
                row = matches[0]
                # ROUTING RULE 1 + 4: a specific question is answered in prose,
                # with no card. The spec sheet is for "show me X" / "tell me
                # about X", not for every mention of a fan by name.
                fit = _room_fit(self, question, row, q.room)
                if fit:
                    return out(fit, [], 0, answered_about=row["title"])
                special = _what_makes_special(self, question, row)
                if special:
                    return out(special, [], 0, answered_about=row["title"])
                # "features of salsa" -- the brief AND the card, in that order.
                brief = _feature_summary(self, question, row)
                if brief:
                    return out(brief, [detail(row)], 1, detail=True)

                lead = None
                attr = _asked_attribute(question, self.catalog.colour_words,
                                       self.catalog.model_words)
                if q.ceiling_ft and not attr:
                    lead = _fits_ceiling(row, q.ceiling_ft)
                else:
                    if attr:
                        # if other products share this short name, say which one
                        short = short_name(row["title"]).lower()
                        shared = sum(1 for x in self.catalog.rows
                                     if short_name(x["title"]).lower() == short) > 1
                        lead = _attribute_reply(row, attr, question,
                                                self.catalog.colour_words,
                                                full_name=shared)
                        # Answer the whole question, not the first half of it.
                        if lead:
                            for other in _asked_attributes(
                                    question, self.catalog.colour_words,
                                    self.catalog.model_words):
                                if other == attr:
                                    continue
                                more = _attribute_reply(row, other, question,
                                                        self.catalog.colour_words,
                                                        full_name=shared)
                                if more and more not in lead:
                                    lead += " " + more
                # A pointed question gets a pointed answer. The full sheet is
                # only for "show me X" / "tell me about X" / "X details".
                if lead and not WANTS_FULL.search(question.lower()):
                    return out(lead, [], 0, answered_about=row["title"])
                # A named fan plus a question we could not pin to one field is
                # still a question, not a request for the sheet.
                if attr and not WANTS_FULL.search(question.lower()):
                    pass
                # We understood the question but hold no value for this model.
                if attr and not lead and not WANTS_FULL.search(question.lower()):
                    label = {"power": "the wattage", "airflow": "the airflow",
                             "height": "the drop height", "motor": "motor details",
                             "colour": "the finishes", "sizes": "the sizes",
                             "blades": "the blade count"}.get(attr, attr)
                    return out(
                        f"I don't have {label} listed for "
                        f"{short_name(row['title'])}."
                        f"{_contact_block(question)}",
                        [], 0, needs_human=True)
                # The card IS the spec sheet -- printing the whole thing above
                # it said everything twice. But a bare model name deserves one
                # line of orientation, so the answer never arrives as a card
                # with no words at all.
                return out(lead or _model_intro(row), [detail(row)], 1,
                           detail=True)

        f = q.model_dump(exclude={"intent", "unsupported_attribute", "product_name",
                                  "want_all", "ceiling_ft", "room_sqft"},
                         exclude_none=True)
        # A ceiling height or room size is a real question even with no filter
        # attached -- the sizing guidance is the answer.
        has_filters = (any(f.get(k) is not None for k in FILTER_FIELDS)
                       or q.ceiling_ft is not None or q.room_sqft is not None)
        # "show me the cheapest" names no filter but is still a real request:
        # the whole range, in the order they asked for.
        if not has_filters and q.sort != "newest" and q.intent == "search":
            q.intent = "browse_all"
        # The parser's "newest" means "no order stated". Lists then read A to
        # Z -- newest first looked like no order at all. New arrivals, and
        # anyone asking for the latest, still get newest first.
        if (q.sort == "newest" and not q.is_new
                and not re.search(r"\b(?:new|newest|latest|recent(?:ly)?|"
                                  r"arrivals?|launch(?:ed|es)?)\b",
                                  question.lower())):
            q.sort = f["sort"] = "name"
        if q.want_all:
            limit = ALL_LIMIT

        # A vague or misunderstood question is not a request for the catalogue.
        if q.intent == "search" and not has_filters:
            _log_miss(question, q)
            # "pet fans", "dog fans", "car fans" -- they named a kind of fan we
            # do not have. Answer that plainly instead of asking them to rephrase.
            m = re.search(r"\b([a-z]+)[- ]fans?\b", _fix_typos(question.lower()))
            wanted = m.group(1) if m else None
            # "high-speed fans" describes a fan we DO sell; only a genuine
            # kind we don't stock ("pet fans", "table fans") belongs here.
            if (wanted and wanted not in NAME_STOPWORDS and wanted not in FILLER
                    and wanted not in FAN_DESCRIPTORS and len(wanted) > 2):
                have = sorted({c for r in self.catalog.rows for c in r["categories"]})
                return out(
                    f"We don't have {wanted} fans. What we do stock: "
                    + ", ".join(have)
                    + ". Tell me the room, or a budget, and I'll find the right one.",
                    needs_input=True,
                )
            return out(CLARIFY, needs_input=True, suggestions=_FALLBACK_CHIPS)

        # Check for a value nothing could satisfy BEFORE searching, so an
        # impossible constraint never reaches the relaxation ladder and comes
        # back looking like a result set.
        impossible = _impossible(q, self.catalog)
        if impossible:
            return out(impossible, [], 0, suggestions=_FALLBACK_CHIPS)

        try:
            rows, total = self.catalog.search(limit=limit, **f)
        except Exception:
            logging.exception("catalogue search failed with %r", f)
            # Drop whatever the parser produced and answer from the room alone,
            # which is the part the customer actually stated.
            safe = {k: v for k, v in f.items()
                    if k in ("room", "category") and v is not None}
            try:
                rows, total = self.catalog.search(limit=limit, **safe)
            except Exception:
                rows, total = [], 0
        note, relax_note = _sizing_note(q), ""

        if q.intent == "browse_all":
            order = {"price_asc": " Starting with the most affordable.",
                     "price_desc": " Starting with the most premium."}.get(q.sort, "")
            reply = (
                f"We have {total} fans in total. Here are {len(rows)} to start.{order} "
                f"Tell me a room or a feature and I'll narrow it down."
            )
        else:
            if total == 0:
                # A zero here is usually a thin tag rather than "we don't sell it"
                # -- "kitchen" is on 4 products, "balcony" on none. So relax one
                # constraint at a time, weakest first, and SAY what was dropped.
                # Price, light, remote and category are the customer's hard
                # requirements and are never relaxed.
                relaxable = [
                    (("room",), "for that room"),
                    (("extra",), "with that feature"),
                    (("colour",), "in that finish"),
                    (("sweep_min_mm", "sweep_max_mm"), "in that exact size"),
                    (("blades", "blades_min"), "with that blade count"),
                ]
                # No fan ships with a pull chain AND a remote in the box, but 12
                # take the remote as an add-on -- that is the real answer, not "none".
                if f.get("remote") == "included":
                    trial = {**f, "remote": "optional"}
                    rows2, total2 = self.catalog.search(limit=limit, **trial)
                    if total2:
                        rows, total, f = rows2, total2, trial
                        q.remote = "optional"
                        relax_note = ("None come with the remote in the box; on these "
                                      "the remote is an optional add-on.")
                dropped, relaxed = [], dict(f)
                for keys, label in ([] if total else relaxable):
                    if not any(k in relaxed for k in keys):
                        continue
                    trial = {k: v for k, v in relaxed.items() if k not in keys}
                    rows2, total2 = self.catalog.search(limit=limit, **trial)
                    relaxed = trial
                    dropped.append(label)
                    for k in keys:
                        setattr(q, k, None)
                    if total2:
                        rows, total = rows2, total2
                        break
                if total and dropped:
                    relax_note = ("Nothing " + " and ".join(dropped)
                                  + ", so here is the closest we have.")
            reply = _describe(q, total)
            # A seasonal request is really a question about how the feature
            # works, so lead with that and then show the fans that have it.
            if total and q.summer_winter and SEASONAL_CUE.search(
                    _fix_typos(question.lower())):
                sw = [r for r in self.catalog.rows if r.get("summer_winter")]
                bldc = sum(1 for r in sw if r.get("is_bldc"))
                reply = (
                    "It's one fan, not two. In summer the blades turn "
                    "anticlockwise and push air down for the wind-chill "
                    "effect; reverse them and they turn clockwise, pulling air "
                    "up through the middle so the warm air trapped at ceiling "
                    "level rolls back down the walls without a draught. "
                    f"{len(sw)} of our fans reverse, {bldc} of them on a BLDC "
                    "motor where the remote does it.\n\n" + reply)
            # A sizing QUESTION is answered in a sentence; a request to SEE
            # fans of that size gets the carousel. Both use the same band, so
            # the advice and the products can never disagree.
            asks_to_see = re.search(
                r"\bshow\b|\blist\b|\bgive\b|\bfind\b|\bwhich fans\b|"
                r"\bwhat fans\b|\brecommend\b|\bsuggest\b|\boptions\b|"
                r"\bdo you have\b|\bavailable\b", question.lower())
            advice_only = (q.ceiling_ft or q.room_sqft) and not any(
                getattr(q, k, None) is not None
                for k in FILTER_FIELDS if k not in ("sweep_min_mm", "sweep_max_mm"))
            # A room size, however it was phrased, gets the sizing line AND the
            # matching fans in one reply -- never one without the other.
            if total and (RECOMMEND_CUE.search(question.lower()) or advice_only
                          or (q.room_sqft
                              and ROOM_SIZE_CUE.search(question.lower()))):
                reply = _recommendation(self, q, rows, total, note)
                note = ""          # the recommendation already carries the advice
            if total == 0:
                only_category = q.category and not any(
                    getattr(q, k, None) is not None
                    for k in FILTER_FIELDS if k != "category"
                )
                if q.room and not q.product_name:
                    small, n_small = self.catalog.search(
                        sweep_max_mm=1100, limit=3)
                    if small:
                        names = _join([short_name(r["title"]) for r in small])
                        return out(
                            "We couldn't find an exact match for that space, "
                            "but these compact models suit small or enclosed "
                            f"rooms: {names}.",
                            [card(r) for r in small], n_small,
                            suggestions=_FALLBACK_CHIPS)
                if only_category:
                    # We know the whole catalogue, so "none" here is a real answer.
                    alts, _ = self.catalog.search(limit=0)
                    have = sorted({c for r in self.catalog.rows for c in r["categories"]})
                    reply = (f"We don't stock {q.category} fans. We do have: "
                             + ", ".join(have) + " fans — which would you like to see?")
                else:
                    reply += " Try dropping one of the filters and I'll widen the search."
            elif total > len(rows) and not RECOMMEND_CUE.search(question.lower()):
                # Only name the ordering when the customer asked for it.
                order = {"price_asc": ", lowest price first",
                         "price_desc": ", highest price first",
                         "sweep_desc": ", largest sweep first",
                         "sweep_asc": ", smallest sweep first",
                         "airflow_desc": ", highest airflow first",
                         "watt_asc": ", lowest power first"}.get(q.sort, "")
                reply += f" Showing {len(rows)}{order}."

        if relax_note:
            reply = reply.rstrip() + " " + relax_note
        # Someone who says the sea air rusts everything has told you the
        # deciding spec. Handing them a list of outdoor fans without saying
        # which blade survives there answers half the question.
        if COASTAL_CUE.search(question.lower()) and total:
            reply = reply.rstrip() + (
                " Near the sea the blade material decides how long it lasts: "
                "ABS does not corrode and does not swell, where a timber blade "
                "swells in the humidity and a steel one pits from the salt. "
                "Look for a damp-rated fan, IP44 or better, and rinse the "
                "housing occasionally.")
        if note:
            reply = note + "\n\n" + reply
        # Ask text-or-cards only HERE, where the answer is nothing but a list
        # of products. Asked any earlier it also caught sizing, seasonal and
        # advice answers, where the words are the answer and the cards are
        # the footnote.
        # A plain list reads "Found 47 fans with a 52-inch sweep." and nothing
        # else. A sizing answer opens "For about 225 sq ft...", a seasonal one
        # "It's one fan, not two...", and a recommendation runs to several
        # lines -- in all of those the words are the answer and the cards are
        # the footnote, so there is nothing to choose between.
        _plain_list = (reply.lstrip().startswith(("Found ", "We have "))
                       and "\n" not in reply.strip())
        if (total > 1 and _plain_list and not note and not skip_layout
                and not _pref and not _stated and not _refining
                and _wants_list(question)):
            return out("How would you like to view the results?",
                       needs_input=True,
                       suggestions=[LIST_CHOICE, CARD_CHOICE],
                       carry={"_pending_list": question})
        carry = {k: v for k, v in f.items() if v is not None} if total else None
        cards = [card(r) for r in rows]
        _mark_matching_sweep(cards, q.sweep_min_mm, q.sweep_max_mm)
        return out(reply, cards, total, carry=carry,
                   suggestions=_suggestions(self, q, f, total))
