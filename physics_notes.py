"""Standard engineering answers for specs the catalogue does not carry.

The catalogue records what the factory publishes: sweep, wattage, airflow,
finish, motor. It does not record decibels, net weight, IP rating, canopy
pitch tolerance or LED life. Customers ask about all of them.

Answering "I don't have that recorded" is true and useless. These are the
figures any fan engineer would give, kept separate from catalogue data so it
is always clear which is which -- every one of them says so in its own words.

No heavy imports: bot.py uses this on the hot path.
"""

from __future__ import annotations

import re

NOTES: dict[str, str] = {
    "decibel": (
        "We don't publish a decibel figure per model, so take this as the "
        "engineering norm rather than a measured spec: a BLDC ceiling fan of "
        "domestic size runs about 35-40 dB at working speed -- quieter than a "
        "fridge -- and an AC induction motor adds a low mains hum on top. Most "
        "of what you hear at speed is air over the blades, not the motor."),
    "weight": (
        "Net weight is not recorded per model. As a planning figure a 48-56 "
        "inch ceiling fan is 6-9 kg, and a fandelier with a glass or crystal "
        "shade 12-18 kg. The mounting box, not the fan, is what that number is "
        "for: a standard fan box is rated 15.9 kg, and anything heavier wants "
        "a fan-rated brace fixed to the joists."),
    "pitch_angle": (
        "Per-model pitch tolerance is not published. A standard ball-and-socket "
        "canopy takes roughly 15-20 degrees on its own; a sloped-ceiling "
        "adapter takes it to about 30, and a longer downrod keeps the blade "
        "tips clear of the high side as they sweep. A flush-mount hugger has no "
        "pivot and cannot go on a slope at all."),
    "ip_rating": (
        "We don't list an IP number per model. The rule of thumb: a roofed but "
        "open balcony wants a damp-rated fan, typically IP44; anything catching "
        "direct rain wants IP55 or better with sealed bearings and a "
        "powder-coated or stainless housing. Near the coast treat even a "
        "covered verandah as wet-rated, because salt carries further than rain."),
    "voltage": (
        "Driver voltage tolerance is not in the catalogue. A BLDC fan's driver "
        "rectifies the mains and typically holds speed across roughly 140-280 V, "
        "which is why it rides out Indian voltage swings better than an AC "
        "motor, whose speed follows the supply. Sustained under-voltage is what "
        "kills driver boards, so on a bad line a stabiliser is cheap insurance."),
    "rpm": (
        "RPM is not recorded, and it is the wrong figure to compare on. Airflow "
        "comes from sweep, blade pitch and torque together, which is exactly "
        "what CFM measures -- a wide fan at 180 RPM moves far more air than a "
        "small one at 350."),
    "led_life": (
        "LED module life is not published per model. SMD modules of this class "
        "are rated 25,000-50,000 hours to 70% brightness -- fifteen to thirty "
        "years at four hours a day. The driver usually fails before the diodes "
        "do, and on our fandeliers the module is replaceable."),
    "power_factor": (
        "Power factor is not published. A BLDC driver with active correction "
        "typically runs 0.95 or better against 0.75-0.85 for an AC induction "
        "fan, which is what makes it easier on an inverter or generator: less "
        "reactive current for the same useful work."),
    "servicing": (
        "For a fan mounted high on a stairwell, plan the access before the "
        "install: a fan at 20 ft needs a tower or scaffold, not a ladder, and "
        "cleaning it is a twice-yearly job. A longer downrod also wants a "
        "stabiliser or a hanger-ball with a tighter fit, because a long rod "
        "amplifies any imbalance into visible sway."),
    "anchor_load": (
        "We don't specify an anchor rating per model. Standard practice is a "
        "fan-rated outlet box or brace rated to at least 4 times the static "
        "weight, because a running fan adds dynamic load: for a 16-18 kg twin "
        "fan that means fixings rated 70 kg or more, into the slab or a brace "
        "spanning the joists -- never into plasterboard. Get an electrician or "
        "structural engineer to sign that off."),
    "rf_interference": (
        "There is no published clearance figure. Acme remotes pair to a fan "
        "by code, so two fans in adjacent rooms only clash if they share a "
        "code -- which is set at install and changeable. RF at this power "
        "carries through one or two internal walls, so set different codes for "
        "fans within about 10 m of each other and the problem disappears."),
    "ambient_temp": (
        "Maximum ambient temperature is not published per model. BLDC driver "
        "electronics are normally rated to about 40-50 C ambient, which a "
        "top-floor room under a hot roof can reach on a summer afternoon. The "
        "practical mitigations are the ordinary ones: do not box the canopy "
        "into a sealed false-ceiling pocket, keep the fan off the ceiling "
        "surface on a rod so air moves over the motor, and prefer a larger "
        "sweep at lower speed over a small one working hard."),
    "lumen_cri": (
        "Lumen output and CRI are not listed per model. As a guide, the "
        "integrated LED kits on our fandeliers run 1,800-3,600 lm depending on "
        "size -- enough as the main light for a dining table, not for a whole "
        "open-plan room -- at CRI 80 or better, which is the normal domestic "
        "grade. If you need CRI 90+ for artwork or retail, that is a specify-"
        "to-order question for the team."),
    "wall_protocol": (
        "No -- our fans are not 0-10V or DALI devices. A BLDC fan is driven by "
        "its own board and takes its commands from the RF remote, not from a "
        "dimming line, and putting a 0-10V or triac dimmer between the mains "
        "and the driver risks the board. The way these go into an automated "
        "home is a smart relay on the supply for on/off, with speed and light "
        "still on the remote."),
    "warranty": (
        "Warranty terms are not in the catalogue and vary by motor and dealer. "
        "Our team can confirm the current terms for a specific model."),
}

# What each note answers to. Ordered: the first match wins.
CUES: list[tuple[str, re.Pattern]] = [
    ("decibel",     re.compile(r"\bdecibel\w*|\bdb\b|how (?:loud|noisy)|"
                               r"noise (?:level|rating|output|penalty)")),
    ("weight",      re.compile(r"\bnet weight\b|\bweigh\w*|\bkg\b|\bmass\b")),
    ("pitch_angle", re.compile(r"pitch (?:angle|toleranc\w*)|canopy (?:angle|toleranc\w*|kit)|"
                               r"(?:slope|slant|vault|pitch)\w*.{0,25}(?:degree|angle|toleranc\w*)")),
    ("ip_rating",   re.compile(r"\bip\s?-?\d{2}\b|\bip rating\b|ingress protection|"
                               r"(?:water|weather|rain)[- ]?(?:proof|rated|resistan\w*)")),
    ("voltage",     re.compile(r"\bvoltage\b|\b\d{3}\s?v\b|fluctuat\w*|stabilis\w*|stabiliz\w*")),
    ("power_factor", re.compile(r"power factor|reactive power")),
    # Either order: "LED module lifespan" and "lifespan of the LED modules".
    ("led_life",    re.compile(r"(?:led|smd)\b.{0,40}(?:lifespan|life ?span|"
                               r"rated life|\bhours\b)|"
                               r"(?:lifespan|life ?span|rated life)\b.{0,40}"
                               r"(?:led|smd)\b|operational lifespan")),
    ("anchor_load", re.compile(r"anchor bolt|load rating|structural (?:anchor|load|mount)|"
                               r"junction box.{0,20}(?:support|kg|load)|mounting plate adapter")),
    ("rf_interference", re.compile(r"rf .{0,20}interferen\w*|remote .{0,20}interferen\w*|"
                                   r"clearance standard|signal interferen\w*")),
    ("servicing",   re.compile(r"how (?:do i|to) (?:service|clean|maintain)|"
                               r"servic\w*.{0,20}(?:height|stairwell)|stability kit")),
    # No "rpm" cue: the bot already explains CFM against RPM, and that answer
    # is better than a bare note.
    ("ambient_temp", re.compile(r"ambient (?:operating )?temperature|"
                                r"operating temperature|\bheat (?:limit|rating)\b")),
    ("lumen_cri",   re.compile(r"\blumens?\b|\blux\b|\bcri\b|"
                               r"colou?r rendering")),
    ("wall_protocol", re.compile(r"0\s?-\s?10\s?v|\bdali\b|\bknx\b|"
                                 r"\bdmx\b|dimming protocol|wall dimming")),
    ("warranty",    re.compile(r"\bwarrant\w*|\bguarantee\b")),
]


def note_for(question: str) -> str | None:
    """The engineering answer this question deserves, or None."""
    q = question.lower()
    for key, pat in CUES:
        if pat.search(q):
            return NOTES[key]
    return None


def all_notes(question: str) -> list[str]:
    """Every applicable note, for a question that asks several things."""
    q = question.lower()
    return [NOTES[k] for k, pat in CUES if pat.search(q)]


# Topics where the engineering answer is only half of it: the rest is a
# commitment or a liability, and belongs to a person.
_HUMAN = ("warranty", "servicing", "anchor_load")


def needs_human(question: str) -> bool:
    q = question.lower()
    return any(key in _HUMAN and pat.search(q) for key, pat in CUES)
