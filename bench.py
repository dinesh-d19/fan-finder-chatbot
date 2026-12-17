"""Measure whether a backend is actually good enough for customers.

Runs real customer phrasings through the configured backend and checks both
the latency and whether the filter it produced was right.

    ACME_BOT_BACKEND=ollama ACME_BOT_MODEL=qwen2.5:3b .venv/bin/python bench.py
"""

from __future__ import annotations

import statistics
import time

from bot import KIND, MODEL, Bot
from catalog import Catalog

# (question, expected subset of the filter). None = expect that intent.
CASES = [
    ("fans with pullchain",              {"has_pullchain": True}),
    ("fans with pullcahin",              {"has_pullchain": True}),          # typo
    ("fans without light",               {"light": "none"}),
    ("fans for bedroom under 20000",     {"room": "bedroom", "price_max": 20000}),
    ("any new fans arrived",             {"is_new": True}),
    ("BLDC fans for living room",        {"room": "living", "is_bldc": True}),
    ("3 blade fans",                     {"blades": 3}),
    ("52 inch fans",                     {"sweep_min_mm": 1291}),
    ("show me black fans",               {"colour": "black"}),
    ("tell me about Salsa",              {"product_name": "Salsa"}),
    ("what is the warranty period",      {"intent": "unsupported_attribute"}),
    ("how quiet is it in decibels",      {"intent": "unsupported_attribute"}),
    ("hello",                            {"intent": "greeting"}),
    ("do you deliver to Pune",           {"intent": "not_product"}),
    ("fans between 20000 and 40000",     {"price_min": 20000, "price_max": 40000}),
]


def check(got: dict, want: dict) -> tuple[bool, str]:
    for k, v in want.items():
        actual = got.get(k)
        if k == "product_name":
            if not actual or v.lower() not in str(actual).lower():
                return False, f"{k}={actual!r} (wanted ~{v!r})"
        elif k == "sweep_min_mm":
            if actual is None or abs(actual - v) > 60:
                return False, f"{k}={actual!r} (wanted ~{v})"
        elif actual != v:
            return False, f"{k}={actual!r} (wanted {v!r})"
    return True, ""


def main() -> None:
    bot = Bot(Catalog())
    print(f"backend={KIND}  model={MODEL or '(default)'}\n")
    times, passed, failures = [], 0, []

    for q, want in CASES:
        t0 = time.perf_counter()
        try:
            parsed = bot.parse(q)
            parsed.intent = parsed.intent or __import__("bot")._infer_intent(parsed)
            got = parsed.model_dump(exclude_none=True)
            err = None
        except Exception as e:
            got, err = {}, f"{type(e).__name__}: {e}"
        dt = time.perf_counter() - t0
        times.append(dt)

        if err:
            ok, why = False, err
        else:
            ok, why = check(got, want)
        passed += ok
        if not ok:
            failures.append((q, why))
        print(f"  {'PASS' if ok else 'FAIL'}  {dt:5.2f}s  {q:32s} {why}")

    print(f"\n{passed}/{len(CASES)} correct")
    print(f"latency  median {statistics.median(times):.2f}s   "
          f"mean {statistics.mean(times):.2f}s   max {max(times):.2f}s")

    med = statistics.median(times)
    if med > 4:
        print("\nToo slow for a live chat widget -- customers expect a couple of "
              "seconds. Try a smaller model (qwen2.5:1.5b) or a hosted backend.")
    elif passed < len(CASES) * 0.8:
        print("\nAccuracy is too low to put in front of customers. Try a larger "
              "model, or Claude/Groq for the parse step.")
    else:
        print("\nGood enough to put in front of customers.")


if __name__ == "__main__":
    main()
