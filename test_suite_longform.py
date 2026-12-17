"""Benchmark the long-form pipeline: decomposition, slots, and grounding.

Three things are checked per paragraph:

  sub-intent recall   did it find every question inside the question
  slot accuracy       did each slot come out with the right value
  grounding           does the retrieved context actually satisfy the
                      constraints -- no fan over budget, none in an excluded
                      material, none outside the sweep band

The third is the one that matters. A pipeline can decompose perfectly and
still hand the model a fan the customer ruled out, and the model will then
recommend it.

    python test_suite_longform.py
    python test_suite_longform.py --limit 100 --verbose
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

from catalog import Catalog
from intent_decomposer import decompose
from local_rag_retriever import HybridRetriever

BANK = Path(__file__).parent / "data" / "question_bank.json"

# Slots whose value must match exactly, and those where presence is enough.
EXACT = ("room_sqft", "ceiling_ft", "max_price", "min_price")
PRESENT = ("sloped_ceiling", "damp_location", "false_ceiling", "structural",
           "asks_downrod")
LISTS = ("motor_types", "features", "excluded_materials", "excluded_finishes",
         "model_names")


def check_grounding(ctx, slots) -> list[str]:
    """Constraints the retrieved records violate. Empty is the pass."""
    bad = []
    budget = slots.get("max_price")
    floor = slots.get("min_price")
    for rec in ctx.records:
        price = rec["price"]
        lo = price[0] if isinstance(price, list) else price
        hi = price[-1] if isinstance(price, list) else price
        if budget and lo > budget:
            bad.append(f"{rec['name']} starts at Rs{lo} over budget Rs{int(budget)}")
        if floor and hi < floor:
            bad.append(f"{rec['name']} tops out at Rs{hi} under floor Rs{int(floor)}")
        for mat in slots.get("excluded_materials", []):
            if mat.lower() in str(rec.get("blade_material", "")).lower():
                bad.append(f"{rec['name']} has {mat} blades, which was excluded")
        for fin in slots.get("excluded_finishes", []):
            head = fin.split()[-1]
            if head and head in str(rec.get("finish", "")).lower():
                bad.append(f"{rec['name']} is finished in {fin}, which was excluded")
        want_motor = slots.get("motor_types")
        if want_motor and rec["motor"] not in want_motor:
            bad.append(f"{rec['name']} is {rec['motor']}, wanted {want_motor}")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    rows = [r for r in json.loads(BANK.read_text())
            if r.get("category") == "7_long_form"]
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        print("no long-form cases in the bank -- run dataset_generator.py first")
        return 2

    print(f"long-form benchmark: {len(rows)} paragraphs\n")
    retr = HybridRetriever(Catalog())
    retr.retrieve("warm up")

    stat = defaultdict(int)
    ms: list[float] = []
    missed_intents = defaultdict(int)
    slot_misses = defaultdict(int)
    grounding_failures = []

    for i, row in enumerate(rows, 1):
        q = row["user_query"]
        want_slots = row["expected_structured_output"]
        want_subs = set(row.get("sub_intents") or [])

        t = time.perf_counter()
        d = decompose(q)
        ctx = retr.retrieve(q, d=d)
        ms.append((time.perf_counter() - t) * 1000)
        got_subs = set(d.kinds)
        got = d.slots()

        stat["n"] += 1
        for s in want_subs:
            stat["sub_total"] += 1
            if s in got_subs:
                stat["sub_found"] += 1
            else:
                missed_intents[s] += 1

        for key, want in want_slots.items():
            stat["slot_total"] += 1
            have = got.get(key)
            ok = False
            if key in EXACT:
                ok = have is not None and abs(float(have) - float(want)) < 0.51
            elif key in PRESENT:
                ok = bool(have) == bool(want)
            elif key in LISTS:
                wl = {str(x).lower() for x in (want if isinstance(want, list) else [want])}
                hl = {str(x).lower() for x in (have or [])}
                ok = bool(wl & hl) if wl else True
            else:
                ok = have is not None
            if ok:
                stat["slot_ok"] += 1
            else:
                slot_misses[key] += 1

        violations = check_grounding(ctx, want_slots)
        stat["ground_total"] += 1
        if violations:
            grounding_failures.append((q, violations))
        else:
            stat["ground_ok"] += 1

        if i % 100 == 0:
            print(f"  {i}/{len(rows)}...", flush=True)

    sub_recall = 100 * stat["sub_found"] / max(stat["sub_total"], 1)
    slot_acc = 100 * stat["slot_ok"] / max(stat["slot_total"], 1)
    ground = 100 * stat["ground_ok"] / max(stat["ground_total"], 1)
    srt = sorted(ms)

    print("\n" + "=" * 66)
    print(f"paragraphs            {stat['n']}")
    print(f"sub-intent recall     {sub_recall:6.1f}%  "
          f"({stat['sub_found']}/{stat['sub_total']})")
    print(f"slot accuracy         {slot_acc:6.1f}%  "
          f"({stat['slot_ok']}/{stat['slot_total']})")
    print(f"grounding clean       {ground:6.1f}%  "
          f"({stat['ground_ok']}/{stat['ground_total']})")
    print(f"latency               p50 {statistics.median(srt):.0f} ms   "
          f"p95 {srt[int(len(srt) * 0.95)]:.0f} ms")
    print("=" * 66)

    if missed_intents:
        print("\nsub-intents missed:")
        for k, v in sorted(missed_intents.items(), key=lambda x: -x[1]):
            print(f"  {k:18s} {v}")
    if slot_misses:
        print("\nslots missed:")
        for k, v in sorted(slot_misses.items(), key=lambda x: -x[1]):
            print(f"  {k:22s} {v}")
    if grounding_failures:
        print(f"\nGROUNDING FAILURES: {len(grounding_failures)} paragraphs were "
              f"handed a fan they had ruled out")
        for q, vs in grounding_failures[:8]:
            print(f"  {q[:70]}...")
            for v in vs[:2]:
                print(f"      {v}")
    else:
        print("\nno retrieved fan violated a stated constraint")

    if args.verbose and grounding_failures:
        print(f"\nall {len(grounding_failures)} grounding failures listed above "
              f"(first 8 shown)")

    return 0 if not grounding_failures else 1


if __name__ == "__main__":
    sys.exit(main())
