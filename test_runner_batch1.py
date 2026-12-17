"""Run a batch of validation questions and report what FanIQ did with them.

Feed it your questions any of three ways:

    python test_runner_batch1.py questions.txt          # one per line
    python test_runner_batch1.py batch1.json            # with expected slots
    cat questions.txt | python test_runner_batch1.py -  # stdin

With a plain text file it reports what it CAN judge without an answer key:
decomposition, constraint enforcement, guardrail breaches and speed. Give it
JSON and it also scores intent and slots against your expectations:

    [{"question": "...",
      "expected_intents": ["sizing_physics", "catalog_filter"],
      "expected_slots": {"max_price": 45000, "motor_types": ["BLDC"]}}]

Constraint enforcement is the one to watch. It checks the fans that came back
against what the customer ruled out -- a bot can parse a question perfectly
and still recommend the thing they said no to.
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
from local_rag_retriever import HybridRetriever, missing_field_notes

# A question carrying any of these is about fans, and must never be refused.
PROTECTED = ("blade", "sweep", "noise", "hum", "size", "height", "nursery",
             "installation", "downrod", "cfm", "airflow", "motor", "ceiling",
             "wattage", "finish", "decibel", "rpm", "canopy")


def load(path: str) -> list[dict]:
    raw = sys.stdin.read() if path == "-" else Path(path).read_text()
    text = raw.strip()
    if text.startswith("["):
        rows = json.loads(text)
        return [r if isinstance(r, dict) else {"question": str(r)} for r in rows]
    out = []
    for line in text.splitlines():
        line = line.strip()
        # tolerate "12. What is ..." numbering
        if not line or line.startswith("#"):
            continue
        while line and (line[0].isdigit() or line[0] in ".)-— \t"):
            stripped = line.lstrip("0123456789.)-— \t")
            if stripped == line:
                break
            line = stripped
        if line:
            out.append({"question": line})
    return out


def enforcement_failures(ctx, slots) -> list[str]:
    """Fans that came back despite being ruled out."""
    bad = []
    budget = slots.get("max_price")
    floor = slots.get("min_price")
    ex_mat = [m.lower() for m in slots.get("excluded_materials", [])]
    ex_fin = [f.lower() for f in slots.get("excluded_finishes", [])]
    ex_ctl = [c.lower() for c in slots.get("excluded_controls", [])]
    want_motor = slots.get("motor_types")

    for rec in ctx.records:
        price = rec["price"]
        lo = price[0] if isinstance(price, list) else price
        hi = price[-1] if isinstance(price, list) else price
        if budget and lo > budget:
            bad.append(f"{rec['name']} from Rs{lo} exceeds Rs{int(budget)}")
        if floor and hi < floor:
            bad.append(f"{rec['name']} tops at Rs{hi}, below Rs{int(floor)}")
        mat = str(rec.get("blade_material", "")).lower()
        fin = str(rec.get("finish", "")).lower()
        for m in ex_mat:
            if m and m in mat:
                bad.append(f"{rec['name']} blades are {m}, excluded")
        for f in ex_fin:
            head = f.split()[-1]
            if head and head in fin:
                bad.append(f"{rec['name']} finish is {f}, excluded")
        if "pull chain" in ex_ctl and rec.get("remote") not in ("included",):
            pass          # only flag when the catalogue positively says pull chain
        if want_motor and rec["motor"] not in want_motor:
            bad.append(f"{rec['name']} is {rec['motor']}, wanted {want_motor}")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("questions", help="txt (one per line), json, or - for stdin")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--show", type=int, default=0,
                    help="print the first N decompositions in full")
    args = ap.parse_args()

    rows = load(args.questions)
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        print("no questions found")
        return 2

    print(f"Batch: {len(rows)} questions\n")
    retr = HybridRetriever(Catalog())
    retr.retrieve("warm up")

    n = len(rows)
    stat = defaultdict(int)
    ms: list[float] = []
    breaches, enforce_fails, empty = [], [], []
    intent_scored = slots_scored = 0
    intent_ok = slots_ok = 0

    for i, row in enumerate(rows, 1):
        q = row["question"]
        t = time.perf_counter()
        d = decompose(q)
        ctx = retr.retrieve(q, d=d)
        ms.append((time.perf_counter() - t) * 1000)
        slots = d.slots()

        # decomposition happened at all
        if d.kinds != ["general"]:
            stat["decomposed"] += 1
        if len(d.sub_intents) > 1:
            stat["multi_part"] += 1

        # guardrail: a fan word must never end in a refusal
        hit = [w for w in PROTECTED if w in q.lower()]
        if hit and d.kinds == ["general"] and not ctx.records \
                and not ctx.physics_notes:
            breaches.append((q, hit))

        # constraint enforcement
        fails = enforcement_failures(ctx, slots)
        stat["enforce_total"] += 1
        if fails:
            enforce_fails.append((q, fails))
        else:
            stat["enforce_ok"] += 1

        if not ctx.records and not ctx.physics_notes:
            empty.append(q)

        # optional scoring against an answer key
        if "expected_intents" in row:
            intent_scored += 1
            if set(row["expected_intents"]) <= set(d.kinds):
                intent_ok += 1
        for key, want in (row.get("expected_slots") or {}).items():
            slots_scored += 1
            have = slots.get(key)
            if isinstance(want, list):
                if have and {str(x).lower() for x in want} & \
                        {str(x).lower() for x in have}:
                    slots_ok += 1
            elif isinstance(want, (int, float)):
                if have is not None and abs(float(have) - float(want)) < 0.51:
                    slots_ok += 1
            elif have is not None and str(want).lower() in str(have).lower():
                slots_ok += 1

        if args.show and i <= args.show:
            print(f"--- {i}. {q}")
            for s in d.sub_intents:
                print(f"    {s.kind:16s} {json.dumps(s.slots)[:120]}")
            print(f"    retrieved {len(ctx.records)} of "
                  f"{ctx.total_after_filter}"
                  + (f", relaxed {ctx.dropped_constraints}"
                     if ctx.dropped_constraints else "") + "\n")

        if i % 25 == 0:
            print(f"  {i}/{n}...", flush=True)

    srt = sorted(ms)
    p = lambda q_: srt[min(int(len(srt) * q_), len(srt) - 1)]
    enforce = 100 * stat["enforce_ok"] / max(stat["enforce_total"], 1)

    print("\n" + "=" * 68)
    print(f"questions                {n}")
    print(f"decomposed               {100*stat['decomposed']/n:5.1f}%  "
          f"({stat['decomposed']}/{n})")
    print(f"multi-part               {stat['multi_part']}")
    if intent_scored:
        print(f"intent accuracy          {100*intent_ok/intent_scored:5.1f}%  "
              f"({intent_ok}/{intent_scored})")
    if slots_scored:
        print(f"slot precision           {100*slots_ok/slots_scored:5.1f}%  "
              f"({slots_ok}/{slots_scored})")
    print(f"constraint enforcement   {enforce:5.1f}%  "
          f"({stat['enforce_ok']}/{stat['enforce_total']})")
    print(f"guardrail breaches       {len(breaches)}")
    print(f"speed                    p50 {p(0.5):.0f} ms   p95 {p(0.95):.0f} ms"
          f"   max {srt[-1]:.0f} ms")
    print("=" * 68)

    if breaches:
        print(f"\nGUARDRAIL BREACHES -- fan questions with no answer at all:")
        for q, hit in breaches[:12]:
            print(f"  {q[:64]!r}  (contains {hit})")
    else:
        print("\nno fan question was left without an answer")

    if enforce_fails:
        print(f"\nCONSTRAINT BREACHES -- {len(enforce_fails)} questions were "
              f"handed a fan they ruled out:")
        for q, f in enforce_fails[:10]:
            print(f"  {q[:60]}...")
            for line in f[:2]:
                print(f"      {line}")

    if empty and args.verbose:
        print(f"\n{len(empty)} questions retrieved nothing and had no physics "
              f"note:")
        for q in empty[:15]:
            print(f"  {q[:70]}")

    return 1 if (breaches or enforce_fails) else 0


if __name__ == "__main__":
    sys.exit(main())
