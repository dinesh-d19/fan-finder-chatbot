"""Batch 1: does every question get a real answer, or a deflection?

Flags three kinds of non-answer -- a refusal, the generic "tell me what
matters most" prompt, and "we don't stock that" -- so a question that is
answered badly still counts as answered and a question that is dodged does
not.

    python tests_batch1.py [questions.txt] [url]
"""
import json, sys, time, urllib.request
from pathlib import Path

HERE = Path(__file__).parent
QS_FILE = sys.argv[1] if len(sys.argv) > 1 else str(HERE / "data" / "batch1_questions.txt")
URL = sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:8081/chat"

qs = [l.strip() for l in Path(QS_FILE).read_text().splitlines() if l.strip()]

BAD = {
    "refusal": ("i don't have information on", "i don't have ",
                "i can't answer that one"),
    "generic": ("tell me what matters most", "we have 137 fans in total",
                "here are 12 to start", "i couldn't put that search together"),
    "notstock": ("we don't stock",),
}


def kind(reply: str) -> str:
    r = " ".join(reply.split()).lower()
    for k, pats in BAD.items():
        if any(p in r for p in pats):
            return k
    return "ok"


counts = {"ok": 0, "refusal": 0, "generic": 0, "notstock": 0}
bad_rows = []
for i, q in enumerate(qs, 1):
    body = json.dumps({"question": q, "active": None}).encode()
    req = urllib.request.Request(URL, data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        d = json.loads(urllib.request.urlopen(req, timeout=90).read())
    except Exception as e:
        counts["refusal"] += 1
        bad_rows.append((i, q, "error", str(e)[:60], 0))
        continue
    r = " ".join(d["reply"].split())
    k = kind(r)
    counts[k] += 1
    if k != "ok":
        bad_rows.append((i, q, k, r, len(d.get("products") or [])))

print(f"OK {counts['ok']}  refusal {counts['refusal']}  generic {counts['generic']}  "
      f"not-stocked {counts['notstock']}   of {len(qs)}\n")
for i, q, k, r, n in bad_rows:
    print(f"{i:3d} [{k:8s}] {q[:66]}")
    print(f"           -> [{n}c] {r[:96]}")
sys.exit(1 if bad_rows else 0)
