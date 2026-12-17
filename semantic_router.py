"""Route a customer question by meaning, using a local embedding model.

Why this exists: the tool-calling pipeline asks qwen3:1.7b to plan every turn,
and on this CPU that costs 20-60 seconds, mostly spent compiling a grammar and
generating tokens. Most questions are not novel -- they are one of a few
hundred things asked in a thousand ways. Embedding the question and comparing
it to a bank of known phrasings answers those in milliseconds, and leaves the
model for the genuinely unusual ones.

No FAISS. FAISS earns its keep at a million vectors; at 1,500 it is a
dependency that makes the same numpy dot product slower to import. The whole
bank is one (1500 x 384) float32 matrix -- 2.3 MB -- and cosine similarity
against it is a single matmul, about 0.1 ms.

    from semantic_router import SemanticRouter
    r = SemanticRouter()            # builds or loads the index
    hit = r.match("silent fan for the bedrom under 30k")
    if hit: print(hit.intent, hit.slots, hit.score)
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

HERE = Path(__file__).parent
BANK = HERE / "data" / "question_bank.json"
INDEX = HERE / "data" / "question_index.npz"

# all-MiniLM-L6-v2: 384 dims, 22M parameters, ~15 ms for one short sentence on
# four CPU cores. Bigger models are better at nuance and too slow to be worth
# it here -- the whole point is to be faster than the LLM by two orders.
MODEL_NAME = os.environ.get("ACME_EMBED_MODEL", "all-MiniLM-L6-v2")

# Threads for the forward pass. Two is faster than twelve on this model; see
# the note in .model. The server has four cores, so leave it headroom.
TORCH_THREADS = int(os.environ.get("ACME_EMBED_THREADS", "2"))
MAX_TOKENS = 64                 # a customer question is never longer

# Above this, the bank's answer is used as-is. Chosen by sweeping the bank
# against itself -- see calibrate() -- not picked out of the air.
ACCEPT = float(os.environ.get("ACME_ROUTER_ACCEPT", "0.85"))
# Between these two, the intent is trusted but the slots are re-parsed from
# the live question, because the wording matched and the numbers may not have.
CONSIDER = float(os.environ.get("ACME_ROUTER_CONSIDER", "0.70"))


@dataclass
class Match:
    query: str                      # the bank entry that matched
    intent: str
    slots: dict[str, Any]
    template: str
    category: str
    score: float
    confident: bool                 # score >= ACCEPT
    ms: float = 0.0
    runners_up: list[tuple[str, float]] = field(default_factory=list)


class SemanticRouter:
    def __init__(self, bank: Path = BANK, index: Path = INDEX,
                 model_name: str = MODEL_NAME, rebuild: bool = False):
        self.bank_path, self.index_path = Path(bank), Path(index)
        self.model_name = model_name
        self._model = None                      # loaded lazily: ~1.5s
        self._tok = self._net = self._torch = None
        self.rows: list[dict] = json.loads(self.bank_path.read_text())
        self.vectors = self._load_or_build(rebuild)

    # ---- model ---------------------------------------------------------
    @property
    def model(self):
        if self._model is None:
            import torch
            from sentence_transformers import SentenceTransformer
            # MiniLM is 22M parameters. Handed twelve threads it spends more
            # time synchronising them than computing: measured 250 ms/query at
            # 12 threads against 9 ms at 2. Small model, few threads.
            torch.set_num_threads(TORCH_THREADS)
            t = time.perf_counter()
            st = SentenceTransformer(self.model_name, device="cpu")
            st[0].auto_model.eval()
            self._model = st
            self._tok = st.tokenizer
            self._net = st[0].auto_model
            self._torch = torch
            log.info("embedding model loaded in %.1fs", time.perf_counter() - t)
        return self._model

    def embed(self, texts: list[str]) -> np.ndarray:
        """Tokenise, run, mean-pool, normalise.

        Done directly rather than through SentenceTransformer.encode(), whose
        per-call sorting and batching machinery costs more than the forward
        pass for a single short question.
        """
        self.model                                   # ensure loaded
        torch = self._torch
        batch = self._tok(texts, return_tensors="pt", padding=True,
                          truncation=True, max_length=MAX_TOKENS)
        with torch.inference_mode():
            hidden = self._net(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).float()
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        pooled = torch.nn.functional.normalize(pooled, dim=1)
        return pooled.cpu().numpy().astype(np.float32)

    # ---- index ---------------------------------------------------------
    def _load_or_build(self, rebuild: bool) -> np.ndarray:
        if self.index_path.exists() and not rebuild:
            data = np.load(self.index_path, allow_pickle=False)
            if data["vectors"].shape[0] == len(self.rows):
                return data["vectors"]
            log.info("bank changed since the index was built; rebuilding")
        t = time.perf_counter()
        vecs = self.embed([r["user_query"] for r in self.rows])
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.index_path, vectors=vecs)
        log.info("indexed %d questions in %.1fs", len(self.rows),
                 time.perf_counter() - t)
        return vecs

    # ---- lookup --------------------------------------------------------
    def match(self, question: str, k: int = 3) -> Match | None:
        """Nearest question in the bank, or None if nothing is close."""
        t = time.perf_counter()
        q = self.embed([question])[0]
        # Vectors are L2-normalised, so the dot product IS cosine similarity.
        sims = self.vectors @ q
        top = int(np.argmax(sims))
        best = float(sims[top])
        ms = (time.perf_counter() - t) * 1000

        if best < CONSIDER:
            return None
        order = np.argsort(-sims)[:k]
        row = self.rows[top]
        confident = best >= ACCEPT
        # Below ACCEPT the slots are NOT handed back. "silent fan for the
        # bedroom under 30k" matched "induction motor fans for the bed room
        # above Rs 30,000" at 0.70 -- the nearest neighbour by wording, and
        # the opposite request. The intent is a useful hint at that distance;
        # the numbers are not.
        return Match(
            query=row["user_query"],
            intent=row["canonical_intent"],
            slots=dict(row.get("extracted_slots") or {}) if confident else {},
            template=row.get("ground_truth_answer_template", ""),
            category=row.get("category", ""),
            score=best,
            confident=confident,
            ms=ms,
            runners_up=[(self.rows[i]["user_query"], float(sims[i]))
                        for i in order[1:]],
        )

    # ---- calibration ---------------------------------------------------
    def calibrate(self, sample: int = 300) -> dict:
        """Where do the thresholds actually sit?

        Embeds a sample of the bank, and reports the similarity a question has
        to its OWN nearest neighbour of the same intent versus a different one.
        The gap between those two distributions is what ACCEPT has to sit in.
        """
        import random
        random.seed(7)
        idx = random.sample(range(len(self.rows)), min(sample, len(self.rows)))
        same, diff = [], []
        for i in idx:
            sims = self.vectors @ self.vectors[i]
            sims[i] = -1                                  # ignore itself
            j = int(np.argmax(sims))
            (same if self.rows[j]["canonical_intent"]
             == self.rows[i]["canonical_intent"] else diff).append(float(sims[j]))
        pct = lambda xs, p: (float(np.percentile(xs, p)) if xs else 0.0)
        return {
            "same_intent_n": len(same),
            "same_intent_p05": round(pct(same, 5), 3),
            "same_intent_median": round(pct(same, 50), 3),
            "diff_intent_n": len(diff),
            "diff_intent_p95": round(pct(diff, 95), 3),
            "diff_intent_median": round(pct(diff, 50), 3),
        }


_singleton: SemanticRouter | None = None


def router() -> SemanticRouter:
    """One instance per process; the model and index load once."""
    global _singleton
    if _singleton is None:
        _singleton = SemanticRouter()
    return _singleton


if __name__ == "__main__":
    import sys
    r = SemanticRouter(rebuild="--rebuild" in sys.argv)
    print(f"bank {len(r.rows)} questions, vectors {r.vectors.shape}")
    print("calibration:", json.dumps(r.calibrate(), indent=1))
    r.match("warm up")                                    # pay the first call
    for q in ["silent fan for the bedrom under 30k",
              "what sizes do you stock",
              "why does my fan hum",
              "who won the match last night",
              "something for over the dining table but not wooden"]:
        m = r.match(q)
        if m:
            print(f"\n{q!r}\n  -> {m.intent:18s} {m.score:.3f} "
                  f"{'ACCEPT' if m.confident else 'consider'} ({m.ms:.1f} ms)"
                  f"\n     nearest: {m.query!r}\n     slots: {m.slots}")
        else:
            print(f"\n{q!r}\n  -> no match above {CONSIDER}")
