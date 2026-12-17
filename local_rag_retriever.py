"""Retrieve fans two ways at once, and hand the model only what survives both.

Hard constraints and soft ones need different machinery. A budget is not a
preference: a fan over the limit is wrong however well it matches the wording.
Meaning is the opposite: "something calm for where the baby sleeps" names no
field at all.

So:
  1. the decomposed slots become a catalogue filter -- exact, non-negotiable
  2. BM25 scores the survivors on the words the customer used
  3. an embedding scores them on what the sentence means
  4. the two are blended, and the top few go into the prompt

No ChromaDB. It is a server and a storage format for a job that is one matmul
over a few hundred rows; the index here is a numpy array that rebuilds in
about a second and needs nothing running.

    from local_rag_retriever import HybridRetriever
    r = HybridRetriever(catalog)
    ctx = r.retrieve("quiet bldc fan under 40000 for a 300 sq ft hall")
    print(ctx.payload)          # grounded, ready for the prompt
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

import database_resolver as dbr
from catalog import Catalog, short_name
from intent_decomposer import Decomposition, decompose

log = logging.getLogger(__name__)

HERE = Path(__file__).parent
INDEX = HERE / "data" / "catalog_index.npz"

TOP_K = int(os.environ.get("ACME_RAG_TOPK", "6"))
# Meaning matters more than wording once the hard filter has done its work.
DENSE_WEIGHT = float(os.environ.get("ACME_RAG_DENSE", "0.65"))

_TOKEN = re.compile(r"[a-z0-9]+")


def _text_of(r: dict) -> str:
    """One searchable line per fan, in the words a customer would use."""
    inches = sorted({round(mm / 25.4) for mm in (r.get("sweep_mm") or [])})
    bits = [
        short_name(r["title"]), r["title"],
        " ".join(f'{i} inch' for i in inches),
        "BLDC motor energy efficient" if r.get("is_bldc") else "AC induction motor",
        "with light" if r.get("light") == "included" else "without light",
        "remote included" if r.get("remote") == "included" else "",
        "pull chain" if r.get("has_pullchain") else "",
        "summer winter reversible" if r.get("summer_winter") else "",
        str(r.get("colors") or ""), str(r.get("blade_colour") or ""),
        str(r.get("blade_material") or ""), str(r.get("series") or ""),
        " ".join(r.get("categories") or []), " ".join(r.get("room_tags") or []),
        " ".join(r.get("extras") or []),
        f"Rs {int(r['price_min'])}",
    ]
    return " ".join(b for b in bits if b).lower()


class BM25:
    """Okapi BM25 over the catalogue. Small enough to keep in memory."""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [_TOKEN.findall(d) for d in docs]
        self.len = np.array([len(d) for d in self.docs], dtype=np.float32)
        self.avg = float(self.len.mean()) if len(self.len) else 0.0
        self.tf: list[Counter] = [Counter(d) for d in self.docs]
        df = Counter()
        for d in self.docs:
            df.update(set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5))
                    for t, c in df.items()}

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.docs), dtype=np.float32)
        terms = _TOKEN.findall(query.lower())
        for t in terms:
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, tf in enumerate(self.tf):
                f = tf.get(t)
                if not f:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)
                out[i] += idf * f * (self.k1 + 1) / denom
        return out


from physics_notes import all_notes as missing_field_notes


@dataclass
class Context:
    question: str
    decomposition: Decomposition
    records: list[dict] = field(default_factory=list)
    total_after_filter: int = 0
    dropped_constraints: list[str] = field(default_factory=list)
    physics_notes: list[str] = field(default_factory=list)
    ms: float = 0.0

    @property
    def payload(self) -> str:
        """Exactly what goes into the model's prompt, and nothing more."""
        return json.dumps({
            "sizing_and_installation": self.physics_notes,
            "constraints_applied": self.decomposition.slots(),
            "constraints_relaxed": self.dropped_constraints,
            "matches_after_filter": self.total_after_filter,
            "records": self.records,
        }, separators=(",", ":"))


class HybridRetriever:
    def __init__(self, catalog: Catalog, embedder=None, rebuild: bool = False):
        self.catalog = catalog
        self.docs = [_text_of(r) for r in catalog.rows]
        self.bm25 = BM25(self.docs)
        self._embedder = embedder
        self.vectors = self._load_or_build(rebuild)

    # ---- dense side ----------------------------------------------------
    @property
    def embedder(self):
        if self._embedder is None:
            from semantic_router import SemanticRouter
            self._embedder = SemanticRouter()
        return self._embedder

    def _load_or_build(self, rebuild: bool) -> np.ndarray:
        if INDEX.exists() and not rebuild:
            data = np.load(INDEX, allow_pickle=False)
            if data["vectors"].shape[0] == len(self.docs):
                return data["vectors"]
        t = time.perf_counter()
        vecs = self.embedder.embed(self.docs)
        INDEX.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(INDEX, vectors=vecs)
        log.info("catalogue indexed: %d fans in %.1fs", len(self.docs),
                 time.perf_counter() - t)
        return vecs

    # ---- the pipeline --------------------------------------------------
    def retrieve(self, question: str, k: int = TOP_K,
                 d: Decomposition | None = None) -> Context:
        t0 = time.perf_counter()
        d = d or decompose(question)
        slots = d.slots()

        notes = [s.note for s in d.sub_intents if s.note]
        notes += missing_field_notes(question)
        # A size the customer NAMED wins over one derived from the room.
        if slots.get("recommended_sweep_in") and not slots.get("sweeps"):
            lo, hi = slots["recommended_sweep_in"]
            slots["sweeps"] = [lo, hi]

        # 1. hard filter -- the part that must not be negotiated away
        kw = dbr._filters_to_search({
            "sweeps": slots.get("sweeps"),
            "motor_types": slots.get("motor_types"),
            "finishes": slots.get("finishes"),
            "excluded_finishes": (slots.get("excluded_finishes", [])
                                  + slots.get("excluded_materials", [])),
            "min_cfm": slots.get("min_cfm"),
            "max_price": slots.get("max_price"),
            "min_price": slots.get("min_price"),
            "room_type": slots.get("room_type"),
            "features": slots.get("features"),
        })
        rows, total = self.catalog.search(limit=200, **kw)
        dropped: list[str] = []
        # Relax softest-first, and say which. Price and exclusions are never
        # relaxed: those are the two a customer notices being ignored.
        for key in ("room", "sweep_min_mm", "colour", "extra"):
            if total or key not in kw:
                continue
            kw.pop(key, None)
            if key == "sweep_min_mm":
                kw.pop("sweep_max_mm", None)
            dropped.append(key)
            rows, total = self.catalog.search(limit=200, **kw)

        if not rows:
            return Context(question, d, [], 0, dropped, notes,
                           (time.perf_counter() - t0) * 1000)

        # 2 + 3. rank the survivors by wording and by meaning
        idx = [self.catalog.rows.index(r) for r in rows]
        query = " ".join([question] + d.retrieval_keys)
        sparse = self.bm25.scores(query)[idx]
        qv = self.embedder.embed([query])[0]
        dense = (self.vectors[idx] @ qv)

        norm = lambda a: ((a - a.min()) / (a.max() - a.min())
                          if a.size and a.max() > a.min() else np.zeros_like(a))
        blend = DENSE_WEIGHT * norm(dense) + (1 - DENSE_WEIGHT) * norm(sparse)
        order = np.argsort(-blend)[:k]

        records = []
        for rank, i in enumerate(order, 1):
            rec = dbr.compact(rows[int(i)])
            rec["rank"] = rank
            rec["match"] = round(float(blend[int(i)]), 3)
            records.append(rec)

        return Context(question, d, records, total, dropped, notes,
                       (time.perf_counter() - t0) * 1000)


_singleton: HybridRetriever | None = None


def retriever(catalog: Catalog | None = None) -> HybridRetriever:
    global _singleton
    if _singleton is None:
        _singleton = HybridRetriever(catalog or Catalog())
    return _singleton


if __name__ == "__main__":
    r = HybridRetriever(Catalog())
    for q in ["My living room is 20x15 ft with a 12 ft slanted ceiling. I need "
              "a quiet BLDC fan under Rs 40,000, but I don't want dark wood or "
              "metal blades. What downrod size and models do you recommend?",
              "something calm for where the baby sleeps, nothing over 30k",
              "52 inch fandelier for a damp covered patio under 90000"]:
        c = r.retrieve(q)
        print(f"\n{q[:72]}...")
        print(f"  {c.total_after_filter} after filter, "
              f"{len(c.records)} returned, {c.ms:.0f} ms"
              + (f", relaxed {c.dropped_constraints}" if c.dropped_constraints else ""))
        for rec in c.records[:4]:
            print(f"    {rec['rank']}. {rec['name']:16s} {rec['sweep_in']} "
                  f"{rec['motor']:4s} Rs{rec['price']} match={rec['match']}")
