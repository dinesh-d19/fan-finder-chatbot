"""Tool-calling RAG pipeline: Qwen decides what to fetch, then writes the answer.

Two calls to the model per turn:

    1. tool call   -- Qwen picks a query_type and filters from the question
    2. synthesis   -- Qwen is handed the retrieved records and writes prose

Nothing between them matches keywords. The only strings this file cares about
are the ones the model emits, and the only product facts in the answer are the
ones the resolver put in front of it.

Switch it on with ACME_BOT_AGENT=1.
"""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.request
from typing import Any

import database_resolver as dbr
import parsers
from system_prompt import (ANSWER_SYSTEM, PLAN_SYSTEM, TOOL_SCHEMA,
                           synthesis_prompt)

log = logging.getLogger(__name__)

# Two model calls per turn on a CPU-only box, so the per-call budget has to be
# generous or every answer times out mid-sentence.
TOOL_TIMEOUT = int(os.environ.get("ACME_AGENT_TOOL_TIMEOUT", "60"))
SYNTH_TIMEOUT = int(os.environ.get("ACME_AGENT_SYNTH_TIMEOUT", "90"))
KEEP_ALIVE = os.environ.get("ACME_BOT_KEEP_ALIVE", "24h")

# How many previous turns to replay. Two is enough for "and in white?" and
# keeps the prompt inside the window.
HISTORY_TURNS = 2


def enabled() -> bool:
    return os.environ.get("ACME_BOT_AGENT", "").lower() in ("1", "true", "yes")


class QwenAgent:
    """One instance per process; holds no per-request state."""

    def __init__(self, catalog, base_url: str = "", model: str = ""):
        self.catalog = catalog
        kind, url, mdl = parsers.resolve()
        self.base = (base_url or url or "").rsplit("/v1", 1)[0]
        self.model = model or mdl
        self._kind = kind

    # ---- transport -----------------------------------------------------
    def _post(self, path: str, body: dict, timeout: int) -> dict:
        req = urllib.request.Request(
            f"{self.base}{path}", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())

    # ---- step 1: what should we fetch? ---------------------------------
    def plan(self, question: str, history: str = "") -> dict:
        """Ask Qwen for a search_catalog call. Returns the arguments dict."""
        msgs = [{"role": "system", "content": PLAN_SYSTEM}]
        if history:
            msgs.append({"role": "system",
                         "content": f"Conversation so far:\n{history}"})
        msgs.append({"role": "user", "content": question})
        body = {
            "model": self.model, "messages": msgs, "stream": False,
            "think": False, "keep_alive": KEEP_ALIVE,
            # The schema goes in as a GRAMMAR, not as prompt text. Native tool
            # calling injects the whole schema into the prompt -- about 800
            # tokens, and prompt evaluation runs at ~15 tok/s on this box, so
            # every turn spent ~53s reading its own instructions. As a grammar
            # it costs nothing to read and the shape is still guaranteed.
            "format": TOOL_SCHEMA["parameters"],
            # A tool call is ~30 tokens. At 9 tok/s on this box every token
            # of headroom is a second of waiting, so keep it tight.
            "options": {"temperature": 0, "num_predict": 128},
        }
        data = self._post("/api/chat", body, TOOL_TIMEOUT)
        raw = ((data.get("message") or {}).get("content") or "").strip()
        try:
            args = json.loads(raw)
        except json.JSONDecodeError:
            log.warning("agent: plan was not JSON: %r", raw[:120])
            return {"query_type": "search", "filters": {}}
        if not isinstance(args, dict) or "query_type" not in args:
            return {"query_type": "search", "filters": {}}
        return args

    # ---- step 2: write the answer from what came back ------------------
    def synthesise(self, question: str, retrieved: dict, history: str = "") -> str:
        payload = json.dumps({
            "note": retrieved.get("note", ""),
            "total_matches": retrieved.get("total", 0),
            "records": retrieved.get("records", []),
        }, separators=(",", ":"))
        body = {
            "model": self.model, "stream": False, "think": False,
            "keep_alive": KEEP_ALIVE,
            "messages": [
                {"role": "system", "content": ANSWER_SYSTEM},
                {"role": "user",
                 "content": synthesis_prompt(question, payload, history)},
            ],
            # 320 tokens is 35 seconds of generation here. A good answer is
            # 3-4 sentences, which fits in 140.
            "options": {"temperature": 0.3, "num_predict": 140},
        }
        data = self._post("/api/chat", body, SYNTH_TIMEOUT)
        return ((data.get("message") or {}).get("content") or "").strip()

    # ---- the turn ------------------------------------------------------
    def answer(self, question: str, history: list[dict] | None = None) -> dict:
        t0 = time.perf_counter()
        hist = _format_history(history)

        try:
            call = self.plan(question, hist)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError,
                OSError) as e:
            log.warning("agent: tool call failed: %s", e)
            return {"ok": False, "stage": "plan", "error": str(e)}

        retrieved = dbr.resolve(call, self.catalog)

        try:
            reply = self.synthesise(question, retrieved, hist)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError,
                OSError) as e:
            log.warning("agent: synthesis failed: %s", e)
            return {"ok": False, "stage": "synthesise", "error": str(e),
                    "tool_call": call, "rows": retrieved.get("rows", [])}

        if not reply:
            return {"ok": False, "stage": "synthesise", "error": "empty reply",
                    "tool_call": call, "rows": retrieved.get("rows", [])}

        return {
            "ok": True,
            "reply": reply,
            "rows": retrieved.get("rows", []),
            "total": retrieved.get("total", 0),
            "tool_call": call,
            "ms": int((time.perf_counter() - t0) * 1000),
        }


def _format_history(history: list[dict] | None) -> str:
    """The last couple of turns, short enough not to crowd the records out."""
    if not history:
        return ""
    lines = []
    for turn in history[-HISTORY_TURNS:]:
        q = str(turn.get("q") or "")[:120]
        a = str(turn.get("a") or "")[:160]
        if q:
            lines.append(f"Customer: {q}")
        if a:
            lines.append(f"You: {a}")
    return "\n".join(lines)
