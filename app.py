"""HTTP service for the Acme product bot."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from typing import Any

from pydantic import BaseModel

import qwen_agent
import sync
from bot import FILTER_FIELDS, Bot, _system as bot_system
from catalog import Catalog, detail as cat_detail

HERE = Path(__file__).parent
app = FastAPI(title="Acme product bot")

# The widget is embedded in the Shopify theme, so it calls this from another origin.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://example-fans.com", "http://localhost:8000"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

catalog = Catalog()
bot = Bot(catalog)
# The LLM-first pipeline, off unless ACME_BOT_AGENT=1. Built alongside the
# deterministic router rather than replacing it, so the two can be compared on
# the same catalogue before the default moves.
agent = qwen_agent.QwenAgent(catalog) if qwen_agent.enabled() else None


@app.on_event("startup")
def warm_the_model() -> None:
    """Pay the cold prompt-evaluation cost before a customer does.

    On the CPU-only server, evaluating the system prompt for the first time
    takes ~32s; llama-server then caches that prefix and every later parse
    costs ~3s. Without this the first person to ask an unusual question after
    a restart waits for the timeout and gets the fallback. Runs in a thread so
    startup is not blocked, and failure is not fatal -- the keyword parser
    answers most questions without the model at all.
    """
    import threading

    import parsers

    kind, base_url, model = parsers.resolve()
    if kind != "openai" or "11434" not in (base_url or ""):
        return          # only ollama keeps a prompt cache worth warming

    def go() -> None:
        try:
            parsers.ollama_parse(bot_system(None), "warm up",
                                 base_url, model, timeout=180)
            logging.info("model warm: prompt cache primed")
        except Exception as e:                      # noqa: BLE001
            logging.warning("model warm-up skipped: %s", e)

    threading.Thread(target=go, daemon=True).start()


class Ask(BaseModel):
    question: str = ""
    # The filter from the previous turn, so "cheaper ones" / "what about
    # bedroom" continue the same search instead of starting over.
    #
    # Typed Any, not dict: a malformed value was rejected by validation as a
    # 422 before any of our handling ran, and the widget renders every non-200
    # as a connection failure. _clean_active() decides what is usable.
    active: Any = None


def _refresh_prices(products: list[dict]) -> list[dict]:
    """Specs are stable, prices are not — re-check only what we're about to show."""
    live = sync.live_prices()
    for p in products:
        handle = p["url"].rsplit("/", 1)[-1]
        if handle in live and live[handle] != p["price_min"]:
            p["price_min"] = live[handle]
            p["price_updated"] = True
    return products


# Only these travel between turns. Anything else the client echoes back --
# a stale key from an older build, a field we renamed -- is dropped rather
# than reaching the parser, where an unexpected shape used to surface to the
# customer as "Something went wrong reaching the catalogue".
# _pending_list holds a list request while the customer chooses how they want
# to see it -- text names or cards.
CARRYABLE = frozenset(FILTER_FIELDS) | {"sort", "want_all", "_last_product",
                                        "_pending_list", "_layout"}


def _clean_active(active: dict | None) -> dict | None:
    if not isinstance(active, dict):
        return None
    out = {k: v for k, v in active.items() if k in CARRYABLE and v is not None}
    return out or None


def _roll_history(active, question: str, reply: str) -> list[dict]:
    """Keep the last few turns so "and in white?" has an antecedent."""
    prev = []
    if isinstance(active, dict) and isinstance(active.get("_history"), list):
        prev = [t for t in active["_history"] if isinstance(t, dict)][-3:]
    return prev + [{"q": question[:200], "a": reply[:300]}]


@app.post("/chat")
def chat(body: Ask):
    """Never 500. A customer cannot act on a stack trace, and the client shows
    any non-200 as a connection error even when the catalogue is perfectly
    healthy."""
    if agent is not None:
        # The model plans the query, the resolver runs it, the model writes the
        # answer. If either model call fails we fall through to the
        # deterministic router rather than showing the customer an error.
        try:
            out = agent.answer(body.question,
                               history=(body.active or {}).get("_history")
                               if isinstance(body.active, dict) else None)
            if out.get("ok"):
                return {
                    "reply": out["reply"],
                    "products": [cat_detail(r) for r in out["rows"]],
                    "total": out["total"],
                    "filter": out["tool_call"],
                    "active": {"_history": _roll_history(body.active,
                                                         body.question,
                                                         out["reply"])},
                    "parse_ms": out["ms"],
                    "suggestions": [],
                }
            logging.warning("agent fell back at %s: %s",
                            out.get("stage"), out.get("error"))
        except Exception:
            logging.exception("agent raised for %r", body.question[:200])

    try:
        result = bot.ask(body.question, active=_clean_active(body.active))
    except Exception:
        logging.exception("ask() failed for %r", body.question[:200])
        return {
            "reply": ("I couldn't put that search together. Tell me a room, a "
                      "size or a budget and I'll try again."),
            "products": [], "total": 0, "filter": {}, "active": None,
            "suggestions": ["Fans with a light", "Fans with a remote",
                            "For a bedroom", "Under Rs 25,000"],
        }
    try:
        result["products"] = _refresh_prices(result["products"])
    except Exception:
        # live prices are a nicety; snapshot prices are still correct
        logging.exception("price refresh failed")
    return result


@app.get("/search")
def search(
    room: str | None = None,
    has_pullchain: bool | None = None,
    remote: str | None = None,
    light: str | None = None,
    is_bldc: bool | None = None,
    price_min: float | None = None,
    price_max: float | None = None,
    sweep_min_mm: int | None = None,
    sweep_max_mm: int | None = None,
    blades: int | None = None,
    limit: int = 12,
):
    """Filter the catalog directly, no LLM. Lets the business team see exactly
    what the bot can and cannot find."""
    from catalog import card
    rows, total = catalog.search(
        room=room, has_pullchain=has_pullchain, remote=remote, light=light,
        is_bldc=is_bldc, price_min=price_min, price_max=price_max,
        sweep_min_mm=sweep_min_mm, sweep_max_mm=sweep_max_mm, blades=blades, limit=limit,
    )
    return {"total": total, "products": [card(r) for r in rows]}


@app.get("/health")
def health():
    state = json.loads(sync.STATE.read_text()) if sync.STATE.exists() else {}
    import bot as _bot

    # A stale catalogue is the failure mode nobody notices: the bot answers
    # confidently from whatever it loaded. Surface the age so monitoring can
    # alert on it rather than waiting for a customer to find out.
    age_hours, stale = None, None
    synced = state.get("synced_at")
    if synced:
        from datetime import datetime, timezone
        try:
            then = datetime.fromisoformat(synced)
            age_hours = round(
                (datetime.now(timezone.utc) - then).total_seconds() / 3600, 1)
            stale = age_hours > 36        # a nightly job has missed twice
        except ValueError:
            pass

    return {
        "products": len(catalog),
        "last_sync": synced,
        "sync_age_hours": age_hours,
        "stale": stale if synced else True,
        "sync_failures": state.get("failed", []),
        "model": _bot.MODEL,
        "mode": "offline" if _bot.STUB else "live",
        "backend": _bot.KIND,
    }


@app.post("/reload")
def reload_catalog():
    """Called by the sync job after it publishes a new snapshot."""
    return {"products": catalog.load()}


@app.get("/")
def index():
    # no-cache = "check with us before reusing it". Without it the browser
    # kept running the page from before a deploy, and that page's JavaScript
    # no longer matched what the server expects. The ETag makes the check a
    # cheap 304 when nothing changed.
    return FileResponse(HERE / "static" / "index.html",
                        headers={"Cache-Control": "no-cache"})
