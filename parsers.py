"""Pluggable question -> filter backends.

Chosen with ACME_BOT_BACKEND:

  claude   Anthropic API. Best accuracy. Paid, but ~$0.58 per 1,000 questions
           on Haiku with caching.
  openai   Any OpenAI-compatible endpoint -- Groq, OpenRouter, Cerebras,
           NVIDIA NIM, Mistral, or a local Ollama / LM Studio. Set
           ACME_BOT_BASE_URL and ACME_BOT_API_KEY.
  stub     Offline keyword matcher. Dev only.

Whatever the backend, the result is validated against the FanQuery schema
before it reaches the catalogue. A backend that returns malformed JSON or
invents a field gets treated as "did not understand" -- which asks the customer
a follow-up question. It never falls through to dumping the whole catalogue.
"""

from __future__ import annotations

import json
import os
import urllib.request

BACKEND = os.environ.get("ACME_BOT_BACKEND", "").lower()
BASE_URL = os.environ.get("ACME_BOT_BASE_URL", "").rstrip("/")
API_KEY = os.environ.get("ACME_BOT_API_KEY", "")

# Known-good presets, so you only need ACME_BOT_BACKEND=groq etc.
PRESETS = {
    "groq":       ("https://api.groq.com/openai/v1", "llama-3.3-70b-versatile"),
    "openrouter": ("https://openrouter.ai/api/v1", "meta-llama/llama-3.3-70b-instruct:free"),
    "cerebras":   ("https://api.cerebras.ai/v1", "llama-3.3-70b"),
    "nvidia":     ("https://integrate.api.nvidia.com/v1", "meta/llama-3.3-70b-instruct"),
    "mistral":    ("https://api.mistral.ai/v1", "mistral-small-latest"),
    "ollama":     ("http://localhost:11434/v1", "llama3.1:8b"),
    "lmstudio":   ("http://localhost:1234/v1", "local-model"),
}


# A question the model cannot parse in this long will not be parsed at all,
# and slow calls pile up on the workers. Override with ACME_BOT_TIMEOUT.
LLM_TIMEOUT = int(os.environ.get("ACME_BOT_TIMEOUT", "20"))

# How long ollama should hold the model -- and with it the cached system
# prompt -- after the last request.
KEEP_ALIVE = os.environ.get("ACME_BOT_KEEP_ALIVE", "24h")

def resolve() -> tuple[str, str, str]:
    """-> (kind, base_url, model). kind is 'claude', 'openai' or 'stub'."""
    if BACKEND in PRESETS:
        base, model = PRESETS[BACKEND]
        return "openai", (BASE_URL or base), os.environ.get("ACME_BOT_MODEL", model)
    if BACKEND == "openai":
        return "openai", BASE_URL, os.environ.get("ACME_BOT_MODEL", "")
    if BACKEND == "stub" or os.environ.get("ACME_BOT_STUB") == "1":
        return "stub", "", ""
    return "claude", "", os.environ.get("ACME_BOT_MODEL", "claude-opus-5")


# A compact field guide instead of a formal JSON schema. Small models follow
# this more reliably than a 1000-token schema, and it costs far fewer tokens --
# which matters on free tiers that meter tokens per day.
FIELD_GUIDE = """Reply with ONE JSON object and nothing else. Fields (omit any that do not apply):

intent           one of: search, browse_all, greeting, unsupported_attribute, not_product
unsupported_attribute  string, only when intent is unsupported_attribute
product_name     string, ONLY when they name a specific model e.g. "Salsa", "Chakra",
                 "Vienna DC". Never set it to a generic word like "fan" or "fans".
room             one of: {rooms}
has_pullchain    true/false
remote           one of: included, optional, none
light            one of: included, optional, none   (use "none" for "without light")
is_bldc          true/false
summer_winter    true/false
is_new           true/false   (new arrivals / latest)
colour           string e.g. black, walnut, brass
price_min        number (rupees)
price_max        number (rupees)
sweep_min_mm     number   (52 inch = 1321, 48 inch = 1219, 56 inch = 1422)
sweep_max_mm     number
blades           integer
want_all         true/false   (they asked for "all")
sort             one of: price_asc, price_desc, name, newest

Rules:
- intent "search" only if they named something to filter on. If vague, use
  intent "search" with no other fields; the caller will ask a follow-up.
- If they ask about a property with no field above (decibels, warranty, stock,
  delivery), use intent "unsupported_attribute". Never approximate it with a
  different field, and never return an empty filter just because you did not
  understand.
- Read through typos ("pullcahin" = pull chain, "bedrom" = bedroom).
- Never invent a filter the customer did not ask for."""


def ollama_parse(system: str, question: str, base_url: str, model: str,
                 timeout: int = LLM_TIMEOUT, schema: dict | None = None) -> dict:
    """Ollama's native chat endpoint.

    Needed because reasoning models (qwen3) stream their thinking into a
    separate field over the OpenAI-compatible route and leave `content` empty
    until the budget runs out -- a minute of waiting for nothing. The native
    endpoint takes `think: false`, which turns that off outright.

    `schema` is the shape the answer must take. Asking a 1.7B model for "some
    JSON" got JSON of its own invention -- {"intent": "search", "fields": []},
    which fills no filter and reads to the customer as the bot understanding
    nothing. Passed as a schema, ollama compiles it to a sampling grammar, so
    the wrong shape becomes unrepresentable rather than merely discouraged.
    It also shortens the reply, which is the whole cost on a CPU-only box.
    """
    root = base_url.rsplit("/v1", 1)[0]
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": question},
        ],
        "stream": False,
        "think": False,
        "format": schema or "json",
        # Evaluating the ~500-token system prompt costs 32s on a CPU-only box;
        # llama-server caches that prefix, but the cache dies with the model.
        # Ollama's default keep_alive is 5 minutes, so a quiet afternoon meant
        # every question after it paid the full 32s and hit the timeout.
        # Sent per request because OLLAMA_KEEP_ALIVE is read by the ollama
        # server, not by us -- setting it in our own unit file did nothing.
        "keep_alive": KEEP_ALIVE,
        "options": {"temperature": 0, "num_predict": 300},
    }
    req = urllib.request.Request(
        f"{root}/api/chat",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        payload = json.loads(r.read())
    return json.loads(payload["message"]["content"])


def openai_parse(system: str, question: str, base_url: str, model: str,
                 timeout: int = LLM_TIMEOUT) -> dict:
    """Call any OpenAI-compatible chat-completions endpoint, return parsed JSON."""
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": question},
        ],
        "temperature": 0,
        "max_tokens": 200,          # the filter JSON is small; cap runaway output
        "response_format": {"type": "json_object"},
    }
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(body).encode(),
        headers={
            "Content-Type": "application/json",
            # Local runtimes ignore the key; hosted ones require it.
            "Authorization": f"Bearer {API_KEY or 'none'}",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        payload = json.loads(r.read())
    text = payload["choices"][0]["message"]["content"].strip()

    # Some models wrap JSON in a code fence despite json_object mode.
    if text.startswith("```"):
        text = text.strip("`")
        text = text.split("\n", 1)[1] if "\n" in text else text
    return json.loads(text)
