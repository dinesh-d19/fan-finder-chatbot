# Acme Fan Finder

> **Portfolio copy.** Built by me for a real internal workflow. Company names, contacts, branding and data have been replaced with placeholders ("Acme", example domains, sample data).

A product chatbot for example-fans.com. Answers questions like *"fans with
pullchain"*, *"fans for bedroom under 20000"*, *"fans without light"* with a
complete, accurate product list in about a second.

## How it works

```
question ──▶ Claude ──▶ {"room":"bedroom","light":"none","price_max":20000}
                              │
                              ▼
                   catalog.py filter (137 products, in memory)
                              │
                              ▼
              exact list ──▶ product cards built from real data
```

**Claude never sees the catalog and never writes product facts.** Its only job
is turning a sentence into a filter over fields that exist. Every title, price
and spec on screen is read from the catalog, so the bot cannot invent a fan or
a price, and a list is always complete rather than "top k".

### The rule that matters most

When someone asks about something we don't record, the bot says *"I don't have
that recorded — that doesn't mean no fan has it"*, and logs the question. It
must never turn **"I have no field for this"** into **"we don't sell that"**.
That is a false statement and a lost sale.

`logs/unanswered.jsonl` accumulates those misses. It is the prioritised list of
what to add to Shopify next, driven by what customers actually ask.

## Run it

```bash
cd ~/project
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...
.venv/bin/uvicorn app:app --port 8077
```

Open <http://127.0.0.1:8077>.

Without an API key, run in offline mode to exercise the widget and the filter
engine using a crude keyword parser (dev only — not the product):

```bash
ACME_BOT_STUB=1 .venv/bin/uvicorn app:app --port 8077
```

## Choosing a model backend

Set `ACME_BOT_BACKEND`. Everything downstream is identical -- only the
question-to-filter step changes.

| Backend | Cost | Notes |
|---|---|---|
| *(default)* Claude | ~$0.58 / 1,000 questions on Haiku with caching | Best accuracy on typos and unusual phrasing. Needs `ANTHROPIC_API_KEY`. |
| `groq` | Free, no card | ~30 req/min, **100K tokens/day** -- roughly 70-250 questions/day. Fine for testing, will cut out on a busy day. |
| `openrouter` | Free, no card | 20 req/min but only **50 requests/day** until you spend $10. |
| `cerebras` | Free tier | Requires a verified payment method. ~1M tokens/day. |
| `nvidia`, `mistral` | Free tiers | Rate limited. |
| `ollama`, `lmstudio` | Free, unlimited | Runs on your own server. **No daily cap and no customer data leaves your network** -- the sensible choice for a live store on a zero budget. |
| `stub` | Free | Offline keyword matcher, dev only. |

```bash
# Claude (best quality, pennies)
ANTHROPIC_API_KEY=sk-ant-... ACME_BOT_MODEL=claude-haiku-4-5 .venv/bin/uvicorn app:app --port 8077

# Groq free tier
ACME_BOT_BACKEND=groq ACME_BOT_API_KEY=gsk_... .venv/bin/uvicorn app:app --port 8077

# Local model, free forever
ollama pull llama3.1:8b
ACME_BOT_BACKEND=ollama .venv/bin/uvicorn app:app --port 8077
```

Any OpenAI-compatible host works even without a preset:

```bash
ACME_BOT_BACKEND=openai ACME_BOT_BASE_URL=https://host/v1 \
ACME_BOT_API_KEY=... ACME_BOT_MODEL=some-model .venv/bin/uvicorn app:app --port 8077
```

**Whatever the backend, the reply is validated against the `FanQuery` schema
before it touches the catalogue.** A model that returns malformed JSON or an
invented room is treated as "did not understand" and asks the customer a
follow-up. It can never become a catalogue dump or a wrong product claim --
which is what makes a smaller free model safe to use here.

## Endpoints

| Endpoint | Purpose |
|---|---|
| `POST /chat` `{"question": "..."}` | The bot. Returns `reply`, `products`, `total`, `filter` |
| `GET /search?room=bedroom&light=none` | Filter directly, no LLM — lets the business team see exactly what the bot can find |
| `GET /health` | Product count, last sync time, model |
| `POST /reload` | Re-read the catalog after a sync publishes |

## Keeping it current

```bash
.venv/bin/python sync.py            # full rebuild (~4 min), validates, then swaps
.venv/bin/python sync.py --check    # cheap poll: what was added/removed
```

Both are scheduled by systemd, installed by `deploy.sh`:

| Unit | Runs | Does |
|---|---|---|
| `acme-sync-check.timer` | every 30 min | one request to `products.json`; **rebuilds immediately** if a product was added or removed |
| `acme-sync.timer` | nightly, 03:20 (+up to 20 min jitter) | full rebuild, so spec and copy edits are picked up |

```bash
systemctl list-timers 'acme-sync*'      # when they last ran / run next
journalctl -u acme-sync --since today   # what happened
```

**A publish calls `POST /reload` on the running service.** Without that the new
snapshot would sit on disk until the next restart — the bot reads the catalogue
once at import, so a sync it never picks up is the same as no sync at all.

Prices are the exception to all of this: they are re-checked live for the
handful of products actually being shown (`sync.live_prices`, 5-minute cache),
because a price changes far more often than a spec and a wrong one is the most
expensive kind of wrong.

### Is the catalogue current?

`GET /health` answers it:

```json
{"products": 137, "last_sync": "...", "sync_age_hours": 6.2,
 "stale": false, "sync_failures": []}
```

`stale` is true when nothing has synced for 36 hours — a nightly job that has
missed twice — or when nothing has ever synced. Alert on that field: a stale
catalogue is the failure nobody notices, because the bot goes on answering
confidently from whatever it loaded.

### Validation gates

A theme change can silently break the HTML parsing and produce a catalog where
no fan has a pull chain. So `sync.build()` validates before publishing:

- product count didn't fall more than 10%
- `blades`, `airflow`, `accessories`, `rooms` fill rates hold
- **canary products** — Elegance must still come back `pullchain=True,
  remote=optional, light=included`

If validation fails the build is discarded, the previous catalog keeps serving,
and the problems are printed. A stale answer is recoverable; a confidently wrong
one is not.

## Files

| File | Role |
|---|---|
| `catalog.py` | Load, canonicalise rooms, filter engine. No LLM. |
| `bot.py` | Claude parse → filter → reply. The `FanQuery` schema is the bot's entire vocabulary. |
| `app.py` | FastAPI service |
| `parsers.py` | Backend selection + the OpenAI-compatible adapter |
| `sync.py` | Crawler, parser, validation, atomic swap, live prices |
| `static/index.html` | Chat widget (embed in the Shopify theme) |
| `data/catalog.json` | The 137-product snapshot |
| `audit.py` | 240 regression cases — behaviour, parsed filters, and prose answers |
| `qa105.py` | 105-query benchmark across five behaviour categories |

## Regression suite

```bash
.venv/bin/python audit.py     # must print 240/240
```

Nine kinds of case, because they catch different failures:

- **behaviour** — did the question get a concise answer, product cards, an honest
  "not recorded", or a clarifying question?
- **filter** — assertions on the parsed filter itself. Category checks miss these
  entirely: `"under Rs 30,000"` parsed as `30`, and `"3-blade"` had its digit eaten
  by the typo corrector, yet both still produced a confident, plausible reply.
- **name** — did the question reach the *right fan*? Product titles carry a
  series suffix (`Polo - Hugger (Low-Ceiling) Fans`), so asking about "Hugger"
  used to answer for Hugger, Polo and Aari at once. Half the models are two
  words, so scoring single words let "Cherry Mini" resolve to the fan called
  "Cherry". Both readings still produce a fluent, confident answer about the
  wrong product, which is why these are pinned by name.
- **guardrail** — off-topic questions must name what was asked and pivot back.
  A keyword blocklist cannot enumerate every subject, so "who is dinesh" used to
  fall through to the generic "what matters most to you?" prompt — which reads
  as if the question was never heard. These pin the *shape* of a general
  knowledge question, and equally that the same shapes are not stolen from real
  fan questions ("who makes these fans", "tell me about chakra").
- **state** — a named fan must answer "does it have a light?" on the next turn,
  yet must never act as a standing filter on a new search. Those two pull in
  opposite directions, so both halves are pinned.
- **abuse** — injection, prompt extraction, and oversized input must produce no
  product fact, no stack trace, and no slow call.
- **bound** — a number nothing can satisfy must be answered with the real range,
  not by relaxing the filter until something comes back.
- **compar** — comparing two named fans is its own question, not a search for
  one of them.
- **prose** — questions that must be reasoned about (how retractable blades work,
  CFM vs RPM, sizing two rooms) and must come back with **zero** product cards.

When a search returns nothing, the bot relaxes one constraint at a time — room,
then feature, then finish, then size, then blade count — and says which one it
dropped. Price, light, remote and category are the customer's hard requirements
and are never relaxed.

## Conversation state

The client sends back whatever `active` the last reply returned. That object
carries two different things, and keeping them apart matters:

- **filter fields** — what the next question refines. "cheaper ones" keeps the
  room and the budget and only changes the sort.
- **`_last_product`** — the fan just discussed, used *only* to resolve a
  pronoun. It is popped before the filter is applied, so "tell me about chakra"
  followed by "any fan under 10000" cannot return Chakra again.

A pronoun question is rewritten to name the fan ("does it have a light" ->
"does Saturn have a light") before parsing, so every downstream rule works
unchanged.

## Known data issues

These are Shopify content problems, not code problems. Fixing them at the source
makes the bot better with no code change.

1. **Kitchen has only 4 products, none of them ceiling fans.** Either true, or
   ceiling fans are missing their kitchen tag.
2. **25 fans say "Remote control can be integrated"** — that is `remote=optional`,
   not included. Telling a customer otherwise causes returns.
3. **"Best suited for" mixes three things** — rooms, styles ("Art Deco
   Interiors") and ceiling types ("Low Ceilings", "Rooms with POP"). Split at
   source; the ceiling data is genuinely useful on its own.
4. **Label spellings drift** — `Pullchain included` / `Pull chain included`,
   `Light Kit` / `Light kit`, `No. of Blades` / `No.of Blades`. Normalised in
   `sync.parse_page`, but each new variant silently breaks a filter.
5. **Victoria's description is corrupted** — "majestic intent**ll chain**", a
   spliced fragment of Monarch's copy. Its slug is also `monarch-classical-vintage`
   while Monarch is `monarch-classical-vintage-1`.
6. **Vienna AC lists "BLDC / AC motor"** so it matches a BLDC search despite the
   name. Real ambiguity — needs a product decision.
7. **4 products have no "Best suited for"**: Aari, Kamal, Summer Garden, Trojan.
8. **No product is tagged `balcony`, and only 2 are tagged `outdoor`.** Balcony
   questions are common; the bot now treats balcony/terrace/patio as outdoor,
   but the underlying tagging is thin.
9. **Humidity / weather resistance is not recorded anywhere.** Outdoor fans are
   identified by name only.
10. **Nothing carries both a pull chain and a remote in the box** — 12 pull-chain
   fans take the remote as an optional add-on. The bot says exactly that rather
   than returning nothing.
11. **Apollo stores its wattage in the sweep column** (Shopify `option2` is
   `"30W"`, not a sweep). Corrected on load, but any product whose options are
   ordered differently will need the same treatment.
12. **Spec labels drift between products** — `Blade Colours` / `Blade Colour` /
   `Blade Colors`, `No. of Blades` / `No.of Blades`, `Motor Spec` / `Motor
   Specs`. Normalised to canonical keys in `sync.parse_page`; each new variant
   used to drop a field silently, which is how **Blade Material — present on
   all 134 ceiling fans — was never captured at all**.
13. **The three Smart Series units use a different spec sheet.** Hawk, Orbit and
   Apollo are pedestal/tower fans: no blade material, no blade count, no CFM.
   They publish Noise Level, Air Velocity, Max Air Flux and Oscillation
   instead, so they are the only fans with a decibel figure.
14. **Blade counts are free text**: `"3"`, `"5 Nos."`, `"4 x 2"` (twin motor),
   and `"56'' - 6 blades | 44''- 4 blades"` (varies by size). Taking the first
   number read *56 blades* off that last one. Normalised on load into
   `blade_counts`; 7 products list none at all.
15. **Recessed and exhaust units list a box, not a sweep** (`603 mm x 603 mm x
   190 mm`). Read as a sweep, the catalogue claimed a 7-inch fan and every
   "smallest fan" answer was wrong. Excluded on load; 9 products have no sweep.
16. **Slugs do not match product names.** Salsa lives at `/products/melody-simply-modern`
   and Victoria at `/products/monarch-classical-vintage`. Customers and Google
   both see these URLs -- worth auditing the whole catalogue.

## Next step

The tab content is stored in **Shopify metafields** (all 137 products share one
template yet render different specs). So a custom app with `read_products` can
pull this structured via the Admin API instead of scraping: sync drops from
~4 minutes to ~5 seconds, and there is no HTML parser to break on a theme change.
`sync.py` is written so that swap only replaces `fetch_products` and `parse_page`.
