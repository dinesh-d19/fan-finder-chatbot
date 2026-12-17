"""Keeping the catalog current.

Design notes that matter:

* Never crawl at question time. A full rebuild is ~137 page loads; Shopify
  throttles bursts (it served plain error pages when hit 12x in a row), so the
  crawler is deliberately slow and the bot always reads a prebuilt snapshot.
* products.json is authoritative for what EXISTS, and costs one request. Poll it
  often to catch additions/removals; do the expensive page crawl on a schedule.
* A theme change can silently break the HTML parsing and produce a catalog where
  no fan has a pull chain. So a snapshot is VALIDATED before it goes live, and a
  failed build keeps serving the previous one.
"""

from __future__ import annotations

import html as htmllib
import gzip
import io
import json
import random
import re
import os
import shutil
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from catalog import motor_is_bldc

DATA = Path(__file__).parent / "data"
CATALOG = DATA / "catalog.json"
STATE = DATA / "sync_state.json"
STORE = "https://example-fans.com"
# Say who we are. This used to claim to be Chrome 120, and the store's bot
# protection answers a "Chrome" whose connection plainly is not Chrome with
# 429 local_rate_limited -- every nightly sync and every half-hourly check
# from acme-server failed that way from Oct 25 to Nov 12. The same request
# with an honest name gets 200.
UA = "FanIQ-catalogue-sync/1.0 (Acme internal; +https://example-fans.com)"

# A page that parses to fewer fields than this is a throttle/error page.
MIN_PAGE_BYTES = 50_000


def _get(url: str, timeout: int = 30, tries: int = 3) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            # A 429 says how long to wait. Waiting it out beats failing the
            # whole run on the first request, which is what products.json did.
            if e.code != 429 or attempt == tries - 1:
                raise
            try:
                wait = float(e.headers.get("Retry-After") or 0)
            except ValueError:
                wait = 0
            time.sleep(min(max(wait, 10 * (attempt + 1)), 120))
    raise RuntimeError("unreachable")


def fetch_products(timeout: int = 30, tries: int = 3) -> list[dict]:
    """Authoritative list of what exists. ~3 requests, ~2 seconds."""
    out, page = [], 1
    while True:
        data = json.loads(_get(f"{STORE}/products.json?limit=250&page={page}",
                               timeout=timeout, tries=tries))
        batch = data.get("products", [])
        if not batch:
            break
        out.extend(batch)
        page += 1
        if page > 10:
            break
    return [p for p in out if "hidden-product" not in p.get("tags", [])]


# --- page parsing -------------------------------------------------------------

def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", htmllib.unescape(re.sub(r"<[^>]+>", " ", s))).strip()


def _tab(page: str, tid: str) -> str:
    m = re.search(
        r'<div id="%s" class="tabContent[^"]*">(.*?)'
        r'(?=<div id="(?:overview|features|specs|accessories|manufacturedby)"|</section>)' % tid,
        page, re.S)
    return m.group(1) if m else ""


def _cards(block: str, cls: str) -> list[str]:
    return [_clean(x) for x in re.findall(r'<div class="%s">.*?<h5>(.*?)</h5>' % cls, block, re.S)]


def image_ground(url: str) -> str:
    """The flat colour a product shot sits on, as #rrggbb.

    The shots are not on white: 121 of 137 use one of two tints (a warm
    #F9F4EE or a cool #F5F6F8), and seven variants exist in all. On a pure
    white card that ground shows as a tinted rectangle behind the fan --
    `mix-blend-mode: multiply` cannot remove it, because multiplying against
    white returns the source unchanged. Painting the image's own container in
    its own ground makes it vanish instead.
    """
    try:
        from PIL import Image          # optional: only the crawler needs it
    except ImportError:
        return ""
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=20) as r:
            im = Image.open(io.BytesIO(r.read())).convert("RGB")
        w, h = im.size
        px = im.load()
        corners = [px[3, 3], px[w - 4, 3], px[3, h - 4], px[w - 4, h - 4]]
        # all four corners must agree, or it is not a flat ground
        if len(set(corners)) != 1:
            return ""
        return "#%02x%02x%02x" % corners[0]
    except Exception:
        return ""


def parse_page(page: str, product: dict) -> dict:
    overview = _tab(page, "overview")

    def after(label: str) -> list[str]:
        m = re.search(r"<h4>\s*%s\s*</h4>\s*<p>(.*?)</p>" % label, overview, re.S | re.I)
        return [x.strip() for x in _clean(m.group(1)).split(",") if x.strip()] if m else []

    feats = _cards(_tab(page, "features"), "features_card")
    accs = _cards(_tab(page, "accessories"), "accessories_card")

    # Shopify spec labels drift between products: "Blade Colours" / "Blade
    # Colour" / "Blade Colors", "No. of Blades" / "No.of Blades", "Motor Spec"
    # / "Motor Specs". Normalise to one canonical key rather than guessing at
    # call sites -- "Blade Material" is on every product and was being dropped
    # entirely because nothing looked for it.
    SPEC_ALIASES = {
        "blade material": "blade_material",
        "blade colour": "blade_colour",
        "blade color": "blade_colour",
        "housing": "housing",
        "no of blades": "blades",
        "number of blades": "blades",
        "motor spec": "motor",
        "motor specification": "motor",
        "light kit": "light_kit",
        "light kit in variant": "light_kit",
        "height": "height",
        "airflow": "airflow",
        "air flow": "airflow",
        # The Smart Series (Hawk, Orbit, Apollo) are pedestal/tower units with
        # a different spec sheet entirely -- no blade material or CFM, but they
        # DO publish noise and air velocity, which we were discarding and then
        # telling customers we had no noise figure.
        "colour": "blade_colour",
        "noise level": "noise_level",
        "air velocity": "air_velocity",
        "max air flux": "air_flux",
        "oscillation": "oscillation",
    }

    def canon_label(raw: str) -> str:
        k = _clean(raw).lower()
        k = k.replace(".", " ").replace(":", " ")
        k = re.sub(r"\s+", " ", k).strip()
        k = k.replace("colors", "colour").replace("color", "colour")
        k = k.replace("colours", "colour")
        k = re.sub(r"\bnos?\b", "no", k)
        if k.endswith("s") and k[:-1] in SPEC_ALIASES:
            k = k[:-1]
        return k

    specs: dict[str, str] = {}
    for tr in re.findall(r"<tr>(.*?)</tr>", _tab(page, "specs"), re.S):
        tds = re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)
        if len(tds) == 2 and _clean(tds[0]):
            key = canon_label(tds[0])
            field = SPEC_ALIASES.get(key)
            if field:
                specs[field] = _clean(tds[1])
            specs.setdefault(key, _clean(tds[1]))   # keep the raw label too

    blob = " ".join(feats + accs + list(specs) + list(specs.values())).lower()
    prices = [float(v["price"]) for v in product["variants"]]

    def opts(i: str) -> str:
        return "; ".join(sorted({v.get(i) or "" for v in product["variants"]} - {""}))

    def clean_colour(s: str) -> str:
        # variant labels arrive as "Blades : Matte White"
        s = re.sub(r"^\s*blades?\s*[:\-]\s*", "", str(s or ""), flags=re.I)
        return re.sub(r"\s+", " ", s).strip(" .")

    # The full colour x size x wattage matrix. Flattening it loses which
    # colours a given size actually comes in -- Grandmaster's 48" is Matte
    # Black only, while the larger sweeps add Matte White.
    variants = [{
        "colour": clean_colour(v.get("option1")),
        "sweep": (v.get("option2") or "").strip(),
        "watt": (v.get("option3") or "").strip(),
        "price": float(v["price"]),
    } for v in product["variants"]]

    images = product.get("images") or []
    image = images[0]["src"] if images else ""
    if image:  # Shopify resizes on the fly; a 400px card image keeps it light
        image = re.sub(r"\.(jpg|jpeg|png|webp)", r"_400x.\1", image, count=1)

    return dict(
        handle=product["handle"], title=product["title"], type=product.get("product_type", ""),
        # Kept from products.json: "what's new" is derived from this, and a
        # rebuild that dropped it silently emptied that answer.
        published_at=product.get("published_at") or product.get("created_at") or "",
        image=image, image_bg=_ground(image),
        url=f"{STORE}/products/{product['handle']}",
        price_min=min(prices), price_max=max(prices),
        sweeps=opts("option2"), colors=opts("option1"), watts=opts("option3"),
        variants=variants,
        rooms="; ".join(after("Best suited for")),
        moodboards="; ".join(after("Moodboards")),
        features="; ".join(feats), accessories="; ".join(accs),
        has_pullchain=bool(re.search(r"pull ?chain", blob)),
        remote=("optional" if re.search(r"remote[^;]{0,40}(can be integrated|optional)", blob)
                else "included" if "remote" in blob else "none"),
        light=("optional" if re.search(r"optional[^;]{0,40}(led|light)", blob)
               else "included" if re.search(r"led|light kit", blob) else "none"),
        # Same rule the catalogue applies on load; see motor_is_bldc().
        is_bldc=motor_is_bldc(product["title"], specs.get("motor", ""),
                              bool(re.search(r"bldc|\bdc motor\b", blob))),
        summer_winter=bool(re.search(r"summer[/ ]winter|summer and winter", blob)),
        blades=specs.get("blades", ""), airflow=specs.get("airflow", ""),
        motor=specs.get("motor", ""),
        light_kit=specs.get("light_kit", ""),
        blade_colour=specs.get("blade_colour", ""),
        # Present on every product page and never captured until now, which is
        # why "what are Phoenix's blades made of" had no answer.
        blade_material=specs.get("blade_material", ""),
        noise_level=specs.get("noise_level", ""),
        air_velocity=specs.get("air_velocity", ""),
        air_flux=specs.get("air_flux", ""),
        oscillation=specs.get("oscillation", ""),
        housing=specs.get("housing", ""),
        height=specs.get("height", ""),
    )


# --- validation ---------------------------------------------------------------

def validate(rows: list[dict], previous: list[dict] | None) -> list[str]:
    """Return a list of problems. Non-empty means DO NOT publish."""
    problems = []
    if len(rows) < 50:
        problems.append(f"only {len(rows)} products parsed")
    if previous and len(rows) < 0.9 * len(previous):
        problems.append(f"product count fell {len(previous)} -> {len(rows)}")

    def fill(field) -> float:
        return sum(1 for r in rows if r.get(field)) / max(len(rows), 1)

    for field, floor in (("blades", 0.85), ("airflow", 0.85), ("accessories", 0.90),
                         ("rooms", 0.85), ("published_at", 0.95), ("sweeps", 0.85),
                         ("image", 0.95), ("blade_material", 0.90),
                         ("blade_colour", 0.85), ("motor", 0.85)):
        if fill(field) < floor:
            problems.append(f"{field} filled on only {fill(field):.0%} of products (expected >={floor:.0%})")

    # Canaries: real products whose values we have confirmed by hand.
    canaries = {
        "elegance": {"has_pullchain": True, "remote": "optional", "light": "included"},
        "chakra-exotic-fandelier": {"has_pullchain": False, "light": "included"},
    }
    by_handle = {r["handle"]: r for r in rows}
    for handle, expect in canaries.items():
        row = by_handle.get(handle)
        if not row:
            problems.append(f"canary product missing: {handle}")
            continue
        for k, v in expect.items():
            if row[k] != v:
                problems.append(f"canary {handle}.{k} = {row[k]!r}, expected {v!r}")
    return problems


# --- build --------------------------------------------------------------------

# Product pages, kept between runs. Specs, features and rooms change rarely;
# prices and variants change often but come from products.json, which is one
# request. Crawling all 137 pages every night is what got the office IP
# throttled -- the store answers 429 with retry-after: 60 after a burst.
PAGES = DATA / "pages"
PAGE_INDEX = PAGES / "index.json"
# Pages fetched per run. New and edited products come first, then the
# stalest, so the whole catalogue is re-read every few nights.
MAX_PAGES_PER_RUN = 40
# Product fields that come from products.json, not the page. A product whose
# page cannot be read keeps its last specs but takes these fresh.
PRODUCT_FIELDS = ("title", "type", "published_at", "image", "image_bg", "url",
                  "price_min", "price_max", "sweeps", "colors", "watts", "variants")

_grounds: dict[str, str] = {}


def _ground(image: str) -> str:
    """image_ground(), once per image URL rather than once per run."""
    if image not in _grounds:
        _grounds[image] = image_ground(image) if image else ""
    return _grounds[image]


def _page_index() -> dict:
    try:
        return json.loads(PAGE_INDEX.read_text())
    except (OSError, ValueError):
        return {}


def _cached_page(handle: str) -> str:
    try:
        return gzip.decompress((PAGES / f"{handle}.html.gz").read_bytes()).decode()
    except OSError:
        return ""


def _fetch_page(handle: str) -> str:
    """One product page, or "" if the store will not give it to us now."""
    for attempt in range(2):
        try:
            page = _get(f"{STORE}/products/{handle}", tries=2)
            if len(page) > MIN_PAGE_BYTES and "tabBtn" in page:
                return page
        except Exception:
            pass
        time.sleep(5 + attempt * 5)
    return ""


def build(delay: float = 3.0, progress=print,
          max_pages: int = MAX_PAGES_PER_RUN) -> tuple[bool, list[str]]:
    """Rebuild from products.json plus product pages, validate, swap atomically.

    Only new, edited and stalest pages are downloaded; the rest are re-read
    from the page cache with today's prices. If the store starts refusing,
    stop asking -- three refusals in a row end the crawl for this run, and
    every product still gets a row from its cached page or its last row.
    """
    products = fetch_products()
    progress(f"products.json: {len(products)} products")
    previous = json.loads(CATALOG.read_text()) if CATALOG.exists() else None
    prev_by = {r["handle"]: r for r in previous or []}
    for r in previous or []:
        if r.get("image"):
            _grounds.setdefault(r["image"], r.get("image_bg", ""))
    index = _page_index()
    PAGES.mkdir(exist_ok=True)

    def priority(p: dict) -> tuple:
        h, meta = p["handle"], index.get(p["handle"])
        if h not in prev_by:
            return (0, "")                              # new product
        if not meta:
            return (1, "")                              # never cached
        if meta.get("updated_at") != p.get("updated_at"):
            return (2, "")                              # edited since
        return (3, meta.get("fetched_at", ""))          # stalest first

    wanted = {p["handle"] for p in sorted(products, key=priority)[:max_pages]}

    rows, failed, carried, fetched = [], [], [], 0
    refusals, stopped = 0, False
    for p in products:
        h, page = p["handle"], ""
        if h in wanted and not stopped:
            page = _fetch_page(h)
            if page:
                fetched, refusals = fetched + 1, 0
                (PAGES / f"{h}.html.gz").write_bytes(gzip.compress(page.encode()))
                index[h] = {"updated_at": p.get("updated_at"),
                            "fetched_at": datetime.now(timezone.utc).isoformat()}
            else:
                refusals += 1
                if refusals >= 3:
                    stopped = True
                    progress("  the store is refusing pages -- stopping the "
                             "crawl for this run, using cached pages")
            time.sleep(delay + random.random())
        page = page or _cached_page(h)
        if page:
            rows.append(parse_page(page, p))
        elif h in prev_by:
            # Last known specs, today's prices.
            fresh = parse_page("", p)
            rows.append({**prev_by[h], **{k: fresh[k] for k in PRODUCT_FIELDS
                                          if k in fresh}})
            carried.append(h)
        else:
            failed.append(h)
    PAGE_INDEX.write_text(json.dumps(index, indent=1))
    progress(f"  pages fetched {fetched}, from cache "
             f"{len(rows) - fetched - len(carried)}, carried over {len(carried)}")

    if failed:
        progress(f"  could not fetch {len(failed)}: {failed[:5]}")

    previous = json.loads(CATALOG.read_text()) if CATALOG.exists() else None
    problems = validate(rows, previous)
    if problems:
        progress("VALIDATION FAILED — keeping the previous catalog:")
        for p_ in problems:
            progress(f"  - {p_}")
        return False, problems

    # Atomic swap: write beside the target, back up, then rename.
    tmp = CATALOG.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rows, indent=1))
    if CATALOG.exists():
        shutil.copy2(CATALOG, CATALOG.with_suffix(".json.bak"))
    tmp.replace(CATALOG)
    STATE.write_text(json.dumps({
        "synced_at": datetime.now(timezone.utc).isoformat(),
        "products": len(rows), "failed": failed, "carried_over": carried,
    }, indent=1))
    progress(f"published {len(rows)} products")
    notify_bot()
    return True, []


def notify_bot(url: str = "") -> bool:
    """Ask the running service to re-read the snapshot.

    Without this a published catalogue sat on disk until the next restart:
    the bot loads it once at import. A sync that the bot never picks up is
    the same as no sync at all.
    """
    url = url or os.environ.get("ACME_BOT_URL", "http://127.0.0.1:8077")
    try:
        req = urllib.request.Request(f"{url}/reload", data=b"", method="POST")
        with urllib.request.urlopen(req, timeout=30) as r:
            json.loads(r.read())
        return True
    except Exception as e:
        print(f"  could not reach the bot to reload ({e}); "
              f"it will pick this up on next restart")
        return False


def membership_check() -> dict:
    """Cheap poll (~1 request): what was added or removed since the snapshot?"""
    live = {p["handle"] for p in fetch_products()}
    have = {r["handle"] for r in json.loads(CATALOG.read_text())}
    return {"added": sorted(live - have), "removed": sorted(have - live)}


# --- live prices --------------------------------------------------------------

_price_cache: dict = {"at": 0.0, "by_handle": {}}


def live_prices(ttl: int = 300) -> dict[str, float]:
    """Fresh prices for the handful of products actually being shown."""
    if time.time() - _price_cache["at"] > ttl:
        # This runs INSIDE a customer's request, so it gets one quick try and
        # never waits out a 429 -- the sync's patience belongs to the sync.
        # A failure is remembered like a success: before, nothing was
        # recorded, so every question re-tried the store and waited on it.
        _price_cache["at"] = time.time()
        try:
            _price_cache["by_handle"] = {
                p["handle"]: min(float(v["price"]) for v in p["variants"])
                for p in fetch_products(timeout=5, tries=1)
            }
        except Exception:
            pass  # keep serving snapshot prices rather than failing the answer
    return _price_cache["by_handle"]


if __name__ == "__main__":
    import sys

    if "--check" in sys.argv:
        delta = membership_check()
        print(json.dumps(delta, indent=1))
        # A product appearing or disappearing is exactly when the snapshot is
        # wrong in the way that matters, so rebuild straight away rather than
        # waiting for the nightly run.
        if delta["added"] or delta["removed"]:
            print("membership changed -- running a full rebuild")
            ok, _ = build()
            sys.exit(0 if ok else 1)
    else:
        ok, _ = build()
        sys.exit(0 if ok else 1)
