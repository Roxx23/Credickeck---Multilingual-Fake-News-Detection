"""
v3_collect_fresh.py -- build a FRESH test set of recent Indian fact-checks (2025-2026).

Why: the FactDrill test split has been used for v1, v2 and v3, and v3 was designed after the
v2 test result was known. A set of claims published years after FactDrill (whose newest
article is from 2020) and collected only after the system was frozen gives a clean
"freeze, then test once" result.

Protocol (fixed before collection; nothing is changed after seeing system output):
  * Sources: publishers' own WordPress RSS feeds, newest first, paginated with ?paged=N:
      Vishvas News  -- Hindi, English, Marathi, Bengali editions
      Fact Crescendo -- Marathi, English editions
    (Probed beforehand: these embed schema.org ClaimReview JSON-LD; others did not parse.)
  * For each article: take every ClaimReview in its JSON-LD. Keep it if
      - datePublished >= 2025-01-01,
      - claimReviewed (HTML-unescaped, whitespace-collapsed) is longer than 10 characters,
      - reviewRating.alternateName maps, with the SAME normalise() used for FactDrill
        (scripts/v2_labels_and_split.py), to FALSE, MISLEADING or TRUE (SATIRE/unmapped dropped).
  * Per source, stop after MAX_PER_SOURCE kept claims, when a feed page is empty, when every
    item on a page is older than 2025-01-01, or after MAX_PAGES pages.
  * Language = the edition's language. Duplicates (same normalised claim text) are dropped,
    keeping the first seen.
  * Sample: up to N_PER_LANG claims per language, drawn with random.Random(2026) from that
    language's pool. Written to data/v2/fresh/fresh_test.csv; the script refuses to overwrite it.
  * Only the claim text, rating, date, URL and publisher are stored (no article text).
"""
import html
import json
import os
import random
import re
import sys
import time

import pandas as pd
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from v2_labels_and_split import normalise  # noqa: E402

SOURCES = [
    ("vishvas", "hi", "https://www.vishvasnews.com/feed/"),
    ("vishvas", "en", "https://www.vishvasnews.com/english/feed/"),
    ("vishvas", "mr", "https://www.vishvasnews.com/marathi/feed/"),
    ("vishvas", "bn", "https://www.vishvasnews.com/bangla/feed/"),
    ("factcrescendo", "mr", "https://marathi.factcrescendo.com/feed/"),
    ("factcrescendo", "en", "https://english.factcrescendo.com/feed/"),
]
START, MAX_PER_SOURCE, MAX_PAGES, N_PER_LANG, SEED = "2025-01-01", 250, 60, 150, 2026
OUT_DIR = os.path.join(ROOT, "data", "v2", "fresh")
OUT = os.path.join(OUT_DIR, "fresh_test.csv")
POOL = os.path.join(OUT_DIR, "fresh_pool.csv")
H = {"User-Agent": "Mozilla/5.0 (research evaluation script)"}


def get(url):
    for k in range(3):
        try:
            r = requests.get(url, timeout=30, headers=H)
            if r.status_code == 200:
                return r.text
        except requests.RequestException:
            pass
        time.sleep(2 * (k + 1))
    return None


def walk(o):
    if isinstance(o, dict):
        t = o.get("@type")
        if t == "ClaimReview" or (isinstance(t, list) and "ClaimReview" in t):
            yield o
        for v in o.values():
            yield from walk(v)
    elif isinstance(o, list):
        for v in o:
            yield from walk(v)


def claim_reviews(page):
    out = []
    for s in re.findall(r"<script[^>]*application/ld\+json[^>]*>(.*?)</script>", page, re.S):
        try:
            out += list(walk(json.loads(s.strip())))
        except ValueError:
            pass
    return out


def clean(t):
    return re.sub(r"\s+", " ", html.unescape(html.unescape(str(t or "")))).strip()


def collect(pub, lang, feed):
    kept, seen_urls = [], set()
    for page in range(1, MAX_PAGES + 1):
        xml = get(f"{feed}?paged={page}")
        items = re.findall(r"<item>.*?<link>([^<]+)</link>.*?<pubDate>([^<]+)</pubDate>", xml or "", re.S)
        if not items:
            break
        dates = [pd.to_datetime(d, utc=True, errors="coerce") for _, d in items]
        if all(d is not pd.NaT and d < pd.Timestamp(START, tz="UTC") for d in dates):
            break
        for url, _ in items:
            url = url.strip()
            if url in seen_urls:
                continue
            seen_urls.add(url)
            art = get(url)
            time.sleep(0.4)
            for cr in claim_reviews(art or ""):
                date = str(cr.get("datePublished") or "")[:10]
                rating = clean((cr.get("reviewRating") or {}).get("alternateName"))
                claim = clean(cr.get("claimReviewed"))
                label = normalise(rating) if rating else None
                if date >= START and len(claim) > 10 and label in ("FALSE", "MISLEADING", "TRUE"):
                    kept.append({"publisher": pub, "lang": lang, "date": date, "rating_raw": rating,
                                 "gold": label, "claim": claim, "url": url})
        print(f"  {pub}/{lang} page {page}: {len(kept)} kept", flush=True)
        if len(kept) >= MAX_PER_SOURCE:
            kept = kept[:MAX_PER_SOURCE]
            break
    return kept


def main():
    if os.path.exists(OUT):
        sys.exit(f"{OUT} already exists; refusing to rebuild the fresh test set.")
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []
    for pub, lang, feed in SOURCES:
        rows += collect(pub, lang, feed)
    pool = pd.DataFrame(rows)
    pool["key"] = pool.claim.str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
    pool = pool.drop_duplicates("key").drop(columns="key").reset_index(drop=True)
    pool.to_csv(POOL, index=False, encoding="utf-8-sig")
    rng = random.Random(SEED)
    parts = []
    for lang in ["hi", "en", "mr", "bn"]:
        idx = list(pool.index[pool.lang == lang])
        rng.shuffle(idx)
        parts.append(pool.loc[sorted(idx[:N_PER_LANG])])
    test = pd.concat(parts).reset_index(drop=True)
    test.insert(0, "fresh_id", range(len(test)))
    test.to_csv(OUT, index=False, encoding="utf-8-sig")
    print("pool", len(pool), pool.groupby(["lang", "gold"]).size().to_dict())
    print("test", len(test), test.groupby(["lang", "gold"]).size().to_dict())
    print("dates", test.date.min(), "to", test.date.max())


if __name__ == "__main__":
    main()
