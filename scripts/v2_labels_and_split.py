"""
v2 step 1: improved labels + frozen dev/test split.

Writes (never overwrites the v1 files):
  data/v2/labels_v2.parquet  one row per fact-base row:
        row_id, rating_raw, label_v2, label_source, split
  data/v2/split_meta.json    seed, group counts, label counts per split

label_v2 comes ONLY from an explicit, publisher-structured rating in the article
text (e.g. BOOM "Fact Check : False", Newschecker "Result: Misleading",
Fact Crescendo "We categorise the story as FALSE"). Rows without one are left
unlabelled (label_v2 = None) instead of being guessed by keyword matching.

Split: rows that share a normalised claim OR summary are put in the same group
(so near-identical fact-checks cannot leak between dev and test), then groups
are shuffled with a fixed seed: 30% dev (for tuning), 70% test (touched once).
"""
import json
import os
import random
import re
from collections import Counter

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("CREDICHECK_DATA_DIR", os.path.join(ROOT, "data"))
OUT = os.path.join(DATA, "v2")
SEED = 2026
DEV_FRAC = 0.30

PATTERNS = [
    ("boom_fact_check", r"Fact\s*Check\s*:\s*([A-Za-z][A-Za-z ]{1,30}?)(?=\s*(?:$|Next Story|\.|Claim|\|))"),
    ("result_field", r"Result\s*[:\-–]\s*([A-Za-z][A-Za-z ]{1,25}?)(?=\s*(?:$|\.|Our|Sources?|\|))"),
    ("categorise", r"categori[sz]e (?:the|this) (?:story|claim|post|news) as ([A-Z][A-Za-z ]{1,25}?)(?=[\.\s]*$|\.)"),
    ("rating_field", r"\bRating\s*[:\-–]\s*([A-Za-z][A-Za-z ]{1,25}?)(?=\s*(?:$|\.|\|))"),
]

# raw rating (lower-case, first words) -> normalised label. Order matters.
def normalise(raw):
    r = re.sub(r"\s+", " ", raw.strip().lower())
    if re.match(r"^(partially|partialy|partly|half)\b", r) or r.startswith("first claim is true"):
        return "MISLEADING"
    if re.match(r"^(misleading|misleding|misplaced context|missing context|misattributed|"
                r"old (video|image|photo|news)|false connection|false context|exaggerat)", r):
        return "MISLEADING"
    if re.match(r"^(false|fake|hoax|fabricated|photoshopped|manipulated|scam|wrong|incorrect)", r):
        return "FALSE"
    if re.match(r"^(true|real|correct|accurate)\b", r):
        return "TRUE"
    if r.startswith("satire"):
        return "SATIRE"
    return None


def norm_key(t):
    return re.sub(r"\s+", " ", str(t).strip().lower())


def main():
    os.makedirs(OUT, exist_ok=True)
    df = pd.read_parquet(os.path.join(DATA, "fact_base_clean.parquet"),
                         columns=["claim", "summary", "full_text"]).reset_index(drop=True)
    text = df["full_text"].fillna("")

    raw = pd.Series([None] * len(df), dtype=object)
    src = pd.Series([None] * len(df), dtype=object)
    for name, pat in PATTERNS:
        m = text.str.extract(pat)[0]
        upd = raw.isna() & m.notna()
        raw[upd] = m[upd].str.strip()
        src[upd] = name
    label = raw.map(lambda r: normalise(r) if isinstance(r, str) else None)
    src[label.isna()] = None

    # ---- grouped split (union-find over shared claim / summary) ----
    parent = list(range(len(df)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for col in ["claim", "summary"]:
        first = {}
        for i, t in enumerate(df[col].fillna("")):
            k = norm_key(t)
            if len(k) <= 10:
                continue
            if k in first:
                parent[find(i)] = find(first[k])
            else:
                first[k] = i
    groups = {}
    for i in range(len(df)):
        groups.setdefault(find(i), []).append(i)
    gids = sorted(groups)
    random.Random(SEED).shuffle(gids)
    n_dev_target = int(DEV_FRAC * len(df))
    split = [None] * len(df)
    n_dev = 0
    for g in gids:
        s = "dev" if n_dev < n_dev_target else "test"
        for i in groups[g]:
            split[i] = s
        if s == "dev":
            n_dev += len(groups[g])

    out = pd.DataFrame({"row_id": range(len(df)), "rating_raw": raw, "label_v2": label,
                        "label_source": src, "split": split})
    out.to_parquet(os.path.join(OUT, "labels_v2.parquet"), index=False)

    meta = {
        "seed": SEED, "dev_frac": DEV_FRAC, "n_rows": len(df), "n_groups": len(groups),
        "split_counts": dict(Counter(split)),
        "label_v2_counts": {s: dict(Counter(out.loc[out.split == s, "label_v2"].fillna("UNLABELLED")))
                            for s in ("dev", "test")},
        "label_source_counts": dict(Counter(out["label_source"].dropna())),
        "unmapped_raw_ratings": dict(Counter(out.loc[out.rating_raw.notna() & out.label_v2.isna(),
                                                     "rating_raw"].str.lower()).most_common(30)),
    }
    with open(os.path.join(OUT, "split_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
