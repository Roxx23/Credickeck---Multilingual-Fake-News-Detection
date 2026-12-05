"""
evaluate_v3_retrieval.py -- does adding a summary index improve cross-lingual claim matching?
==============================================================================================
Protocol (fixed before running):
  * Queries: the cached cross-lingual queries of evaluate_v2.py (eval_v2/<split>/queries_xling.parquet,
    column q_xling) and the same gold groups. Model: multilingual-e5-base, "query: " prefix.
  * Variants: claim     = v2 claim index only
              summary   = summary index only
              max       = per article, max(claim cosine, summary cosine)
              rrf       = reciprocal-rank fusion of the two rankings (k = 60)
    Each index is searched for the top 50; fused lists are cut to 10.
  * Selection on DEV: highest Recall@5, ties -> MRR@10 -> simpler (claim < max < rrf < summary).
  * TEST: the selected variant and the claim-only v2 baseline, run once. Metrics: R@1/5/10, MRR@10, R@5 per language.
Output: eval_v2/v3/retrieval_<split>.json
"""
import json
import os
import sys

import faiss
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import evaluate_v2 as v2  # noqa: E402
from backend import config  # noqa: E402

OUT = os.path.join(v2.OUT_ROOT, "v3")
ORDER = ["claim", "max", "rrf", "summary"]


def rankings(qv, ci, si, k=50):
    Dc, Ic = ci.search(qv, k)
    Ds, Is = si.search(qv, k)
    out = []
    for dc, ic, ds, is_ in zip(Dc, Ic, Ds, Is):
        c = {int(i): float(d) for d, i in zip(dc, ic)}
        s = {int(i): float(d) for d, i in zip(ds, is_)}
        mx = {i: max(c.get(i, -1), s.get(i, -1)) for i in set(c) | set(s)}
        rc = {i: r for r, i in enumerate(ic)}
        rs = {i: r for r, i in enumerate(is_)}
        rrf = {i: (1 / (60 + rc[i] + 1) if i in rc else 0) + (1 / (60 + rs[i] + 1) if i in rs else 0) for i in set(c) | set(s)}
        out.append({"claim": [int(i) for i in ic[:10]], "summary": [int(i) for i in is_[:10]],
                    "max": sorted(mx, key=mx.get, reverse=True)[:10], "rrf": sorted(rrf, key=rrf.get, reverse=True)[:10]})
    return out


def stats(ranks):
    r = pd.Series(ranks, dtype="float")
    return {"n": int(len(r)), "recall@1": float((r == 1).mean()), "recall@5": float((r <= 5).mean()),
            "recall@10": float(r.notna().mean()), "mrr@10": float(r.apply(lambda x: 0 if pd.isna(x) else 1 / x).mean())}


def run(split):
    from sentence_transformers import SentenceTransformer
    df, gold = v2.load_base()
    Q = pd.read_parquet(os.path.join(v2.OUT_ROOT, split, "queries_xling.parquet"))
    ci = faiss.read_index(config.INDEX_PATH)
    si = faiss.read_index(os.path.join(config.V2_DIR, "faiss_summaries_e5.index"))
    m = SentenceTransformer(config.EMBEDDER)
    m.max_seq_length = config.EMBED_MAX_SEQ
    qv = m.encode([config.EMBED_PREFIX + q for q in Q.q_xling], normalize_embeddings=True, convert_to_numpy=True).astype("float32")
    R = rankings(qv, ci, si)
    res = {}
    for var in ORDER:
        ranks = [next((k + 1 for k, d in enumerate(r[var]) if d in gold[row]), None) for r, row in zip(R, Q.row_id)]
        res[var] = stats(ranks)
        res[var]["by_language_recall@5"] = {lang: float(pd.Series([x for x, l in zip(ranks, Q.lang) if l == lang], dtype="float").le(5).mean())
                                            for lang in sorted(set(Q.lang))}
    return res, Q


def main(split):
    os.makedirs(OUT, exist_ok=True)
    marker = os.path.join(OUT, f"retrieval_{split}.json")
    if split == "test" and os.path.exists(marker):
        sys.exit("test already run once")
    res, Q = run(split)
    if split == "dev":
        best = max(ORDER, key=lambda v: (res[v]["recall@5"], res[v]["mrr@10"], -ORDER.index(v)))
        res["selected"] = best
    else:
        sel = json.load(open(os.path.join(OUT, "retrieval_dev.json")))["selected"]
        res = {"selected": sel, "claim": res["claim"], sel: res[sel]}
    res["n_by_language"] = Q.lang.value_counts().to_dict()
    with open(marker, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
