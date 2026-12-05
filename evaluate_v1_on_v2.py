"""
evaluate_v1_on_v2.py -- the v1 pipeline on the v2 test protocol
================================================================

Purpose: a like-for-like veracity comparison. v1 and v2 are scored on the SAME
claims, with the SAME gold labels and the SAME 'unseen' rule. Protocol fixed
before any v1-on-v2 result was computed:

  Claims  = exactly the rows evaluate_v2.py `veracity --split test` uses
            (split == test, label_v2 in {FALSE, MISLEADING, TRUE}, claim > 10 chars),
            query = evaluate_v2.make_query(claim).
  Unseen  = the claim's gold group (evaluate_v2.load_base: same normalised claim
            or summary) is removed from the retrieved candidates.
  Metrics = evaluate_v2.metrics (accuracy, macro-F1 over the 3 classes,
            per-class P/R/F1, coverage, confusion, 1000-sample bootstrap CI, seed 0).

v1 pipeline (the original app, as re-implemented in evaluate_credicheck.py, which
was used for the v1 evaluation; the v1 backend/ code itself is no longer on this branch):
  1. translate the query to English (NLLB-200-distilled-600M instead of Google
     Translate, which is rate-limited here -- same as the v1 evaluation)
  2. all-mpnet-base-v2 -> data/faiss_index.bin, top 5 (after removing the gold group)
  3. ms-marco-MiniLM-L-6-v2 re-ranks on `summary`, keeps top 3
  4. nli-deberta-base on (claim_en, sentence) for each sentence of the translated
     summary; per fact-check keep the single most confident sentence
  5. v1 aggregation: best confidence < 60 -> "USE_ML_MODEL"; else majority vote
v1's verdict-to-label mapping: FAKE -> FALSE, MISLEADING -> MISLEADING,
TRUE -> TRUE, UNVERIFIED / USE_ML_MODEL -> ABSTAIN (counted as wrong).
"USE_ML_MODEL" is ABSTAIN in the main result because the v1 app displayed that
string and had no model wired in. A secondary, clearly labelled variant replaces
it with the TF-IDF baseline prediction (as evaluate_credicheck.py did).

Output: eval_v2/test/v1_on_v2.json, v1_on_v2_per_claim.csv
"""
import json
import os
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import evaluate_credicheck as v1  # noqa: E402
import evaluate_v2 as v2  # noqa: E402
from backend import config  # noqa: E402

PRED_MAP_V1 = {"FAKE": "FALSE", "MISLEADING": "MISLEADING", "TRUE": "TRUE"}
RETRIEVE_K, RERANK_N = 5, 3   # v1 app values


def main():
    import faiss
    from sentence_transformers import CrossEncoder, SentenceTransformer

    df, gold = v2.load_base()
    full = pd.read_parquet(config.PARQUET_PATH, columns=["summary"]).reset_index(drop=True)
    summ = full["summary"].fillna("").astype(str).tolist()
    rows = [i for i in range(len(df)) if df.split[i] == "test" and df.label_v2[i] in v2.CLASSES
            and len(df.claim[i].strip()) > 10]
    limit = int(os.environ.get("V1V2_SMOKE_LIMIT", "0"))   # smoke test only; outputs get a _smoke suffix
    sfx = "_smoke" if limit else ""
    if limit:
        rows = rows[:limit]
    print(f"{len(rows)} test claims", flush=True)

    index = faiss.read_index(os.path.join(config.DATA_DIR, "faiss_index.bin"))
    emb = SentenceTransformer(v1.MPNET)
    reranker = CrossEncoder(v1.RERANKER)
    nli = CrossEncoder(v1.NLI_MODEL)
    tr = v1.Translator(enabled=True, backend="nllb")

    out_d = v2.outdir("test")
    recs, t0 = [], time.time()
    for n, i in enumerate(rows, 1):
        q = v2.make_query(df.claim[i])
        q_en = tr.to_english(q)
        g = gold[i]
        _, I = index.search(emb.encode([q_en]).astype("float32"), RETRIEVE_K + len(g) + 5)
        pool = [int(d) for d in I[0] if d != -1 and int(d) not in g][:RETRIEVE_K]
        if pool:
            sc = reranker.predict([[q_en, summ[d][:1024]] for d in pool])
            ev = [pool[j] for j in sorted(range(len(pool)), key=lambda j: float(sc[j]), reverse=True)[:RERANK_N]]
        else:
            ev = []
        stances = []
        for d in ev:
            sents = v1.split_sentences(tr.to_english(summ[d]))
            probs = v1.softmax(np.atleast_2d(nli.predict([(q_en, s) for s in sents])))
            best = None
            for s, p in zip(sents, probs):
                conf = float(p.max()) * 100
                if best is None or conf > best["conf"]:
                    best = {"stance": v1.NLI_LABELS[int(np.argmax(p))], "conf": conf}
            stances.append(best)
        raw, conf = v1.aggregate_verdict(stances)
        recs.append({"row_id": i, "lang": v2.detect(q), "gold": df.label_v2[i], "raw": raw,
                     "conf": round(conf, 1), "pred": PRED_MAP_V1.get(raw, "ABSTAIN"),
                     "evidence": ev, "query": q[:200]})
        if n % 25 == 0:
            el = time.time() - t0
            print(f"  {n}/{len(rows)}  ({el / 60:.1f} min, ~{el / n * (len(rows) - n) / 60:.1f} min left)", flush=True)

    g = [r["gold"] for r in recs]
    p = [r["pred"] for r in recs]
    # secondary variant: USE_ML_MODEL -> TF-IDF baseline (trained on dev, as in evaluate_v2 test)
    dev_lab = df[(df.split == "dev") & df.label_v2.isin(v2.CLASSES) & (df.claim.str.strip().str.len() > 10)]
    tf = v2.tfidf_preds([v2.make_query(c) for c in dev_lab.claim], dev_lab.label_v2.tolist(), [r["query"] for r in recs])
    p_fb = [tf[j] if r["raw"] == "USE_ML_MODEL" else r["pred"] for j, r in enumerate(recs)]

    res = {"split": "test", "n": len(recs), "gold_counts": dict(Counter(g)),
           "translator": {"backend": "nllb", "model": v1.NLLB_MODEL, "calls": tr.calls, "failures": tr.failures},
           "v1_unseen": v2.metrics(g, p),
           "v1_raw_verdict_counts": dict(Counter(r["raw"] for r in recs)),
           "v1_unseen_use_ml_model_as_tfidf": v2.metrics(g, p_fb)}
    res["v1_unseen"]["by_language"] = {lang: {"n": len(ix), "accuracy": v2.accuracy([g[j] for j in ix], [p[j] for j in ix])}
                                       for lang in sorted(set(r["lang"] for r in recs))
                                       for ix in [[j for j, r in enumerate(recs) if r["lang"] == lang]]}
    pd.DataFrame([{k: v for k, v in r.items()} | {"tfidf": t} for r, t in zip(recs, tf)]).to_csv(
        os.path.join(out_d, f"v1_on_v2_per_claim{sfx}.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(out_d, f"v1_on_v2{sfx}.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False, default=str)
    print(json.dumps(res, indent=2, default=str)[:5000])


if __name__ == "__main__":
    main()
