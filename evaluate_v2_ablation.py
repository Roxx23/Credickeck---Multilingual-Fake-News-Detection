"""
evaluate_v2_ablation.py -- which of the v2 stance fixes matter? (DEV split only)
================================================================================
Protocol (fixed before running; the test split is NOT used):
  * Claims: the 428 dev claims of `evaluate_v2.py veracity --split dev`, with their cached
    retrieval and re-ranker scores (eval_v2/dev/evidence_cache.json, own fact-check withheld).
  * Configuration: the one selected on dev and written to backend/config.py
    (re-ranker on, match threshold 0.88, stance threshold 0.5). Nothing is re-tuned.
  * Only the NLI evidence text / input order changes; the matched-fact-check path is untouched.
    Variants (same multilingual NLI model in all):
      v2                : premise = last 4 substantive sentences of the article (conclusion), hypothesis = claim
      reversed_order    : premise = claim, hypothesis = conclusion sentence      (v1's input order)
      summary_evidence  : premise = sentences of the summary (first 2 sentences of the investigation), hypothesis = claim
                          (v1's evidence text)
      v1_style          : reversed order AND summary evidence (both v1 choices)
  * Metrics: overall accuracy and macro-F1 on all 428 claims, and accuracy on the claims routed to the
    NLI path; per-variant prediction counts. No bootstrap (dev only, descriptive).
Output: eval_v2/dev/ablation.json
"""
import json
import os
import sys
import time
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import evaluate_v2 as v2  # noqa: E402
from backend import config  # noqa: E402
from backend import stance_ml as sm  # noqa: E402
from backend.retrieval import docs_df  # noqa: E402
from backend.verdict import matched_rating, select_evidence  # noqa: E402

CFG = (config.USE_RERANKER, config.MATCH_THRESHOLD, config.STANCE_THRESHOLD)


def summary_sentences(idx):
    s = str(docs_df.iloc[idx]["summary"] or "")
    sents = [x.strip() for x in sm._SENT_SPLIT.split(s) if x and len(x.strip()) >= 20]
    return sents or ([s.strip()] if s.strip() else [])


def conclusion(idx):
    row = docs_df.iloc[idx]
    return sm.conclusion_sentences({"full_text": row["full_text"], "summary": row["summary"]})


def scores(claim, sents, reverse):
    if not sents:
        return {"p_support": 0.0, "p_contradict": 0.0, "sent_support": "", "sent_contradict": ""}
    nli = sm.get_nli()
    pairs = [(claim, s) for s in sents] if reverse else [(s, claim) for s in sents]
    probs = sm._softmax(np.atleast_2d(nli.predict(pairs)))
    pe, pc = probs[:, sm._label_idx["entailment"]], probs[:, sm._label_idx["contradiction"]]
    return {"p_support": float(pe.max()), "p_contradict": float(pc.max()), "sent_support": "", "sent_contradict": ""}


VARIANTS = {"reversed_order": (conclusion, True), "summary_evidence": (summary_sentences, False),
            "v1_style": (summary_sentences, True)}


def main():
    recs = json.load(open(os.path.join(v2.OUT_ROOT, "dev", "evidence_cache.json"), encoding="utf-8"))
    g = [r["gold"] for r in recs]
    preds = {"v2": [v2.predict(r, *CFG) for r in recs]}
    nli_rows = [j for j, p in enumerate(preds["v2"]) if p[1] == "nli"]
    print(f"{len(recs)} dev claims, {len(nli_rows)} on the NLI path", flush=True)
    for name, (text_fn, reverse) in VARIANTS.items():
        t0 = time.time()
        out = []
        for j, r in enumerate(recs):
            if j not in set(nli_rows):
                out.append(preds["v2"][j])
                continue
            pos = [dict(x, _j=k) for k, x in enumerate(r["retrieved"])]
            sel = [e["_j"] for e in select_evidence(pos, r["rerank"] if CFG[0] else None)]
            nli = list(r["nli"])
            for k in sel:
                nli[k] = scores(r["query"], text_fn(r["retrieved"][k]["idx"]), reverse)
            out.append(v2.predict(dict(r, nli=nli), *CFG))
        preds[name] = out
        print(f"  {name} done in {(time.time() - t0) / 60:.1f} min", flush=True)
    res = {"split": "dev", "n": len(recs), "n_nli_path": len(nli_rows),
           "config": {"use_reranker": CFG[0], "match_threshold": CFG[1], "stance_threshold": CFG[2]}, "variants": {}}
    for name, pr in preds.items():
        p = [x[0] for x in pr]
        res["variants"][name] = {
            "accuracy": v2.accuracy(g, p), "macro_f1": v2.macro_f1(g, p),
            "nli_path_accuracy": v2.accuracy([g[j] for j in nli_rows], [p[j] for j in nli_rows]),
            "nli_path_pred_counts": dict(Counter(p[j] for j in nli_rows)),
            "per_class_f1": {c: v2.prf(g, p, c)["f1"] for c in v2.CLASSES}}
    with open(os.path.join(v2.OUT_ROOT, "dev", "ablation.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
