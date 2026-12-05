"""
evaluate_xfact.py -- external test of CrediCheck v2 on X-Fact (Indian-language claims)
=====================================================================================
Why: FactDrill has almost no claims rated True, so v2's behaviour on true claims could not be
measured. X-Fact (Gupta & Srikumar, ACL 2021; MIT licence) contains Indian-language claims
rated true by their publisher.

Protocol (fixed before any X-Fact result was computed):
  * Test data: every claim in X-Fact's official in-domain test split (data/x-fact/test.all.tsv)
    whose language is an Indian language (this gives Hindi and Tamil). No sampling.
  * Label mapping: true -> TRUE; false, mostly false -> FALSE; partly true/misleading -> MISLEADING;
    any other label (e.g. other, complicated) -> excluded.
  * Systems: CrediCheck v2 (rules) and v3 (learned combiner, data/v2/verdict_v3.json), both with the
    settings chosen on the FactDrill dev split; nothing re-tuned. Evidence (top-5 retrieval, re-ranking,
    NLI on the 3 selected fact-checks) is computed once per claim exactly as backend/verdict.py does,
    and both decision rules are applied to it. The claim is used as written.
    The fact-check index is still FactDrill, so most X-Fact claims have no matching fact-check.
  * Prediction mapping as in evaluate_v2: FAKE->FALSE, MISLEADING->MISLEADING, TRUE->TRUE,
    UNVERIFIED->ABSTAIN (counted as wrong).
  * Metrics: accuracy, macro-F1 over the 3 classes, per-class P/R/F1, coverage, confusion, 95% bootstrap
    CI (1000 resamples, seed 0) -- evaluate_v2.metrics. Also, for gold-TRUE claims: share predicted
    TRUE, FALSE, MISLEADING, ABSTAIN. Results reported by decision path and language.
  * Baselines: majority class of the X-Fact Indian-language TRAIN split; TF-IDF char n-gram + logistic
    regression TRAINED on the X-Fact Indian-language train split (train.all.tsv) and applied to the test claims.
Output: eval_v2/xfact/xfact.json, xfact_per_claim.csv
"""
import csv
import json
import os
import sys
import time
from collections import Counter

import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import evaluate_v2 as v2  # noqa: E402
from backend import config, verdict_v3  # noqa: E402
from backend.reranker import rerank_with_cross_encoder  # noqa: E402
from backend.retrieval import retrieve_top_facts  # noqa: E402
from backend.stance_ml import aggregate_ml_verdict, apply_stance, nli_scores  # noqa: E402
from backend.verdict import matched_rating, select_evidence  # noqa: E402

TO_GOLD = {"FAKE": "FALSE", "MISLEADING": "MISLEADING", "TRUE": "TRUE"}


def decide(claim, model):
    """Same steps as backend.verdict.verify_claim; returns v2 and v3 decisions on shared evidence."""
    retrieved = retrieve_top_facts(claim, config.RETRIEVE_K)
    if not retrieved:
        return ("ABSTAIN", "no_evidence"), ("ABSTAIN", "no_evidence"), None
    ranked = rerank_with_cross_encoder(claim, [dict(r) for r in retrieved], len(retrieved))
    rs = [next(x["_rerank_score"] for x in ranked if x["idx"] == r["idx"]) for r in retrieved]
    evidence = select_evidence(retrieved, rs if config.USE_RERANKER else None)
    scores = [nli_scores(claim, ev) for ev in evidence]
    stances = [apply_stance(ev, s, config.STANCE_THRESHOLD) for ev, s in zip(evidence, scores)]

    def v2_rule():
        m = matched_rating(retrieved, config.MATCH_THRESHOLD)
        if m:
            return TO_GOLD[m[0]], m[1] / 100, "matched_fact_check"
        v, c = aggregate_ml_verdict(stances)
        return TO_GOLD.get(v, "ABSTAIN"), c / 100, "nli"
    a = v2_rule()
    b = verdict_v3.predict(model, retrieved, scores, v2_rule)
    return (a[0], a[2]), (b[0], b[2]), max(r["score"] for r in retrieved)

XF = os.path.join(ROOT, "data", "v2", "xfact")
INDIAN = {"hi", "bn", "ta", "te", "mr", "gu", "pa", "ml", "kn", "ur", "ne", "or", "as"}
LABEL_MAP = {"true": "TRUE", "false": "FALSE", "mostly false": "FALSE", "partly true/misleading": "MISLEADING"}


def load(name):
    d = pd.read_csv(os.path.join(XF, f"{name}.tsv"), sep="\t", quoting=csv.QUOTE_NONE, dtype=str)
    d = d[d.language.isin(INDIAN)].copy()
    d["gold"] = d.label.str.strip().str.lower().map(LABEL_MAP)
    return d[d.gold.notna() & d.claim.notna()].reset_index(drop=True)


def main():
    train, test = load("train.all"), load("test.all")
    out_d = os.path.join(v2.OUT_ROOT, "xfact")
    os.makedirs(out_d, exist_ok=True)
    print(f"train {len(train)}  test {len(test)}  test gold {dict(Counter(test.gold))}", flush=True)
    model = verdict_v3.load_model()
    rows, t0 = [], time.time()
    for n, r in enumerate(test.itertuples(), 1):
        (p2, m2), (p3, m3), top = decide(str(r.claim).strip(), model)
        rows.append({"language": r.language, "site": r.site, "gold": r.gold, "pred": p2, "method": m2,
                     "pred_v3": p3, "method_v3": m3, "top_score": top, "claim": str(r.claim)[:200]})
        if n % 25 == 0:
            el = time.time() - t0
            print(f"  {n}/{len(test)}  ({el / 60:.1f} min, ~{el / n * (len(test) - n) / 60:.1f} min left)", flush=True)
    R = pd.DataFrame(rows)
    g, p = R.gold.tolist(), R.pred.tolist()
    majority = Counter(train.gold).most_common(1)[0][0]
    tf = v2.tfidf_preds(train.claim.tolist(), train.gold.tolist(), R.claim.tolist())
    R["tfidf"] = tf
    res = {"n_test": len(R), "gold_counts": dict(Counter(g)), "by_language_gold": {k: dict(Counter(s.gold)) for k, s in R.groupby("language")},
           "train_n": len(train), "train_gold_counts": dict(Counter(train.gold)), "label_map": LABEL_MAP,
           "v2": v2.metrics(g, p),
           "baselines": {"majority_train": v2.metrics(g, [majority] * len(g)),
                         "tfidf_lr_trained_on_xfact_train": v2.metrics(g, tf)}}
    p3 = R.pred_v3.tolist()
    res["v3"] = v2.metrics(g, p3)
    res["v3"]["by_language"] = {m: v2.metrics(s.gold.tolist(), s.pred_v3.tolist(), ci=False) for m, s in R.groupby("language")}
    tr = R[R.gold == "TRUE"]
    res["v3"]["gold_true_predictions"] = {"n": len(tr), **{k: v / len(tr) for k, v in Counter(tr.pred_v3).items()}} if len(tr) else {}
    res["v2"]["gold_true_predictions"] = {"n": len(tr), **{k: v / len(tr) for k, v in Counter(tr.pred).items()}} if len(tr) else {}
    res["v2"]["method_counts"] = dict(Counter(R.method))
    res["v2"]["by_method"] = {m: v2.metrics(s.gold.tolist(), s.pred.tolist(), ci=False) for m, s in R.groupby("method")}
    res["v2"]["by_language"] = {m: v2.metrics(s.gold.tolist(), s.pred.tolist(), ci=False) for m, s in R.groupby("language")}
    R.to_csv(os.path.join(out_d, "xfact_per_claim.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(out_d, "xfact.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=2, ensure_ascii=False)[:6000])


if __name__ == "__main__":
    main()
