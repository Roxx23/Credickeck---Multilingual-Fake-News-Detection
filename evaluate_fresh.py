"""
evaluate_fresh.py -- frozen-system test on FRESH 2025-2026 Indian fact-checks
==========================================================================
The system is frozen as deployed (backend/config.py defaults, data/v2/verdict_v3.json, FactDrill
v2 index). The test set (data/v2/fresh/fresh_test.csv, scripts/v3_collect_fresh.py) was collected
after the system was frozen and is evaluated ONCE: the script refuses to run if the output exists.

Protocol (fixed before any result on this set was computed):
  * Systems: v3 (deployed) and v2 (rules), on shared evidence exactly as in evaluate_xfact.decide;
    the claim is used as written (make_query applied, as for FactDrill queries).
  * Nothing is excluded from the index (these claims post-date FactDrill; a match means a
    recurring claim, which is the intended use). Share of claims with top similarity >=
    config.MATCH_THRESHOLD is reported.
  * Baselines: majority class of the FactDrill dev labels; TF-IDF char n-gram + LR trained on the
    FactDrill dev labelled claims (identical to the FactDrill test baseline).
  * Metrics: evaluate_v2.metrics (accuracy, macro-F1 over FALSE/MISLEADING/TRUE, per class,
    confusion, 95% bootstrap CI 1000 resamples seed 0), per language, share of gold-TRUE claims
    predicted TRUE / FALSE. Paired tests (evaluate_significance: exact McNemar, paired bootstrap
    10,000 resamples seed 0, Holm) for v3-v2, v3-TF-IDF, v3-majority, TF-IDF-majority.
  * Added after collection and BEFORE any system was run on this set, because the collected set
    contains no claim rated True (so the 3-class macro-F1 has a constant 0 for TRUE): supplementary
    macro-F1 over the gold classes present (FALSE, MISLEADING), and the share of claims predicted
    TRUE (every TRUE prediction is wrong here). The 3-class macro-F1 stays the primary metric.
Output: eval_v2/fresh/fresh.json, fresh_per_claim.csv
"""
import json
import os
import sys
import time
from collections import Counter

import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import evaluate_v2 as v2  # noqa: E402
from evaluate_significance import run as paired_tests  # noqa: E402
from evaluate_xfact import decide  # noqa: E402
from backend import config, verdict_v3  # noqa: E402

TEST = os.path.join(ROOT, "data", "v2", "fresh", "fresh_test.csv")
OUT_D = os.path.join(v2.OUT_ROOT, "fresh")
OUT = os.path.join(OUT_D, "fresh.json")


def main():
    if os.path.exists(OUT):
        sys.exit(f"{OUT} exists; the fresh test is run once only.")
    test = pd.read_csv(TEST, encoding="utf-8-sig")
    os.makedirs(OUT_D, exist_ok=True)
    print(f"fresh test n={len(test)}  gold {dict(Counter(test.gold))}", flush=True)
    model = verdict_v3.load_model()
    rows, t0 = [], time.time()
    for n, r in enumerate(test.itertuples(), 1):
        q = v2.make_query(r.claim)
        (p2, m2), (p3, m3), top = decide(q, model)
        rows.append({"fresh_id": r.fresh_id, "lang": r.lang, "publisher": r.publisher, "gold": r.gold,
                     "pred_v2": p2, "method_v2": m2, "pred_v3": p3, "method_v3": m3, "top_score": top, "query": q})
        if n % 25 == 0:
            el = time.time() - t0
            print(f"  {n}/{len(test)}  ({el / 60:.1f} min, ~{el / n * (len(test) - n) / 60:.1f} min left)", flush=True)
    R = pd.DataFrame(rows)

    df, _ = v2.load_base()
    dev = df[(df.split == "dev") & df.label_v2.isin(v2.CLASSES) & (df.claim.str.strip().str.len() > 10)]
    majority = Counter(dev.label_v2).most_common(1)[0][0]
    R["tfidf"] = v2.tfidf_preds([v2.make_query(c) for c in dev.claim], dev.label_v2.tolist(), R["query"].tolist())
    R["majority"] = majority
    R.to_csv(os.path.join(OUT_D, "fresh_per_claim.csv"), index=False, encoding="utf-8-sig")

    g = R.gold.tolist()
    systems = {"v3": R.pred_v3.tolist(), "v2": R.pred_v2.tolist(), "TF-IDF": R.tfidf.tolist(), "majority": R.majority.tolist()}
    res = {"n": len(R), "gold_counts": dict(Counter(g)),
           "by_language_gold": {k: dict(Counter(s.gold)) for k, s in R.groupby("lang")},
           "by_publisher_gold": {k: dict(Counter(s.gold)) for k, s in R.groupby("publisher")},
           "date_range": [str(test.date.min()), str(test.date.max())],
           "share_top_score_ge_match_threshold": float((R.top_score.fillna(0) >= config.MATCH_THRESHOLD).mean()),
           "match_threshold": config.MATCH_THRESHOLD, "majority_class": majority, "systems": {}}
    col = {"v3": "pred_v3", "v2": "pred_v2", "TF-IDF": "tfidf", "majority": "majority"}
    for name, p in systems.items():
        m = v2.metrics(g, p)
        m["by_language"] = {k: v2.metrics(s.gold.tolist(), s[col[name]].tolist(), ci=False) for k, s in R.groupby("lang")}
        tr = R[R.gold == "TRUE"]
        m["gold_true_predictions"] = {"n": len(tr), **{k: v / len(tr) for k, v in Counter(tr[col[name]]).items()}} if len(tr) else {}
        fa = R[R.gold == "FALSE"]
        m["gold_false_predictions"] = {"n": len(fa), **{k: v / len(fa) for k, v in Counter(fa[col[name]]).items()}} if len(fa) else {}
        present = sorted(set(g))
        m["supp_macro_f1_present_classes"] = {"classes": present,
                                              "value": float(sum(v2.prf(g, p, c)["f1"] for c in present) / len(present))}
        m["share_predicted_TRUE"] = sum(x == "TRUE" for x in p) / len(p)
        res["systems"][name] = m
    res["systems"]["v2"]["method_counts"] = dict(Counter(R.method_v2))
    res["paired_tests"] = paired_tests(g, systems, [("v3", "v2"), ("v3", "TF-IDF"), ("v3", "majority"), ("TF-IDF", "majority")])
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    for name, m in res["systems"].items():
        print(f"{name:9s} acc {m['accuracy']:.4f} CI {m['accuracy_ci95']}  macro-F1 {m['macro_f1']:.4f}  "
              f"2-class F1 {m['supp_macro_f1_present_classes']['value']:.4f}  pred TRUE {m['share_predicted_TRUE']:.3f}  by lang {{{', '.join(f'{k}: {v['accuracy']:.3f}' for k, v in m['by_language'].items())}}}")
    for t in res["paired_tests"]:
        print(f"  {t['A']} vs {t['B']}: acc {t['acc_diff']:+.4f} McNemar p {t['mcnemar_p']:.2e} (Holm {t['mcnemar_p_holm']:.2e}); "
              f"F1 {t['f1_diff']:+.4f} CI {t['f1_diff_ci95']} p {t['f1_boot_p']:.4f} (Holm {t['f1_boot_p_holm']:.4f})")


if __name__ == "__main__":
    main()
