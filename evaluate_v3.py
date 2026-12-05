"""
evaluate_v3.py -- CrediCheck v3 verdict model: selection on DEV, one run on TEST
=================================================================================
Context: v2's test results (eval_v2/test/veracity.json) were known when v3 was designed; the paper
says so. To keep the test split meaningful, everything below is chosen on DEV only, and the test
stage is run once with the stored model.

Inputs: the cached 'unseen' evidence of evaluate_v2.py (own fact-check withheld), i.e. for each claim
the top-5 retrieved fact-checks (cosine, publisher rating), re-ranker scores and NLI scores. Retrieval
is unchanged from v2, so v3 changes only the decision.

Candidates (fixed before running):
  v2_rule                 : v2 as deployed (re-ranker on, match 0.88, stance 0.5)
  nn_threshold_t          : rating of the most similar RATED fact-check if its cosine >= t,
                            else the v2 rule; t in {0.70, 0.75, 0.80, 0.85}
  lr_C_cw                 : multinomial logistic regression on backend/verdict_v3.FEATURE_NAMES
                            (standardised), C in {0.1, 1, 10}, class_weight in {none, balanced}
Selection: 5-fold cross-validation on dev (KFold, shuffle, seed 0); the model is fitted on the
training folds and scored on the held-out fold; highest mean macro-F1, ties -> higher mean accuracy
-> simpler candidate (v2_rule < nn_threshold < lr) -> listed order. The winner is refitted on all
dev claims and saved to data/v2/verdict_v3.json.
Test: apply the saved model once to the 968 test claims; metrics as in evaluate_v2 (accuracy,
macro-F1, per-class, coverage, confusion, bootstrap CI) plus by language.

usage:  python evaluate_v3.py select     |     python evaluate_v3.py test
"""
import json
import os
import sys
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import evaluate_v2 as v2  # noqa: E402
from backend import verdict_v3 as v3  # noqa: E402
from backend.verdict import select_evidence  # noqa: E402

V2_CFG = (True, 0.88, 0.5)
OUT = os.path.join(v2.OUT_ROOT, "v3")


def load(split):
    return json.load(open(os.path.join(v2.OUT_ROOT, split, "evidence_cache.json"), encoding="utf-8"))


def nli_selected(rec):
    pos = [dict(x, _j=k) for k, x in enumerate(rec["retrieved"])]
    return [rec["nli"][e["_j"]] for e in select_evidence(pos, rec["rerank"])]


def feats(rec):
    return v3.features(rec["retrieved"], nli_selected(rec))


def fit_lr(X, y, C, cw):
    from sklearn.linear_model import LogisticRegression
    X = np.asarray(X)
    mean, scale = X.mean(0), X.std(0)
    scale[scale == 0] = 1.0
    clf = LogisticRegression(C=C, class_weight=cw, max_iter=5000).fit((X - mean) / scale, y)
    return {"type": "lr", "C": C, "class_weight": cw or "none", "classes": list(clf.classes_),
            "coef": clf.coef_.tolist() if len(clf.classes_) > 2 else None,
            "intercept": clf.intercept_.tolist(), "mean": mean.tolist(), "scale": scale.tolist(),
            "feature_names": v3.FEATURE_NAMES, "_binary": len(clf.classes_) == 2,
            "_coef_bin": clf.coef_.tolist() if len(clf.classes_) == 2 else None}


def normalise_binary(m):
    # sklearn stores one row for 2 classes; expand to softmax form so backend.lr_predict works
    if m.get("_binary"):
        w = np.array(m["_coef_bin"][0]); b = m["intercept"][0]
        m["coef"] = [(-w / 2).tolist(), (w / 2).tolist()]
        m["intercept"] = [-b / 2, b / 2]
    m.pop("_binary", None); m.pop("_coef_bin", None)
    return m


def predict_all(model, recs):
    out = []
    for r in recs:
        lab, _, meth = v3.predict(model, r["retrieved"], nli_selected(r), lambda r=r: (*v2.predict(r, *V2_CFG)[:1], 0.0, "v2_rule"))
        out.append((lab, meth))
    return out


def candidates():
    c = [("v2_rule", lambda tr: {"type": "v2_rule"})]
    for t in [0.70, 0.75, 0.80, 0.85]:
        c.append((f"nn_threshold_{t}", lambda tr, t=t: {"type": "nn_threshold", "threshold": t}))
    for C in [0.1, 1.0, 10.0]:
        for cw in [None, "balanced"]:
            c.append((f"lr_C{C}_{cw or 'none'}",
                      lambda tr, C=C, cw=cw: normalise_binary(fit_lr([feats(r) for r in tr], [r["gold"] for r in tr], C, cw))))
    return c


def select():
    from sklearn.model_selection import KFold
    recs = load("dev")
    folds = list(KFold(5, shuffle=True, random_state=0).split(recs))
    table = []
    for order, (name, make) in enumerate(candidates()):
        f1s, accs = [], []
        for tr_i, te_i in folds:
            model = make([recs[i] for i in tr_i])
            te = [recs[i] for i in te_i]
            p = [x[0] for x in predict_all(model, te)]
            g = [r["gold"] for r in te]
            f1s.append(v2.macro_f1(g, p)); accs.append(v2.accuracy(g, p))
        kind = 0 if name == "v2_rule" else 1 if name.startswith("nn") else 2
        table.append({"name": name, "cv_macro_f1": float(np.mean(f1s)), "cv_accuracy": float(np.mean(accs)),
                      "_key": (np.mean(f1s), np.mean(accs), -kind, -order)})
        print(f"{name:28s} macro-F1 {np.mean(f1s):.4f}  acc {np.mean(accs):.4f}", flush=True)
    best = max(table, key=lambda r: r["_key"])
    final = dict(candidates())[best["name"]](recs)
    final["selected_as"] = best["name"]
    os.makedirs(OUT, exist_ok=True)
    with open(v3.MODEL_PATH, "w", encoding="utf-8") as fh:
        json.dump(final, fh, indent=2)
    p = predict_all(final, recs)
    res = {"cv_table": [{k: v for k, v in r.items() if k != "_key"} for r in table], "selected": best["name"],
           "dev_refit_in_sample": v2.metrics([r["gold"] for r in recs], [x[0] for x in p], ci=False)}
    with open(os.path.join(OUT, "dev_selection.json"), "w") as fh:
        json.dump(res, fh, indent=2)
    print("selected:", best["name"])


def test():
    marker = os.path.join(OUT, "test_v3.json")
    if os.path.exists(marker):
        sys.exit("test stage already run once; refusing to run again")
    model = v3.load_model()
    recs = load("test")
    p = predict_all(model, recs)
    g = [r["gold"] for r in recs]
    preds = [x[0] for x in p]
    m = v2.metrics(g, preds)
    m["method_counts"] = dict(Counter(x[1] for x in p))
    m["by_language"] = {lang: {"n": len(ix), "accuracy": v2.accuracy([g[j] for j in ix], [preds[j] for j in ix])}
                        for lang in sorted(set(r["lang"] for r in recs))
                        for ix in [[j for j, r in enumerate(recs) if r["lang"] == lang]]}
    res = {"model": model.get("selected_as"), "n": len(recs), "gold_counts": dict(Counter(g)), "v3_unseen": m}
    with open(marker, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    import pandas as pd
    pd.DataFrame([{"row_id": r["row_id"], "lang": r["lang"], "gold": r["gold"], "pred_v3": x[0], "method": x[1]}
                  for r, x in zip(recs, p)]).to_csv(os.path.join(OUT, "test_v3_per_claim.csv"), index=False)
    print(json.dumps(res, indent=2)[:4000])


if __name__ == "__main__":
    {"select": select, "test": test}[sys.argv[1]]()
