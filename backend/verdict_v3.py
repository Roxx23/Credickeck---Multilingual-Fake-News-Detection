# backend/verdict_v3.py  (v3)
"""v3 verdict: a small learned combiner over signals v2 already computes.

v2 used two hand-written rules (copy the rating of a near-identical fact-check, else a
majority vote of NLI stances). On the dev split the NLI vote was right only 23% of the
time, while the ratings of similar fact-checks carried useful signal. v3 combines both
kinds of evidence in one model whose form and settings are chosen on the DEV split only
(evaluate_v3.py select) and stored in data/v2/verdict_v3.json (plain JSON, no pickle).

The feature function below is shared by the app (backend/verdict.py) and the evaluation
(evaluate_v3.py), so what is evaluated is what the app runs.
"""
import json
import math
import os

from backend import config

CLASSES = ["FALSE", "MISLEADING", "TRUE"]
FEATURE_NAMES = [
    "top_cosine",
    "nearest_rated_is_false", "nearest_rated_is_misleading", "nearest_rated_is_true", "nearest_rated_cosine",
    "vote_false", "vote_misleading", "vote_true", "n_rated",
    "nli_max_support", "nli_max_contradict", "nli_mean_support", "nli_mean_contradict",
]
MODEL_PATH = os.path.join(config.V2_DIR, "verdict_v3.json")
_model = None


def _rating(r):
    rt = r.get("rating")
    return "MISLEADING" if rt == "SATIRE" else rt


def features(retrieved, nli_selected):
    """retrieved: list of {score, rating} (top-k, any order); nli_selected: NLI score dicts of the evidence used."""
    f = dict.fromkeys(FEATURE_NAMES, 0.0)
    if retrieved:
        f["top_cosine"] = max(r["score"] for r in retrieved)
        rated = sorted([r for r in retrieved if _rating(r) in CLASSES], key=lambda r: r["score"], reverse=True)
        f["n_rated"] = float(len(rated))
        if rated:
            f[f"nearest_rated_is_{_rating(rated[0]).lower()}"] = 1.0
            f["nearest_rated_cosine"] = rated[0]["score"]
        for r in rated:
            f[f"vote_{_rating(r).lower()}"] += r["score"]
    if nli_selected:
        ps = [s["p_support"] for s in nli_selected]
        pc = [s["p_contradict"] for s in nli_selected]
        f.update(nli_max_support=max(ps), nli_max_contradict=max(pc),
                 nli_mean_support=sum(ps) / len(ps), nli_mean_contradict=sum(pc) / len(pc))
    return [float(f[k]) for k in FEATURE_NAMES]


def lr_predict(model, x):
    z = [(xi - m) / s for xi, m, s in zip(x, model["mean"], model["scale"])]
    logits = [b + sum(w * zi for w, zi in zip(row, z)) for row, b in zip(model["coef"], model["intercept"])]
    mx = max(logits)
    e = [math.exp(v - mx) for v in logits]
    k = max(range(len(e)), key=lambda i: e[i])
    return model["classes"][k], e[k] / sum(e)


def load_model(path=MODEL_PATH):
    global _model
    if _model is None:
        with open(path, encoding="utf-8") as fh:
            _model = json.load(fh)
    return _model


def predict(model, retrieved, nli_selected, v2_fallback):
    """Returns (label in CLASSES or 'ABSTAIN', confidence 0-1, method)."""
    if model["type"] == "lr":
        lab, p = lr_predict(model, features(retrieved, nli_selected))
        return lab, p, "v3_model"
    if model["type"] == "nn_threshold":
        rated = sorted([r for r in retrieved if _rating(r) in CLASSES], key=lambda r: r["score"], reverse=True)
        if rated and rated[0]["score"] >= model["threshold"]:
            return _rating(rated[0]), rated[0]["score"], "nearest_rated"
        return v2_fallback()
    return v2_fallback()
