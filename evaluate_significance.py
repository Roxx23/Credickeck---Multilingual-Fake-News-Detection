"""
evaluate_significance.py -- paired significance tests on the SAVED per-claim predictions.

No model is run and nothing about the evaluation changes: the predictions, labels,
metrics (accuracy, macro-F1 from evaluate_v2.py) and splits are exactly those already
reported. This script only asks whether the differences between systems are larger
than chance.

Design (fixed before running):
  * Accuracy: exact two-sided McNemar test on the discordant pairs (binomial, p=0.5).
  * Accuracy and macro-F1: paired bootstrap of the difference (system A - system B),
    10,000 resamples of claims, seed 0; 95% percentile CI; two-sided p =
    2 * min(share of resamples with diff <= 0, share with diff >= 0), capped at 1.
  * Holm correction across all comparisons within each dataset, reported alongside raw p.
  * Comparisons (A vs B), FactDrill test (n=968): v3-v2, v3-v1, v3-TF-IDF, v3-majority,
    v2-v1, TF-IDF-majority.  X-Fact (n=391): v3-v2, v3-TF-IDF, v3-majority, TF-IDF-majority.
  * Added after the first run, to check a sentence already in the paper ("v3 beat the
    nearest-fact-check baseline on macro-F1"): FactDrill v3 vs nearest rated fact-check.
  * Before testing, every system's accuracy and macro-F1 is recomputed from the CSVs and
    must match the reported JSON values; the script stops otherwise.

Output: eval_v2/significance.json
"""
import json
import math

import numpy as np
import pandas as pd

from evaluate_v2 import accuracy, macro_f1

N_BOOT, SEED = 10_000, 0
PRED_MAP = {"FAKE": "FALSE", "UNVERIFIED": "ABSTAIN"}


def load_factdrill():
    v2 = pd.read_csv("eval_v2/test/veracity_per_claim.csv", encoding="utf-8-sig")
    v1 = pd.read_csv("eval_v2/test/v1_on_v2_per_claim.csv", encoding="utf-8-sig")
    v3 = pd.read_csv("eval_v2/v3/test_v3_per_claim.csv", encoding="utf-8-sig")
    for d in (v1, v3):
        assert list(d.row_id) == list(v2.row_id) and list(d.gold) == list(v2.gold)
    gold = v2.gold.tolist()
    sys = {"v1": [PRED_MAP.get(x, x) for x in v1.pred.astype(str)],
           "v2": v2.pred.astype(str).tolist(),
           "v3": v3.pred_v3.astype(str).tolist(),
           "TF-IDF": v2.tfidf.astype(str).tolist(),
           "majority": ["FALSE"] * len(gold),
           "nearest": v2.nn_rating.astype(str).tolist()}
    v2j = json.load(open("eval_v2/test/veracity.json", encoding="utf-8"))
    v1j = json.load(open("eval_v2/test/v1_on_v2.json", encoding="utf-8"))
    v3j = json.load(open("eval_v2/v3/test_v3.json", encoding="utf-8"))
    reported = {"v1": v1j["v1_unseen"], "v3": v3j["v3_unseen"]}
    return gold, sys, reported, v2j


def load_xfact():
    x = pd.read_csv("eval_v2/xfact/xfact_per_claim.csv", encoding="utf-8-sig")
    gold = x.gold.tolist()
    sys = {"v2": x.pred.astype(str).tolist(), "v3": x.pred_v3.astype(str).tolist(),
           "TF-IDF": x.tfidf.astype(str).tolist(), "majority": ["FALSE"] * len(gold)}
    return gold, sys, json.load(open("eval_v2/xfact/xfact.json", encoding="utf-8"))


def mcnemar_exact(gold, a, b):
    ca = np.array([x == y for x, y in zip(a, gold)])
    cb = np.array([x == y for x, y in zip(b, gold)])
    n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    k = min(n01, n10)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return n01, n10, min(1.0, p)


def paired_boot(gold, a, b, fn):
    rng = np.random.default_rng(SEED)
    g, pa, pb = (np.array(v, dtype=object) for v in (gold, a, b))
    diffs = np.empty(N_BOOT)
    for k in range(N_BOOT):
        ix = rng.integers(0, len(g), len(g))
        gi = g[ix].tolist()
        diffs[k] = fn(gi, pa[ix].tolist()) - fn(gi, pb[ix].tolist())
    p = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))], float(p)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def run(gold, sys, pairs):
    out = []
    for a, b in pairs:
        n01, n10, p_mc = mcnemar_exact(gold, sys[a], sys[b])
        ci_acc, p_acc = paired_boot(gold, sys[a], sys[b], accuracy)
        ci_f1, p_f1 = paired_boot(gold, sys[a], sys[b], macro_f1)
        out.append({"A": a, "B": b,
                    "acc_A": accuracy(gold, sys[a]), "acc_B": accuracy(gold, sys[b]),
                    "f1_A": macro_f1(gold, sys[a]), "f1_B": macro_f1(gold, sys[b]),
                    "acc_diff": accuracy(gold, sys[a]) - accuracy(gold, sys[b]),
                    "f1_diff": macro_f1(gold, sys[a]) - macro_f1(gold, sys[b]),
                    "mcnemar_A_right_B_wrong": n01, "mcnemar_A_wrong_B_right": n10, "mcnemar_p": p_mc,
                    "acc_diff_ci95": ci_acc, "acc_boot_p": p_acc, "f1_diff_ci95": ci_f1, "f1_boot_p": p_f1})
    for key in ("mcnemar_p", "acc_boot_p", "f1_boot_p"):
        for r, adj in zip(out, holm([r[key] for r in out])):
            r[key + "_holm"] = adj
    return out


def check(name, gold, pred, acc, f1):
    a, f = accuracy(gold, pred), macro_f1(gold, pred)
    assert abs(a - acc) < 1e-12 and abs(f - f1) < 1e-12, (name, a, acc, f, f1)
    print(f"  {name}: acc {a:.4f}  macro-F1 {f:.4f}  (matches reported)")


def main():
    gold, sys, rep, v2j = load_factdrill()
    print("FactDrill test, n =", len(gold))
    check("v1", gold, sys["v1"], rep["v1"]["accuracy"], rep["v1"]["macro_f1"])
    check("v3", gold, sys["v3"], rep["v3"]["accuracy"], rep["v3"]["macro_f1"])
    check("v2", gold, sys["v2"], v2j["v2_unseen"]["accuracy"], v2j["v2_unseen"]["macro_f1"])
    for k, key in (("TF-IDF", "tfidf_lr"), ("majority", "majority"), ("nearest", "nearest_neighbour_rating")):
        check(k, gold, sys[k], v2j["baselines"][key]["accuracy"], v2j["baselines"][key]["macro_f1"])
    fd = run(gold, sys, [("v3", "v2"), ("v3", "v1"), ("v3", "TF-IDF"), ("v3", "majority"),
                         ("v2", "v1"), ("TF-IDF", "majority"), ("v3", "nearest")])

    xg, xs, xj = load_xfact()
    print("X-Fact, n =", len(xg))
    check("v2", xg, xs["v2"], xj["v2"]["accuracy"], xj["v2"]["macro_f1"])
    check("v3", xg, xs["v3"], xj["v3"]["accuracy"], xj["v3"]["macro_f1"])
    for k, key in (("TF-IDF", "tfidf_lr_trained_on_xfact_train"), ("majority", "majority_train")):
        check(k, xg, xs[k], xj["baselines"][key]["accuracy"], xj["baselines"][key]["macro_f1"])
    xf = run(xg, xs, [("v3", "v2"), ("v3", "TF-IDF"), ("v3", "majority"), ("TF-IDF", "majority")])

    res = {"design": __doc__, "factdrill_test": fd, "xfact": xf,
           "check_values": {k: {"accuracy": accuracy(gold, v), "macro_f1": macro_f1(gold, v)} for k, v in sys.items()},
           "check_values_xfact": {k: {"accuracy": accuracy(xg, v), "macro_f1": macro_f1(xg, v)} for k, v in xs.items()}}
    json.dump(res, open("eval_v2/significance.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    for name, rows in (("FactDrill", fd), ("X-Fact", xf)):
        print(f"\n{name}")
        for r in rows:
            print(f"  {r['A']:>8} vs {r['B']:<8} acc {r['acc_diff']:+.4f} CI {r['acc_diff_ci95'][0]:+.4f}..{r['acc_diff_ci95'][1]:+.4f} "
                  f"McNemar p {r['mcnemar_p']:.2e} (Holm {r['mcnemar_p_holm']:.2e}) | F1 {r['f1_diff']:+.4f} "
                  f"CI {r['f1_diff_ci95'][0]:+.4f}..{r['f1_diff_ci95'][1]:+.4f} p {r['f1_boot_p']:.4f} (Holm {r['f1_boot_p_holm']:.4f})")


if __name__ == "__main__":
    main()
