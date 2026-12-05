"""
evaluate_error_analysis.py -- descriptive error analysis of v3 on the FactDrill TEST split.

Uses only saved outputs (eval_v2/test/evidence_cache.json, eval_v2/v3/test_v3_per_claim.csv);
no model is re-run, nothing is tuned. It breaks v3's accuracy down by properties of the
retrieved evidence that the decision depends on:
  A. how many of the 5 retrieved fact-checks carry a publisher rating (0 / 1-2 / 3-5);
  B. whether the rating of the most similar RATED retrieved fact-check equals the gold label;
  C. whether the top retrieved fact-check is in the same language as the claim
     (language detected with evaluate_v2.detect on the indexed claim text);
  D. top cosine similarity (quartiles);
  E. the confusion of v3 errors (which gold class is mistaken for which).
Plus 6 examples (seed 0) from the largest error cell, for qualitative reading.
Output: eval_v2/v3/error_analysis.json
"""
import ast
import json
import random
from collections import Counter

import numpy as np
import pandas as pd

import evaluate_v2 as v2


def parse(x):
    return x if isinstance(x, list) else ast.literal_eval(x)


def acc_table(df, col):
    return {str(k): {"n": int(len(s)), "share": len(s) / len(df), "v3_accuracy": float(s.correct.mean())}
            for k, s in df.groupby(col, sort=True)}


def main():
    ev = json.load(open("eval_v2/test/evidence_cache.json", encoding="utf-8"))
    v3 = pd.read_csv("eval_v2/v3/test_v3_per_claim.csv", encoding="utf-8-sig")
    assert [str(r["row_id"]) for r in ev] == [str(x) for x in v3.row_id]
    base, _ = v2.load_base()
    rows = []
    for r, p in zip(ev, v3.itertuples()):
        ret = parse(r["retrieved"])
        rated = [x for x in ret if x.get("rating")]
        top_lang = v2.detect(v2.make_query(base.claim[ret[0]["idx"]])) if ret else None
        rows.append({"row_id": p.row_id, "lang": r["lang"], "gold": r["gold"], "pred": p.pred_v3,
                     "correct": p.pred_v3 == r["gold"], "n_rated": len(rated),
                     "nn_rating": rated[0]["rating"] if rated else None,
                     "top_score": ret[0]["score"] if ret else np.nan,
                     "top_same_lang": (top_lang == r["lang"]) if ret else None, "query": r["query"][:160],
                     "top_claim": base.claim[ret[0]["idx"]][:160] if ret else ""})
    D = pd.DataFrame(rows)
    D["rated_bin"] = pd.cut(D.n_rated, [-1, 0, 2, 5], labels=["0", "1-2", "3-5"]).astype(str)
    nn = {"FAKE": "FALSE"}
    D["nn_agrees"] = D.nn_rating.map(lambda x: "no rated neighbour" if x is None else None)
    m = D.nn_rating.notna()
    D.loc[m, "nn_agrees"] = np.where(D.loc[m, "nn_rating"].map(lambda x: nn.get(x, x)) == D.loc[m, "gold"],
                                     "neighbour rating = gold", "neighbour rating != gold")
    D["score_q"] = pd.qcut(D.top_score, 4).astype(str)
    err = D[~D.correct]
    cells = Counter(zip(err.gold, err.pred))
    big = max(cells, key=cells.get)
    ex = err[(err.gold == big[0]) & (err.pred == big[1])]
    ix = sorted(random.Random(0).sample(list(ex.index), min(6, len(ex))))
    res = {"n": len(D), "v3_accuracy": float(D.correct.mean()),
           "A_rated_neighbours": acc_table(D, "rated_bin"),
           "B_nearest_rated_neighbour": acc_table(D, "nn_agrees"),
           "C_top_hit_same_language": acc_table(D, "top_same_lang"),
           "C_by_claim_language": {k: {"n": int(len(s)), "top_same_lang_share": float(s.top_same_lang.mean())}
                                   for k, s in D.groupby("lang") if len(s) >= 9},
           "D_top_score_quartile": acc_table(D, "score_q"),
           "E_error_cells": {f"{a}->{b}": c for (a, b), c in cells.most_common()},
           "examples_largest_error_cell": D.loc[ix, ["row_id", "lang", "gold", "pred", "n_rated", "nn_rating",
                                                     "top_score", "query", "top_claim"]].to_dict("records")}
    json.dump(res, open("eval_v2/v3/error_analysis.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=str)
    print(json.dumps({k: v for k, v in res.items() if k != "examples_largest_error_cell"}, indent=1, default=str))


if __name__ == "__main__":
    main()
