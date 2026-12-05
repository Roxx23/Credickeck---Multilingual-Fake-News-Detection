"""
evaluate_kazemi.py -- claim matching on a public benchmark: Kazemi et al. (ACL 2021)
=================================================================================
Data: "Claim Detection and Matching for Indian Languages", Zenodo 10.5281/zenodo.4890949, CC-BY-4.0
(data/v2/kazemi/claim_matching_dataset.csv): 2,343 pairs of WhatsApp tipline / public-group messages
and fact-checks in Bengali, English, Hindi, Malayalam and Tamil, each labelled by majority vote as
Very Similar / Somewhat Similar / Somewhat Dissimilar / Very Dissimilar / No Majority.

Protocol (fixed before any result; follows the paper so numbers are comparable):
  * Positive = "Very Similar"; every other label (including No Majority) = negative (paper, Sec. 6.2 / 8.3).
    Alternative reported as in the paper's Table 7: positive = Very Similar or Somewhat Similar.
  * Score = cosine similarity of the two texts' sentence embeddings.
  * (a) PAPER protocol: 10 runs x 10-fold stratified CV (seeds 0..9). For every threshold on a grid
    (0.00..1.00, step 0.01) the F1 on each test fold is computed; reported = the maximum over thresholds of the
    mean test-fold F1, with its std and threshold. This mirrors "maximum average F1 ... with 10 runs of
    10-fold cross-validation" and is optimistic (threshold chosen with test folds).
  * (b) STRICT protocol (ours): same folds, but the threshold is the F1-maximising grid value on the
    TRAINING folds and is applied to the test fold; reported = mean +- std of test-fold F1.
  * Both overall ("All") and per language (folds drawn within that language).
  * Models: intfloat/multilingual-e5-base with "query: " on both texts (CrediCheck v2/v3 encoder);
    sentence-transformers/all-mpnet-base-v2 on the raw text (v1's encoder; v1 would translate first, which is
    not done here); and, as a check that the protocol reproduces the paper, meedan/indian-xlm-r and
    sentence-transformers/LaBSE.
Output: eval_v2/kazemi/kazemi.json
"""
import json
import os
import sys

import torch  # noqa: F401  (must load before sklearn on Windows, else WinError 1114)
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data", "v2", "kazemi", "claim_matching_dataset.csv")
OUT_D = os.path.join(ROOT, "eval_v2", "kazemi")
GRID = np.round(np.arange(0, 1.0001, 0.01), 2)
MODELS = [("multilingual-e5-base (v2/v3)", "intfloat/multilingual-e5-base", "query: "),
          ("all-mpnet-base-v2 (v1 encoder, no translation)", "sentence-transformers/all-mpnet-base-v2", ""),
          ("I-XLM-R (Kazemi et al.)", "meedan/indian-xlm-r", ""),
          ("LaBSE", "sentence-transformers/LaBSE", "")]
LANGS = ["All", "bn", "en", "hi", "ml", "ta"]


def f1_at(scores, y, thr):
    pred = scores[:, None] >= thr[None, :]
    tp = (pred & y[:, None]).sum(0)
    fp = (pred & ~y[:, None]).sum(0)
    fn = (~pred & y[:, None]).sum(0)
    return np.where(tp > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)


def evaluate(scores, y):
    paper, strict = [], []
    for seed in range(10):
        for tr, te in StratifiedKFold(10, shuffle=True, random_state=seed).split(scores, y):
            paper.append(f1_at(scores[te], y[te], GRID))
            t = GRID[int(np.argmax(f1_at(scores[tr], y[tr], GRID)))]
            strict.append(f1_at(scores[te], y[te], np.array([t]))[0])
    paper = np.array(paper)
    k = int(np.argmax(paper.mean(0)))
    return {"n": int(len(y)), "pos": int(y.sum()),
            "paper_maxavg_f1": float(paper.mean(0)[k]), "paper_std": float(paper[:, k].std()), "paper_thr": float(GRID[k]),
            "strict_f1": float(np.mean(strict)), "strict_std": float(np.std(strict))}


def main():
    if not os.path.exists(DATA):
        sys.exit("missing " + DATA)
    from sentence_transformers import SentenceTransformer
    d = pd.read_csv(DATA)
    d = d[d.text1.notna() & d.text2.notna()].reset_index(drop=True)
    os.makedirs(OUT_D, exist_ok=True)
    res = {"n_pairs": len(d), "label_counts": d.majority_label.value_counts().to_dict(), "models": {}}
    for name, hf, prefix in MODELS:
        m = SentenceTransformer(hf, device="cpu")
        m.max_seq_length = 256
        e1 = m.encode([prefix + str(t) for t in d.text1], batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        e2 = m.encode([prefix + str(t) for t in d.text2], batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        sim = (e1 * e2).sum(1)
        out = {}
        for pos_name, pos in (("very_similar", {"Very Similar"}), ("very_or_somewhat_similar", {"Very Similar", "Somewhat Similar"})):
            y_all = d.majority_label.isin(pos).values
            out[pos_name] = {}
            for lang in LANGS:
                mask = np.ones(len(d), bool) if lang == "All" else (d.language == lang).values
                out[pos_name][lang] = evaluate(sim[mask], y_all[mask])
        res["models"][name] = out
        r = out["very_similar"]
        print(name, {l: (round(r[l]["paper_maxavg_f1"], 3), r[l]["paper_thr"], round(r[l]["strict_f1"], 3)) for l in LANGS}, flush=True)
        del m, e1, e2
        import gc; gc.collect()
    with open(os.path.join(OUT_D, "kazemi.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
