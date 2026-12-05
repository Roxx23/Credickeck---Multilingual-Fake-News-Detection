# CrediCheck

CrediCheck checks a news claim against a corpus of published Indian fact-checks (FactDrill)
in English, Hindi, Bengali, Marathi and other Indian languages. It finds the most similar
fact-checks across languages, reads them with a multilingual NLI model, and returns a verdict
(False / Misleading / True / Unverified) with the fact-checks it relied on.

This repository holds the app and every script behind the numbers in the paper
(`paper/CrediCheck_final.pdf`). All results are produced by the scripts below and stored in
`eval_v2/`; no number in the paper is entered by hand.

## Versions

| Version | Retrieval | Verdict |
|---|---|---|
| v1 | translate to English, `all-mpnet-base-v2`, English index | English NLI + rules |
| v2 | `multilingual-e5-base`, multilingual claim index (no translation), `mmarco-mMiniLMv2` re-ranker | multilingual NLI (`mDeBERTa-v3-base-xnli`) + rules tuned on dev |
| v3 (deployed) | as v2 | logistic regression over 13 evidence features, chosen by 5-fold CV on dev |

Switch the verdict model with `CREDICHECK_VERDICT_MODEL=v2` (default `v3`).

## Setup

Python 3.12. Tested with torch 2.9.1, transformers 4.57.3, sentence-transformers 3.0.1,
faiss-cpu 1.8.0, scikit-learn 1.5.0, pandas 2.2.2, numpy 1.26.4.

```
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt requests pyarrow
```

`data/fact_base_clean.parquet` (FactDrill, cleaned) is not in git because of its size; put it in `data/`.
Models download from Hugging Face on first use.

## Run the app

```
streamlit run streamlit_app.py          # UI
uvicorn backend.app:app --reload        # API
```

## Reproduce the paper

Run from the repository root, in this order. Each step writes to `data/v2/` or `eval_v2/`.
Scripts that touch a test set refuse to run a second time.

| Step | Command | Output |
|---|---|---|
| Labels and dev/test split (seed 2026, 30/70) | `python scripts/v2_labels_and_split.py` | `data/v2/labels_v2.parquet` |
| v2 claim index | `python scripts/v2_build_index.py` | `data/v2/faiss_claims_e5.index` |
| Cross-lingual queries | `python evaluate_v2.py translate --split dev` (then `test`) | `eval_v2/<split>/queries_xling.parquet` |
| Retrieval (Table: R@k, MRR) | `python evaluate_v2.py retrieval --split dev` (then `test`) | `eval_v2/<split>/retrieval.json` |
| Veracity, v2 + baselines (dev tuning, then test once) | `python evaluate_v2.py veracity --split dev` (then `test`) | `eval_v2/<split>/veracity.json` |
| v1 on the same claims | `python evaluate_v1_on_v2.py` | `eval_v2/test/v1_on_v2.json` |
| v3 selection on dev, then test once | `python evaluate_v3.py select`, `python evaluate_v3.py test` | `data/v2/verdict_v3.json`, `eval_v2/v3/test_v3.json` |
| Ablation (dev only) | `python evaluate_v2_ablation.py` | `eval_v2/dev/ablation.json` |
| Summary-index variants | `python scripts/v3_build_summary_index.py`, `python evaluate_v3_retrieval.py dev` | `eval_v2/v3/retrieval_dev.json` |
| X-Fact external test | download X-Fact to `data/v2/xfact/`, `python evaluate_xfact.py` | `eval_v2/xfact/xfact.json` |
| Latency | `python evaluate_v2_latency.py` | `eval_v2/latency_v2.json` |
| App = evaluation check | `python check_v3_consistency.py` | `eval_v2/v3/consistency_check.json` |
| Paired significance tests | `python evaluate_significance.py` | `eval_v2/significance.json` |
| Error analysis | `python evaluate_error_analysis.py` | `eval_v2/v3/error_analysis.json` |
| Fresh 2025-26 test set (collected after freezing) | `python scripts/v3_collect_fresh.py` | `data/v2/fresh/fresh_test.csv` |
| Fresh test, run once | `python evaluate_fresh.py` | `eval_v2/fresh/fresh.json` |

The protocol for each step (seeds, metrics, what is fixed in advance) is written in the
docstring at the top of each script.

## Data and licences

* FactDrill: Singhal, Shah and Kumaraguru, arXiv:2102.11276, 2021. Used under its original terms.
* X-Fact: Gupta and Srikumar, ACL 2021, MIT licence (`data/v2/xfact/LICENSE`).
* Fresh test set: claim sentences, ratings, dates and URLs from the ClaimReview markup that
  Vishvas News and Fact Crescendo publish. Only these fields are stored, for research
  evaluation; article text is not stored. The articles belong to their publishers.

## Limitations

FactDrill contains almost only debunked claims (7 True of 968 test claims), so the True class
cannot be measured on it; X-Fact and the fresh set are used for that. A TF-IDF classifier on the
claim text alone is more accurate than CrediCheck on FactDrill and X-Fact. See the Limitations subsection of the paper.
