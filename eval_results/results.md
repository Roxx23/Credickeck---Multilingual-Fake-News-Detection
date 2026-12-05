# CrediCheck evaluation results

- Test claims: **300** (random sample, seed 42) from a fact base of 22469
- Gold label counts in test set: {'UNVERIFIED': 176, 'FAKE': 122, 'PARTLY TRUE': 1, 'REAL': 1}
- Languages in test set: {'mr': 10, 'hi': 68, 'en': 131, 'bn': 16, 'ml': 15, 'ta': 14, 'ur': 6, 'gu': 12, 'unknown': 4, 'ne': 6, 'te': 12, 'pa': 6}
- Embedder that matches the index: `sentence-transformers/all-mpnet-base-v2` (app queries with `sentence-transformers/all-mpnet-base-v2`; match = False)
- Index check (vs `fact_embeddings.npy`, model run on `summary`): {"mpnet": {"model": "sentence-transformers/all-mpnet-base-v2", "dim_match": true, "mean_cosine_with_stored": 0.5946030616760254}, "e5": {"model": "intfloat/multilingual-e5-base", "dim_match": true, "mean_cosine_with_stored": 0.0233136136084795}}
- Index check (vs vectors inside `faiss_index.bin`, the index that is actually searched): {"mpnet": {"model": "sentence-transformers/all-mpnet-base-v2", "mean_cosine_with_index_vectors": 0.3531140089035034}, "e5": {"model": "intfloat/multilingual-e5-base", "mean_cosine_with_index_vectors": 0.02962009608745575}, "embeddings_npy_vs_index_vectors_mean_cosine": 0.47335174679756165, "index_type": "IndexFlatIP", "index_metric": "inner_product"}
- Translation: {'api_calls': 185, 'failures': 0, 'enabled': True, 'backend': 'nllb', 'model': 'facebook/nllb-200-distilled-600M'}
- **NOTE: translation used the local model `facebook/nllb-200-distilled-600M` (greedy decoding), NOT Google Translate as in the deployed app (Google rate-limited the evaluation machine).**

## Retrieval (is the claim's own fact-check retrieved?)
Recall@1 36.7% | Recall@5 46.0% | Recall@10 46.3% | MRR@10 0.408

## Re-ranking (top-1 correct, among claims whose fact-check is in the top-5)
n = 138 | before 79.7% | after 42.8%

## Veracity (FAKE vs REAL claims only; abstentions count as wrong)
| System | n | Accuracy | Macro-F1 | Coverage | Acc. when answered |
|---|---|---|---|---|---|
| Pipeline, fact-check seen | 123 | 4.9% | 0.048 | 100.0% | 4.9% |
| Pipeline, fact-check unseen | 123 | 6.5% | 0.063 | 100.0% | 6.5% |
| TF-IDF + LR baseline | 123 | 93.5% | 0.583 | 100.0% | 93.5% |
| Majority class | 123 | 99.2% | 0.498 | 100.0% | 99.2% |

Fallback to ML model: seen 0.0%, unseen 0.0%
Raw verdicts: {'seen': {'TRUE': 275, 'FAKE': 24, 'UNVERIFIED': 1}, 'unseen': {'TRUE': 273, 'FAKE': 26, 'UNVERIFIED': 1}}

## By language (languages with >= 10 test claims)
| Lang | n | Recall@5 | Seen acc. | Unseen acc. | TF-IDF acc. |
|---|---|---|---|---|---|
| en | 131 | 100.0% | 3.1% | 5.1% | 93.9% |
| hi | 68 | 5.9% | 12.5% | 12.5% | 100.0% |
| bn | 16 | 0.0% | 0.0% | 0.0% | 100.0% |
| ml | 15 | 0.0% | n/a | n/a | n/a |
| ta | 14 | 0.0% | n/a | n/a | n/a |
| gu | 12 | 0.0% | n/a | n/a | n/a |
| te | 12 | 0.0% | 0.0% | 0.0% | 0.0% |
| mr | 10 | 0.0% | 100.0% | 100.0% | 0.0% |

## Latency per claim (seen pipeline, incl. translation)
mean 14.29s | median 10.26s | p90 26.73s

_Gold labels come from keyword matching on fact-checkers' investigation text (prepare_factbase.py), not human annotation._
