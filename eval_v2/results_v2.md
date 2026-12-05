# CrediCheck v2 evaluation results

- Fact base: 22469 rows; frozen split (seed 2026): {'test': 15729, 'dev': 6740}
- Gold labels: explicit publisher ratings only (`label_v2`): {'dev': {'UNLABELLED': 6308, 'FALSE': 321, 'TRUE': 1, 'MISLEADING': 110}, 'test': {'UNLABELLED': 14755, 'FALSE': 734, 'TRUE': 8, 'MISLEADING': 229, 'SATIRE': 3}}
- Config (backend/config.py): reranker=True, match_threshold=0.88, stance_threshold=0.5; embedder `intfloat/multilingual-e5-base`, NLI `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`, reranker `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`

## [test] Cross-lingual claim matching (query translated to another language)
| System | n | R@1 | R@5 | R@10 | MRR@10 |
|---|---|---|---|---|---|
| v1 (translate->EN, mpnet, v1 index) | 300 | 24.7% | 37.3% | 39.3% | 0.300 |
| v2 (multilingual e5, claim index) | 300 | 47.0% | 83.0% | 88.0% | 0.625 |

Same-language queries (v2 query is near-identical to the indexed claim, so v2's number is a SANITY CHECK, not a result):
- v1_orig: R@1 29.0%, R@5 39.3%, MRR 0.331
- v2_orig: R@1 95.7%, R@5 98.3%, MRR 0.968

Recall@5 by query language: bn (n=12): v1 0.0% / v2 75.0%; en (n=116): v1 91.4% / v2 94.0%; gu (n=18): v1 5.6% / v2 100.0%; hi (n=85): v1 5.9% / v2 78.8%; ml (n=16): v1 0.0% / v2 50.0%; mr (n=17): v1 0.0% / v2 70.6%; ne (n=1): v1 0.0% / v2 0.0%; pa (n=4): v1 0.0% / v2 100.0%; ta (n=13): v1 0.0% / v2 69.2%; te (n=13): v1 0.0% / v2 69.2%; ur (n=5): v1 0.0% / v2 80.0%

## [test] Veracity, own fact-check removed ('unseen')
n = 968, gold = {'FALSE': 732, 'TRUE': 7, 'MISLEADING': 229}; config = {'use_reranker': True, 'match_threshold': 0.88, 'stance_threshold': 0.5}

| System | Accuracy [95% CI] | Macro-F1 [95% CI] | Coverage | F1 FALSE | F1 MISLEADING | F1 TRUE |
|---|---|---|---|---|---|---|
| CrediCheck v2 | 33.9% [30.8%, 36.9%] | 0.266 [0.240, 0.291] | 81.5% | 0.507 | 0.274 | 0.019 (support 7) |
| majority | 75.6% [72.9%, 78.3%] | 0.287 [0.281, 0.293] | 100.0% | 0.861 | 0.000 | 0.000 (support 7) |
| nearest_neighbour_rating | 48.3% [45.2%, 51.5%] | 0.434 [0.333, 0.562] | 66.4% | 0.636 | 0.416 | 0.250 (support 7) |
| tfidf_lr | 78.4% [75.7%, 81.0%] | 0.494 [0.474, 0.515] | 100.0% | 0.848 | 0.634 | 0.000 (support 7) |

v2 decision path: {'nli': 778, 'matched_fact_check': 190}
- matched_fact_check: n=190, accuracy 72.6%
- nli: n=778, accuracy 24.4%

v2 confusion (gold -> predicted): {'FALSE': {'ABSTAIN': 140, 'TRUE': 257, 'FALSE': 280, 'MISLEADING': 55}, 'MISLEADING': {'FALSE': 92, 'ABSTAIN': 36, 'TRUE': 56, 'MISLEADING': 45}, 'TRUE': {'ABSTAIN': 3, 'TRUE': 3, 'FALSE': 1}}

v2 accuracy by language: bn (n=15) 26.7%; en (n=190) 43.2%; hi (n=746) 31.9%; id (n=2) 0.0%; ml (n=3) 0.0%; mr (n=9) 22.2%; ta (n=2) 50.0%; ur (n=1) 100.0%

'Seen' SANITY CHECK (own fact-check kept; not a result): n=968, stored rating returned correctly 99.4%, not matched 0.6%

## [dev] Cross-lingual claim matching (query translated to another language)
| System | n | R@1 | R@5 | R@10 | MRR@10 |
|---|---|---|---|---|---|
| v1 (translate->EN, mpnet, v1 index) | 150 | 37.3% | 45.3% | 47.3% | 0.406 |
| v2 (multilingual e5, claim index) | 150 | 48.7% | 80.7% | 87.3% | 0.624 |

Same-language queries (v2 query is near-identical to the indexed claim, so v2's number is a SANITY CHECK, not a result):
- v1_orig: R@1 38.0%, R@5 44.7%, MRR 0.416
- v2_orig: R@1 98.0%, R@5 99.3%, MRR 0.986

Recall@5 by query language: bn (n=4): v1 0.0% / v2 25.0%; en (n=69): v1 95.7% / v2 95.7%; gu (n=7): v1 0.0% / v2 100.0%; hi (n=35): v1 5.7% / v2 65.7%; ml (n=7): v1 0.0% / v2 57.1%; mr (n=4): v1 0.0% / v2 50.0%; ne (n=2): v1 0.0% / v2 50.0%; pa (n=2): v1 0.0% / v2 50.0%; ta (n=10): v1 0.0% / v2 90.0%; te (n=6): v1 0.0% / v2 83.3%; ur (n=4): v1 0.0% / v2 50.0%

## [dev] Veracity, own fact-check removed ('unseen')
n = 428, gold = {'FALSE': 317, 'TRUE': 1, 'MISLEADING': 110}; config = {'use_reranker': True, 'match_threshold': 0.88, 'stance_threshold': 0.5}

| System | Accuracy [95% CI] | Macro-F1 [95% CI] | Coverage | F1 FALSE | F1 MISLEADING | F1 TRUE |
|---|---|---|---|---|---|---|
| CrediCheck v2 | 33.2% [29.0%, 37.4%] | 0.244 [0.208, 0.280] | 82.9% | 0.515 | 0.218 | 0.000 (support 1) |
| majority | 74.1% [70.1%, 78.3%] | 0.284 [0.275, 0.293] | 100.0% | 0.851 | 0.000 | 0.000 (support 1) |
| nearest_neighbour_rating | 50.5% [46.0%, 55.1%] | 0.377 [0.342, 0.413] | 65.9% | 0.656 | 0.476 | 0.000 (support 1) |
| tfidf_lr | 76.2% [71.7%, 80.1%] | 0.473 [0.441, 0.504] | 100.0% | 0.833 | 0.584 | 0.000 (support 1) |

v2 decision path: {'nli': 339, 'matched_fact_check': 89}
- matched_fact_check: n=89, accuracy 70.8%
- nli: n=339, accuracy 23.3%

v2 confusion (gold -> predicted): {'FALSE': {'ABSTAIN': 57, 'TRUE': 113, 'FALSE': 126, 'MISLEADING': 21}, 'MISLEADING': {'TRUE': 33, 'FALSE': 46, 'MISLEADING': 16, 'ABSTAIN': 15}, 'TRUE': {'ABSTAIN': 1}}

v2 accuracy by language: bn (n=4) 25.0%; en (n=64) 54.7%; hi (n=354) 29.9%; mr (n=3) 0.0%; ne (n=1) 0.0%; ta (n=2) 0.0%

Dev tuning: 48 configurations; selected {'use_reranker': True, 'match_threshold': 0.88, 'stance_threshold': 0.5, 'macro_f1': 0.24434149938093844, 'accuracy': 0.3317757009345794}

_Caveat: FactDrill is almost entirely debunked claims; TRUE-class figures rest on very few examples and FALSE-vs-TRUE discrimination cannot be measured on this data. Labels are publisher ratings extracted by pattern matching (spot-checked, not human-annotated); rows without an explicit rating are not evaluated._
