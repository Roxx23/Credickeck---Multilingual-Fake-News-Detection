# backend/reranker.py  (v2)
"""Optional re-ranking with a MULTILINGUAL cross-encoder.

v1 used cross-encoder/ms-marco-MiniLM-L-6-v2 (English question->passage model)
on translated queries vs. mostly non-English summaries; it lowered top-1
accuracy from 79.7% to 42.8% in the v1 evaluation. v2 compares the query with
each candidate's fact-checked CLAIM using an mMARCO multilingual cross-encoder.
Whether it is used at all (config.USE_RERANKER) is decided on the dev split.
"""
from typing import Dict, List

from sentence_transformers import CrossEncoder

from backend import config

_ce = None


def _get_ce():
    global _ce
    if _ce is None:
        _ce = CrossEncoder(config.RERANKER, max_length=512)
    return _ce


def rerank_with_cross_encoder(query: str, candidates: List[Dict], top_n: int = config.RERANK_N) -> List[Dict]:
    if not candidates:
        return []
    texts = [(c.get("claim") or c.get("summary") or "")[:1024] for c in candidates]
    scores = _get_ce().predict([[query, t] for t in texts])
    for c, s in zip(candidates, scores):
        c["_rerank_score"] = float(s)
    # ties broken by retrieval similarity (v1 sorted ties by L2 distance descending, i.e. worst first)
    ranked = sorted(candidates, key=lambda x: (x["_rerank_score"], x.get("score", 0.0)), reverse=True)
    return ranked[:top_n]
