# backend/retrieval.py  (v2)
"""Multilingual claim matching.

v1 queried an index of unknown origin (faiss_index.bin matched neither the
documented model nor text column) with an English-only model after translating
the query. v2 embeds the ORIGINAL-language query with multilingual-e5 and
searches an index of fact-checked claims built by scripts/v2_build_index.py
with the same model and prefix. The index metadata is checked at load time.
"""
import json

import faiss
import pandas as pd
from sentence_transformers import SentenceTransformer

from backend import config

docs_df = pd.read_parquet(config.PARQUET_PATH, columns=["claim", "summary", "full_text", "source"])
docs_df = docs_df.reset_index(drop=True)
for _c in ["claim", "summary", "full_text", "source"]:
    docs_df[_c] = docs_df[_c].fillna("").astype(str)

try:
    _labels = pd.read_parquet(config.LABELS_PATH)
    LABELS = _labels.set_index("row_id")["label_v2"].reindex(range(len(docs_df))).tolist()
except FileNotFoundError:
    LABELS = [None] * len(docs_df)

with open(config.INDEX_META_PATH) as f:
    INDEX_META = json.load(f)
faiss_index = faiss.read_index(config.INDEX_PATH)

# fail loudly if the index does not belong to this fact base / model
if faiss_index.ntotal != len(docs_df) or INDEX_META.get("n") != len(docs_df):
    raise RuntimeError(f"index has {faiss_index.ntotal} vectors, fact base has {len(docs_df)} rows")
if INDEX_META.get("model") != config.EMBEDDER or INDEX_META.get("prefix") != config.EMBED_PREFIX:
    raise RuntimeError(f"index built with {INDEX_META.get('model')!r}/{INDEX_META.get('prefix')!r}, "
                       f"app queries with {config.EMBEDDER!r}/{config.EMBED_PREFIX!r}")

_embedder = None


def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(config.EMBEDDER)
        _embedder.max_seq_length = config.EMBED_MAX_SEQ
    return _embedder


def embed_query(query: str):
    return get_embedder().encode([config.EMBED_PREFIX + query], normalize_embeddings=True,
                                 convert_to_numpy=True).astype("float32")


def doc_record(idx: int, score: float) -> dict:
    row = docs_df.iloc[idx]
    return {
        "idx": int(idx),
        "score": float(score),             # cosine similarity (higher = more similar)
        "claim": row["claim"],
        "summary": row["summary"],
        "full_text": row["full_text"],
        "source": row["source"],
        "rating": LABELS[idx],             # publisher rating if known, else None
    }


def retrieve_top_facts(query: str, top_k: int = config.RETRIEVE_K, exclude=None, q_vec=None):
    """Top-k fact-checks for a claim (any language). `exclude` = row ids to skip
    (used by the evaluation's 'unseen' setting)."""
    if not query.strip():
        return []
    exclude = set(exclude or ())
    if q_vec is None:
        q_vec = embed_query(query)
    D, I = faiss_index.search(q_vec, top_k + len(exclude))
    out = []
    for dist, idx in zip(D[0], I[0]):
        if idx == -1 or int(idx) in exclude:
            continue
        out.append(doc_record(int(idx), float(dist)))
        if len(out) == top_k:
            break
    return out
