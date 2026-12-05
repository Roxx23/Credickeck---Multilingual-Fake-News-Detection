"""
v2 step 2: multilingual claim-matching index.

Embeds every fact-checked CLAIM (falls back to the summary when the claim is
empty) with intfloat/multilingual-e5-base, using e5's "query: " prefix on both
sides (e5's recommendation for symmetric similarity tasks), L2-normalised, in an
inner-product FAISS index (= cosine similarity). Row i of the index = row i of
fact_base_clean.parquet.

Writes (never overwrites the v1 files):
  data/v2/claims_e5.npy
  data/v2/faiss_claims_e5.index
  data/v2/index_meta.json   model, commit, prefix, text column, row count, checksum
"""
import hashlib
import json
import os
import time

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("CREDICHECK_DATA_DIR", os.path.join(ROOT, "data"))
OUT = os.path.join(DATA, "v2")
MODEL = "intfloat/multilingual-e5-base"
PREFIX = "query: "
MAX_SEQ = 256  # claims: median ~675 chars; 256 tokens covers the opening, where the claim is stated


def doc_texts(df):
    claim = df["claim"].fillna("").astype(str).str.strip()
    summ = df["summary"].fillna("").astype(str).str.strip()
    return [c if len(c) > 10 else s for c, s in zip(claim, summ)]


def main():
    os.makedirs(OUT, exist_ok=True)
    df = pd.read_parquet(os.path.join(DATA, "fact_base_clean.parquet"), columns=["claim", "summary"])
    texts = [PREFIX + t for t in doc_texts(df)]
    model = SentenceTransformer(MODEL)
    model.max_seq_length = MAX_SEQ
    t0 = time.time()
    emb = model.encode(texts, batch_size=32, show_progress_bar=True,
                       normalize_embeddings=True, convert_to_numpy=True).astype("float32")
    print(f"encoded {len(texts)} in {(time.time() - t0) / 60:.1f} min")
    np.save(os.path.join(OUT, "claims_e5.npy"), emb)
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    faiss.write_index(index, os.path.join(OUT, "faiss_claims_e5.index"))

    try:
        from huggingface_hub import HfApi
        sha = HfApi().model_info(MODEL).sha
    except Exception:
        sha = None
    meta = {"model": MODEL, "model_commit": sha, "prefix": PREFIX, "max_seq_length": MAX_SEQ,
            "text": "claim (summary if claim <= 10 chars)", "normalized": True,
            "metric": "inner_product", "n": int(index.ntotal), "dim": int(emb.shape[1]),
            "parquet_sha256": hashlib.sha256(open(os.path.join(DATA, "fact_base_clean.parquet"), "rb")
                                             .read()).hexdigest()}
    with open(os.path.join(OUT, "index_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
