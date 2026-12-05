"""
v3: a second multilingual index over the fact-check SUMMARIES (first sentences of the investigation),
same model and prefix as the v2 claim index (scripts/v2_build_index.py), max_seq_length 128 (summaries
are short; this halves encoding time on CPU). Row i = row i of fact_base_clean.parquet.

Writes (new files only):  data/v2/summaries_e5.npy, data/v2/faiss_summaries_e5.index, data/v2/summary_index_meta.json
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
MODEL, PREFIX, MAX_SEQ = "intfloat/multilingual-e5-base", "query: ", 128


def main():
    df = pd.read_parquet(os.path.join(DATA, "fact_base_clean.parquet"), columns=["claim", "summary"])
    summ = df["summary"].fillna("").astype(str).str.strip()
    claim = df["claim"].fillna("").astype(str).str.strip()
    texts = [PREFIX + (s if len(s) > 10 else c) for s, c in zip(summ, claim)]
    model = SentenceTransformer(MODEL)
    model.max_seq_length = MAX_SEQ
    t0 = time.time()
    emb = model.encode(texts, batch_size=32, show_progress_bar=True, normalize_embeddings=True,
                       convert_to_numpy=True).astype("float32")
    print(f"encoded {len(texts)} in {(time.time() - t0) / 60:.1f} min", flush=True)
    np.save(os.path.join(OUT, "summaries_e5.npy"), emb)
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    faiss.write_index(index, os.path.join(OUT, "faiss_summaries_e5.index"))
    meta = {"model": MODEL, "prefix": PREFIX, "max_seq_length": MAX_SEQ, "text": "summary (claim if summary <= 10 chars)",
            "normalized": True, "metric": "inner_product", "n": int(index.ntotal), "dim": int(emb.shape[1]),
            "parquet_sha256": hashlib.sha256(open(os.path.join(DATA, "fact_base_clean.parquet"), "rb").read()).hexdigest()}
    with open(os.path.join(OUT, "summary_index_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
