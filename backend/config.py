# backend/config.py
"""Central configuration for CrediCheck v2.

Every path and model name lives here (v1 hard-coded C:/Users/DELL/... paths in
each module). Override the data folder with the CREDICHECK_DATA_DIR env var.

Thresholds marked "tuned on dev" were chosen on the DEV split only
(data/v2/labels_v2.parquet, split == "dev"); see eval_v2/dev_tuning.json.
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("CREDICHECK_DATA_DIR", os.path.join(ROOT, "data"))
V2_DIR = os.path.join(DATA_DIR, "v2")

PARQUET_PATH = os.path.join(DATA_DIR, "fact_base_clean.parquet")
LABELS_PATH = os.path.join(V2_DIR, "labels_v2.parquet")      # scripts/v2_labels_and_split.py
INDEX_PATH = os.path.join(V2_DIR, "faiss_claims_e5.index")   # scripts/v2_build_index.py
INDEX_META_PATH = os.path.join(V2_DIR, "index_meta.json")

# --- retrieval (multilingual claim matching; no translation needed) ---
EMBEDDER = "intfloat/multilingual-e5-base"
EMBED_PREFIX = "query: "          # must match index_meta.json
EMBED_MAX_SEQ = 256
RETRIEVE_K = 5

# --- re-ranking (multilingual cross-encoder) ---
RERANKER = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
USE_RERANKER = os.environ.get("CREDICHECK_USE_RERANKER", "1") == "1"   # tuned on dev
RERANK_N = 3

# --- stance (multilingual NLI on the fact-check's conclusion) ---
NLI_MODEL = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
CONCLUSION_SENTENCES = 4          # last N sentences of the article = where the verdict is
NLI_MAX_LENGTH = 512

# --- verdict ---
# If the best match is at least this similar (cosine) and has a publisher
# rating, return that rating ("previously fact-checked claim").  tuned on dev
MATCH_THRESHOLD = float(os.environ.get("CREDICHECK_MATCH_THRESHOLD", "0.88"))
# Minimum NLI probability for a support/contradict stance to count.  tuned on dev
STANCE_THRESHOLD = float(os.environ.get("CREDICHECK_STANCE_THRESHOLD", "0.5"))

# Verdict model: "v2" = hand-written rules above; "v3" = learned combiner chosen on dev
# (backend/verdict_v3.py, data/v2/verdict_v3.json, evaluate_v3.py).
VERDICT_MODEL = os.environ.get("CREDICHECK_VERDICT_MODEL", "v3")

# publisher rating (labels_v2) -> app verdict
RATING_TO_VERDICT = {"FALSE": "FAKE", "MISLEADING": "MISLEADING", "TRUE": "TRUE", "SATIRE": "MISLEADING"}
