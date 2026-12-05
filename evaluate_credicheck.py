"""
evaluate_credicheck.py
======================

Honest, reproducible evaluation of the CrediCheck pipeline.

Put this file in the ROOT of the CrediCheck repo (next to streamlit_app.py)
and run it from there:

    python evaluate_credicheck.py --n 300

It uses the SAME data files and models as the app:
  * fact base:   fact_base_clean.parquet   (built by backend/prepare_factbase.py)
  * embeddings:  fact_embeddings.npy + faiss_index.bin
  * retriever:   the embedding model that actually produced the index
                 (checked automatically, see "index check" below)
  * re-ranker:   cross-encoder/ms-marco-MiniLM-L-6-v2   (backend/reranker.py)
  * stance:      cross-encoder/nli-deberta-base        (backend/stance_ml.py)
  * translation: deep_translator GoogleTranslator + langdetect (backend/translate.py)
  * verdict:     the same majority-vote rule as aggregate_ml_verdict()

What it measures
----------------
1. Index check      - which embedding model the FAISS index was built with.
2. Retrieval        - for each test claim, is ITS OWN fact-check retrieved?
                      Recall@1/@5/@10 and MRR (claim-matching task).
3. Re-ranking       - Recall@1 within the top-5 before vs. after the cross-encoder.
4. Veracity         - final verdict vs. the fact base label, in two settings:
                        (a) "seen":   the claim's own fact-check is in the index
                                      (how the app behaves for already-checked claims)
                        (b) "unseen": the claim's own fact-check is REMOVED
                                      (how it behaves on a new claim)
                      compared with a majority-class baseline and a TF-IDF +
                      logistic-regression baseline trained on the other claims.
5. Per-language     - the above broken down by detected claim language.
6. Latency          - wall-clock seconds per claim for the full pipeline.

Outputs (in ./eval_results/):
  results.json   - every number
  results.md     - human-readable summary  <-- send this file back
  per_claim.csv  - one row per test claim (for checking / error analysis)

IMPORTANT CAVEAT (state this in the paper):
  The "verdict" labels in fact_base_clean.parquet were produced by keyword
  matching on the fact-checkers' investigation text (prepare_factbase.py),
  not by humans. Accuracy is measured against these automatic labels.
"""

import argparse
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Defaults = the paths hard-coded in backend/retrieval.py. Override with flags.
# --------------------------------------------------------------------------
DEFAULT_DATA_DIR = "C:/Users/DELL/OneDrive/Documents/SEM 5/EDAI-5/edai5-rag/data"

MPNET = "sentence-transformers/all-mpnet-base-v2"
E5 = "intfloat/multilingual-e5-base"
RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
NLI_MODEL = "cross-encoder/nli-deberta-base"
NLI_LABELS = {0: "contradict", 1: "neutral", 2: "support"}

# --------------------------------------------------------------------------
# Optional local translator (--translator nllb). NOT what the app uses (the app
# uses Google Translate); added because Google rate-limited the evaluation
# machine (HTTP 429). Any results produced with it must say so.
# --------------------------------------------------------------------------
NLLB_MODEL = "facebook/nllb-200-distilled-600M"
# langdetect code -> NLLB (FLORES-200) code. Codes not listed are left
# untranslated, mirroring the app, which treats unsupported/undetected
# languages as English.
LANGDETECT_TO_NLLB = {
    "af": "afr_Latn", "ar": "arb_Arab", "bg": "bul_Cyrl", "bn": "ben_Beng", "ca": "cat_Latn",
    "cs": "ces_Latn", "cy": "cym_Latn", "da": "dan_Latn", "de": "deu_Latn", "el": "ell_Grek",
    "es": "spa_Latn", "et": "est_Latn", "fa": "pes_Arab", "fi": "fin_Latn", "fr": "fra_Latn",
    "gu": "guj_Gujr", "he": "heb_Hebr", "hi": "hin_Deva", "hr": "hrv_Latn", "hu": "hun_Latn",
    "id": "ind_Latn", "it": "ita_Latn", "ja": "jpn_Jpan", "kn": "kan_Knda", "ko": "kor_Hang",
    "lt": "lit_Latn", "lv": "lvs_Latn", "mk": "mkd_Cyrl", "ml": "mal_Mlym", "mr": "mar_Deva",
    "ne": "npi_Deva", "nl": "nld_Latn", "no": "nob_Latn", "pa": "pan_Guru", "pl": "pol_Latn",
    "pt": "por_Latn", "ro": "ron_Latn", "ru": "rus_Cyrl", "sk": "slk_Latn", "sl": "slv_Latn",
    "so": "som_Latn", "sq": "als_Latn", "sv": "swe_Latn", "sw": "swh_Latn", "ta": "tam_Taml",
    "te": "tel_Telu", "th": "tha_Thai", "tl": "tgl_Latn", "tr": "tur_Latn", "uk": "ukr_Cyrl",
    "ur": "urd_Arab", "vi": "vie_Latn", "zh-cn": "zho_Hans", "zh-tw": "zho_Hant",
}
NLLB_CHUNK_TOKENS = 200   # NLLB is trained on sentences; long inputs are split
NLLB_BATCH = 8

# The app's verdicts mapped onto the fact base's label names
VERDICT_TO_GOLD = {
    "FAKE": "FAKE",
    "TRUE": "REAL",
    "MISLEADING": "PARTLY TRUE",
    "UNVERIFIED": "UNVERIFIED",
}


# ==========================================================================
# Translation (same calls as backend/translate.py, plus caching and retries)
# ==========================================================================
class Translator:
    def __init__(self, enabled=True, sleep=0.15, backend="google"):
        self.enabled = enabled
        self.sleep = sleep
        self.backend = backend if enabled else None
        self.cache = {}
        self.calls = 0
        self.failures = 0
        if enabled and backend == "nllb":
            import torch
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
            from langdetect import detect, DetectorFactory
            DetectorFactory.seed = 0
            self._detect = detect
            self._torch = torch
            self._tok = AutoTokenizer.from_pretrained(NLLB_MODEL)
            self._mt = AutoModelForSeq2SeqLM.from_pretrained(NLLB_MODEL).eval()
            self._en_id = self._tok.convert_tokens_to_ids("eng_Latn")
        elif enabled:
            from deep_translator import GoogleTranslator
            from langdetect import detect, DetectorFactory
            DetectorFactory.seed = 0
            self._GT = GoogleTranslator
            self._detect = detect
            supported = GoogleTranslator().get_supported_languages(as_dict=True)
            self._codes = set(supported.values())
        else:
            from langdetect import detect, DetectorFactory
            DetectorFactory.seed = 0
            self._detect = detect

    def detect(self, text):
        try:
            return self._detect(text)
        except Exception:
            return "unknown"

    def _safe(self, code):
        code = (code or "en").lower().strip()
        special = {"zh-cn": "zh-CN", "zh-tw": "zh-TW", "he": "iw", "pt-br": "pt"}
        if code in special:
            return special[code]
        return code if code in self._codes else "en"

    # ---- NLLB (local) ----------------------------------------------------
    def _nllb_chunks(self, text):
        """One sentence per chunk (split on ., !, ?, Devanagari danda, newlines):
        NLLB is a sentence-level model and silently drops content when several
        sentences are given as one input. A sentence longer than
        NLLB_CHUNK_TOKENS tokens is cut into token windows."""
        sents = [s.strip() for s in re.split(r"(?<=[.!?।॥])\s+|\n+", text) if s.strip()]
        chunks = []
        for s in sents:
            ids = self._tok(s, add_special_tokens=False)["input_ids"]
            if len(ids) > NLLB_CHUNK_TOKENS:
                for k in range(0, len(ids), NLLB_CHUNK_TOKENS):
                    chunks.append(self._tok.decode(ids[k:k + NLLB_CHUNK_TOKENS]))
            else:
                chunks.append(s)
        return chunks

    def _nllb_translate(self, text, src_code):
        self._tok.src_lang = src_code
        out = []
        chunks = self._nllb_chunks(text)
        for b in range(0, len(chunks), NLLB_BATCH):
            batch = chunks[b:b + NLLB_BATCH]
            enc = self._tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=512)
            max_new = min(512, int(enc["input_ids"].shape[1] * 2) + 20)
            with self._torch.inference_mode():
                gen = self._mt.generate(**enc, forced_bos_token_id=self._en_id,
                                        num_beams=1, do_sample=False, max_new_tokens=max_new)
            out.extend(self._tok.batch_decode(gen, skip_special_tokens=True))
        return " ".join(o.strip() for o in out if o.strip())

    def to_english(self, text):
        if not self.enabled or not text or not text.strip():
            return text
        key = text[:2000]
        if key in self.cache:
            return self.cache[key]
        if self.backend == "nllb":
            src = LANGDETECT_TO_NLLB.get(self.detect(text).lower())
            if src is None:   # English, undetectable, or unsupported -> as-is (like the app)
                self.cache[key] = text
                return text
            out = text
            try:
                self.calls += 1
                out = self._nllb_translate(text[:4900], src) or text   # same cap as the Google path
            except Exception as e:
                self.failures += 1
                print("NLLB translation failed:", repr(e))
            self.cache[key] = out
            return out
        src = self._safe(self.detect(text))
        if src == "en":
            self.cache[key] = text
            return text
        out = text
        for attempt in range(3):
            try:
                self.calls += 1
                # GoogleTranslator rejects inputs > 5000 chars
                out = self._GT(source=src, target="en").translate(text[:4900]) or text
                break
            except Exception:
                time.sleep(1.5 * (attempt + 1))
        else:
            self.failures += 1
        time.sleep(self.sleep)
        self.cache[key] = out
        return out


# ==========================================================================
# Helpers
# ==========================================================================
def split_sentences(text):
    try:
        import nltk
        try:
            nltk.data.find("tokenizers/punkt")
        except LookupError:
            nltk.download("punkt", quiet=True)
        try:
            nltk.data.find("tokenizers/punkt_tab")
        except LookupError:
            try:
                nltk.download("punkt_tab", quiet=True)
            except Exception:
                pass
        sents = nltk.tokenize.sent_tokenize(text)
    except Exception:
        sents = re.split(r"(?<=[.!?])\s+", text)
    sents = [s for s in sents if s.strip()]
    return sents or [text]


def softmax(x):
    x = np.asarray(x, dtype="float64")
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def aggregate_verdict(stances):
    """Exact copy of backend/stance_ml.aggregate_ml_verdict logic."""
    if not stances:
        return "UNVERIFIED", 0.0
    support = [s for s in stances if s["stance"] == "support"]
    contra = [s for s in stances if s["stance"] == "contradict"]
    best = max(s["conf"] for s in stances)
    if best < 60:
        return "USE_ML_MODEL", best
    if len(contra) > len(support):
        return "FAKE", best
    if len(support) > len(contra):
        return "TRUE", best
    if support and contra:
        return "MISLEADING", best
    return "UNVERIFIED", best


def norm_key(t):
    return re.sub(r"\s+", " ", str(t).strip().lower())


def binary_metrics(gold, pred, positive_labels=("FAKE", "REAL")):
    """Accuracy and macro-F1 over items whose gold is FAKE/REAL.
    Predictions outside FAKE/REAL count as wrong (not dropped)."""
    pairs = [(g, p) for g, p in zip(gold, pred) if g in positive_labels]
    n = len(pairs)
    if n == 0:
        return {"n": 0}
    acc = sum(g == p for g, p in pairs) / n
    f1s = {}
    for lab in positive_labels:
        tp = sum(g == lab and p == lab for g, p in pairs)
        fp = sum(g != lab and p == lab for g, p in pairs)
        fn = sum(g == lab and p != lab for g, p in pairs)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s[lab] = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    answered = [(g, p) for g, p in pairs if p in positive_labels]
    acc_answered = (sum(g == p for g, p in answered) / len(answered)) if answered else None
    return {
        "n": n,
        "accuracy": acc,
        "macro_f1": float(np.mean(list(f1s.values()))),
        "f1_per_class": f1s,
        "coverage": len(answered) / n,
        "accuracy_when_answered": acc_answered,
    }


def confusion(gold, pred):
    labs_g = sorted(set(gold))
    labs_p = sorted(set(pred))
    table = {g: {p: 0 for p in labs_p} for g in labs_g}
    for g, p in zip(gold, pred):
        table[g][p] += 1
    return table


def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


# ==========================================================================
# Main
# ==========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--parquet", default=None, help="default: <data-dir>/fact_base_clean.parquet")
    ap.add_argument("--embeddings", default=None, help="default: <data-dir>/fact_embeddings.npy")
    ap.add_argument("--faiss", default=None, help="default: <data-dir>/faiss_index.bin")
    ap.add_argument("--n", type=int, default=300, help="number of test claims")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--retrieve-k", type=int, default=5, help="app uses 5")
    ap.add_argument("--rerank-n", type=int, default=3, help="app uses 3")
    ap.add_argument("--no-translate", action="store_true",
                    help="skip Google Translate (faster, but not how the app works)")
    ap.add_argument("--translator", choices=["google", "nllb"], default="google",
                    help="google = what the app uses; nllb = local " + NLLB_MODEL +
                         " (use if Google is blocked/rate-limited; must be disclosed)")
    ap.add_argument("--embedder", default="auto", help="auto | mpnet | e5 | <model name>")
    ap.add_argument("--out", default="eval_results")
    args = ap.parse_args()

    pq = args.parquet or os.path.join(args.data_dir, "fact_base_clean.parquet")
    embp = args.embeddings or os.path.join(args.data_dir, "fact_embeddings.npy")
    fp = args.faiss or os.path.join(args.data_dir, "faiss_index.bin")
    os.makedirs(args.out, exist_ok=True)

    import faiss
    from sentence_transformers import SentenceTransformer, CrossEncoder

    print("Loading fact base:", pq)
    df = pd.read_parquet(pq).reset_index(drop=True)
    text_col = "summary" if "summary" in df.columns else ("text" if "text" in df.columns else None)
    if text_col is None:
        sys.exit("fact base needs a 'summary' or 'text' column")
    df[text_col] = df[text_col].fillna("").astype(str)
    df["claim"] = df["claim"].fillna("").astype(str)
    df["verdict"] = df["verdict"].fillna("UNVERIFIED").astype(str)

    print("Loading embeddings / FAISS index")
    stored = np.load(embp).astype("float32")
    index = faiss.read_index(fp) if os.path.exists(fp) else None
    if index is None:
        index = faiss.IndexFlatL2(stored.shape[1])
        index.add(stored)
    if index.ntotal != len(df):
        print(f"WARNING: index has {index.ntotal} vectors but fact base has {len(df)} rows. "
              "Results are only valid if row i of the parquet = vector i of the index.")

    results = {"config": vars(args), "n_fact_base": int(len(df)),
               "n_index": int(index.ntotal), "dim": int(stored.shape[1])}

    # ---------------------------------------------------------------
    # 1. Which model built the index?
    # ---------------------------------------------------------------
    rng = random.Random(args.seed)
    probe = rng.sample(range(min(len(df), index.ntotal)), k=min(25, len(df)))
    probe_texts = [df.loc[i, text_col] for i in probe]
    candidates = {"mpnet": MPNET, "e5": E5}
    if args.embedder not in ("auto", "mpnet", "e5"):
        candidates = {"custom": args.embedder}
    check = {}
    check_faiss = {}   # same check, but against the vectors inside the FAISS index the app searches
    try:
        index_probe = np.vstack([index.reconstruct(int(i)) for i in probe]).astype("float32")
    except Exception as e:
        index_probe = None
        check_faiss["error"] = f"could not reconstruct index vectors: {e!r}"
    models = {}
    for name, mname in candidates.items():
        if args.embedder in ("mpnet", "e5") and name != args.embedder:
            continue
        try:
            m = SentenceTransformer(mname)
        except Exception as e:
            check[name] = {"error": str(e)}
            continue
        models[name] = m
        if m.get_sentence_embedding_dimension() != stored.shape[1]:
            check[name] = {"model": mname, "dim_match": False}
            continue
        v = m.encode(probe_texts).astype("float32")
        s = stored[probe]
        cos = (v * s).sum(1) / (np.linalg.norm(v, axis=1) * np.linalg.norm(s, axis=1) + 1e-9)
        check[name] = {"model": mname, "dim_match": True, "mean_cosine_with_stored": float(cos.mean())}
        if index_probe is not None and index_probe.shape[1] == v.shape[1]:
            cf = (v * index_probe).sum(1) / (np.linalg.norm(v, axis=1) * np.linalg.norm(index_probe, axis=1) + 1e-9)
            check_faiss[name] = {"model": mname, "mean_cosine_with_index_vectors": float(cf.mean())}
    results["index_check"] = check
    if index_probe is not None:
        cs = (stored[probe] * index_probe).sum(1) / (
            np.linalg.norm(stored[probe], axis=1) * np.linalg.norm(index_probe, axis=1) + 1e-9)
        check_faiss["embeddings_npy_vs_index_vectors_mean_cosine"] = float(cs.mean())
    check_faiss["index_type"] = type(index).__name__
    check_faiss["index_metric"] = {0: "inner_product", 1: "L2"}.get(getattr(index, "metric_type", -1), "other")
    results["index_check_faiss"] = check_faiss
    print("Index check vs FAISS index vectors:", json.dumps(check_faiss, indent=1))
    scored = {k: v.get("mean_cosine_with_stored", -1) for k, v in check.items()}
    best_name = max(scored, key=scored.get)
    embedder = models[best_name]
    results["embedder_used"] = candidates[best_name]
    results["app_query_embedder"] = MPNET
    results["index_matches_app_embedder"] = bool(best_name == "mpnet" and scored[best_name] > 0.95)
    print("Index check:", json.dumps(check, indent=1))
    print("Using embedder:", candidates[best_name])
    # free the embedding model(s) not used for retrieval (memory only; no effect on results)
    for k in list(models):
        if k != best_name:
            del models[k]
    import gc; gc.collect()

    reranker = CrossEncoder(RERANKER)
    nli = CrossEncoder(NLI_MODEL)
    tr = Translator(enabled=not args.no_translate, backend=args.translator)

    # ---------------------------------------------------------------
    # Duplicate groups: rows with identical summaries count as "gold"
    # ---------------------------------------------------------------
    key_to_rows = defaultdict(set)
    for i, t in enumerate(df[text_col]):
        key_to_rows[norm_key(t)].add(i)

    # ---------------------------------------------------------------
    # Test sample
    # ---------------------------------------------------------------
    eligible = [i for i in range(min(len(df), index.ntotal))
                if len(df.loc[i, "claim"].strip()) > 10 and len(df.loc[i, text_col].strip()) > 10]
    test_ids = sorted(rng.sample(eligible, k=min(args.n, len(eligible))))
    print(f"Evaluating {len(test_ids)} claims")

    # ---------------------------------------------------------------
    # Baselines (trained on fact-base claims NOT in the test sample)
    # ---------------------------------------------------------------
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    test_set = set(test_ids)
    train = df[~df.index.isin(test_set) & df["verdict"].isin(["FAKE", "REAL"])]
    majority = Counter(train["verdict"]).most_common(1)[0][0] if len(train) else "FAKE"
    tfidf_ok = len(set(train["verdict"])) == 2
    if tfidf_ok:
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=100000, sublinear_tf=True)
        Xtr = vec.fit_transform(train["claim"])
        clf = LogisticRegression(max_iter=1000, class_weight="balanced")
        clf.fit(Xtr, train["verdict"])
    results["train_label_counts"] = dict(Counter(train["verdict"]))

    # ---------------------------------------------------------------
    # Pipeline pieces
    # ---------------------------------------------------------------
    def search(q_en, k):
        q = embedder.encode([q_en]).astype("float32")
        D, I = index.search(q, k)
        return [int(i) for i in I[0] if i != -1]

    def rerank(q_en, ids, top_n):
        if not ids:
            return []
        texts = [df.loc[i, text_col][:1024] for i in ids]
        scores = reranker.predict([[q_en, t] for t in texts])
        order = sorted(range(len(ids)), key=lambda j: float(scores[j]), reverse=True)
        return [ids[j] for j in order[:top_n]]

    def stance_for(q_en, doc_id):
        ev = tr.to_english(df.loc[doc_id, text_col])
        sents = split_sentences(ev)
        logits = nli.predict([(q_en, s) for s in sents])
        probs = softmax(np.atleast_2d(logits))
        best = None
        for s, p in zip(sents, probs):
            lab = NLI_LABELS[int(np.argmax(p))]
            conf = float(p.max()) * 100
            if best is None or conf > best["conf"]:
                best = {"stance": lab, "conf": conf, "sentence": s}
        return best

    def verdict_for(q_en, evidence_ids):
        stances = [stance_for(q_en, i) for i in evidence_ids]
        v, c = aggregate_verdict(stances)
        return v, c, stances

    # ---------------------------------------------------------------
    # Run
    # ---------------------------------------------------------------
    rows = []
    t_all = time.time()
    for n_done, i in enumerate(test_ids, 1):
        claim = df.loc[i, "claim"]
        gold = df.loc[i, "verdict"]
        gold_rows = key_to_rows[norm_key(df.loc[i, text_col])] | {i}
        lang = tr.detect(claim)

        t0 = time.time()
        q_en = tr.to_english(claim)

        # --- retrieval (claim matching) ---
        top10 = search(q_en, 10)
        rank = next((r + 1 for r, d in enumerate(top10) if d in gold_rows), None)

        # --- re-ranking inside the app's top-k ---
        topk = top10[: args.retrieve_k]
        rr_all = rerank(q_en, topk, len(topk))
        before_r1 = bool(topk and topk[0] in gold_rows)
        after_r1 = bool(rr_all and rr_all[0] in gold_rows)

        # --- (a) SEEN: app behaviour as-is ---
        ev_seen = rr_all[: args.rerank_n]
        v_seen, c_seen, _ = verdict_for(q_en, ev_seen)
        latency = time.time() - t0

        # --- (b) UNSEEN: drop the claim's own fact-check ---
        pool = [d for d in search(q_en, args.retrieve_k + len(gold_rows) + 5) if d not in gold_rows][: args.retrieve_k]
        ev_unseen = rerank(q_en, pool, args.rerank_n)
        v_unseen, c_unseen, _ = verdict_for(q_en, ev_unseen)

        # --- baselines ---
        tfidf_pred = clf.predict(vec.transform([claim]))[0] if tfidf_ok else None

        def mapped(v):
            if v == "USE_ML_MODEL":
                # app falls back to its ML model; we use the TF-IDF baseline here
                return tfidf_pred if tfidf_pred else "ABSTAIN"
            return VERDICT_TO_GOLD.get(v, v)

        rows.append({
            "row_id": i, "lang": lang, "gold": gold,
            "claim": claim[:300], "claim_en": (q_en or "")[:300],
            "gold_rank_top10": rank,
            "rerank_before_r1": before_r1, "rerank_after_r1": after_r1,
            "gold_in_topk": bool(any(d in gold_rows for d in topk)),
            "seen_raw": v_seen, "seen_conf": round(c_seen, 1), "seen_pred": mapped(v_seen),
            "unseen_raw": v_unseen, "unseen_conf": round(c_unseen, 1), "unseen_pred": mapped(v_unseen),
            "tfidf_pred": tfidf_pred, "majority_pred": majority,
            "latency_s": round(latency, 3),
        })
        if n_done % 10 == 0 or n_done == len(test_ids):
            el = time.time() - t_all
            print(f"  {n_done}/{len(test_ids)} done  ({el/60:.1f} min, ~{el/n_done*(len(test_ids)-n_done)/60:.1f} min left)")

    per = pd.DataFrame(rows)
    per.to_csv(os.path.join(args.out, "per_claim.csv"), index=False, encoding="utf-8-sig")

    # ---------------------------------------------------------------
    # Metrics
    # ---------------------------------------------------------------
    def retrieval_stats(sub):
        ranks = sub["gold_rank_top10"]
        n = len(sub)
        return {
            "n": n,
            "recall@1": float((ranks == 1).sum() / n) if n else None,
            "recall@5": float((ranks.notna() & (ranks <= 5)).sum() / n) if n else None,
            "recall@10": float(ranks.notna().sum() / n) if n else None,
            "mrr@10": float(ranks.fillna(np.inf).apply(lambda r: 0 if r == np.inf else 1 / r).mean()) if n else None,
        }

    R = results
    R["n_test"] = int(len(per))
    R["test_label_counts"] = dict(Counter(per["gold"]))
    R["test_language_counts"] = dict(Counter(per["lang"]))
    R["retrieval"] = retrieval_stats(per)
    ink = per[per["gold_in_topk"]]
    R["reranking"] = {
        "n_with_gold_in_topk": int(len(ink)),
        "top1_before": float(ink["rerank_before_r1"].mean()) if len(ink) else None,
        "top1_after": float(ink["rerank_after_r1"].mean()) if len(ink) else None,
        "top1_before_all": float(per["rerank_before_r1"].mean()),
        "top1_after_all": float(per["rerank_after_r1"].mean()),
    }
    g = per["gold"].tolist()
    R["veracity_binary"] = {
        "pipeline_seen": binary_metrics(g, per["seen_pred"].tolist()),
        "pipeline_unseen": binary_metrics(g, per["unseen_pred"].tolist()),
        "tfidf_baseline": binary_metrics(g, per["tfidf_pred"].fillna("NONE").tolist()) if tfidf_ok else None,
        "majority_baseline": binary_metrics(g, per["majority_pred"].tolist()),
    }
    R["fallback_rate"] = {
        "seen": float((per["seen_raw"] == "USE_ML_MODEL").mean()),
        "unseen": float((per["unseen_raw"] == "USE_ML_MODEL").mean()),
    }
    R["raw_verdict_counts"] = {
        "seen": dict(Counter(per["seen_raw"])),
        "unseen": dict(Counter(per["unseen_raw"])),
    }
    R["confusion_seen"] = confusion(g, per["seen_pred"].tolist())
    R["confusion_unseen"] = confusion(g, per["unseen_pred"].tolist())
    lat = per["latency_s"]
    R["latency_s"] = {"mean": float(lat.mean()), "median": float(lat.median()),
                      "p90": float(lat.quantile(0.9))}
    R["translation"] = {"api_calls": tr.calls, "failures": tr.failures, "enabled": tr.enabled,
                        "backend": tr.backend,
                        "model": NLLB_MODEL if tr.backend == "nllb" else
                                 ("Google Translate (deep_translator)" if tr.backend == "google" else None)}

    by_lang = {}
    for lang, sub in per.groupby("lang"):
        if len(sub) < 10:
            continue
        gs = sub["gold"].tolist()
        by_lang[lang] = {
            "n": int(len(sub)),
            "recall@5": retrieval_stats(sub)["recall@5"],
            "seen_acc": binary_metrics(gs, sub["seen_pred"].tolist()).get("accuracy"),
            "unseen_acc": binary_metrics(gs, sub["unseen_pred"].tolist()).get("accuracy"),
            "tfidf_acc": binary_metrics(gs, sub["tfidf_pred"].fillna("NONE").tolist()).get("accuracy") if tfidf_ok else None,
        }
    R["by_language"] = by_lang

    with open(os.path.join(args.out, "results.json"), "w", encoding="utf-8") as f:
        json.dump(R, f, indent=2, ensure_ascii=False, default=str)

    # ---------------------------------------------------------------
    # Markdown summary
    # ---------------------------------------------------------------
    vb = R["veracity_binary"]
    L = []
    L.append("# CrediCheck evaluation results\n")
    L.append(f"- Test claims: **{R['n_test']}** (random sample, seed {args.seed}) from a fact base of {R['n_fact_base']}")
    L.append(f"- Gold label counts in test set: {R['test_label_counts']}")
    L.append(f"- Languages in test set: {R['test_language_counts']}")
    L.append(f"- Embedder that matches the index: `{R['embedder_used']}` "
             f"(app queries with `{MPNET}`; match = {R['index_matches_app_embedder']})")
    L.append(f"- Index check (vs `{os.path.basename(embp)}`, model run on `{text_col}`): {json.dumps(R['index_check'])}")
    L.append(f"- Index check (vs vectors inside `{os.path.basename(fp)}`, the index that is actually searched): "
             f"{json.dumps(R['index_check_faiss'])}")
    L.append(f"- Translation: {R['translation']}")
    if tr.backend == "nllb":
        L.append(f"- **NOTE: translation used the local model `{NLLB_MODEL}` (greedy decoding), "
                 "NOT Google Translate as in the deployed app (Google rate-limited the evaluation machine).**")
    elif not tr.enabled:
        L.append("- **NOTE: run with --no-translate; non-English text was NOT translated (not how the app works).**")
    L.append("")
    r = R["retrieval"]
    L.append("## Retrieval (is the claim's own fact-check retrieved?)")
    L.append(f"Recall@1 {pct(r['recall@1'])} | Recall@5 {pct(r['recall@5'])} | Recall@10 {pct(r['recall@10'])} | MRR@10 {r['mrr@10']:.3f}\n")
    rk = R["reranking"]
    L.append("## Re-ranking (top-1 correct, among claims whose fact-check is in the top-5)")
    L.append(f"n = {rk['n_with_gold_in_topk']} | before {pct(rk['top1_before'])} | after {pct(rk['top1_after'])}\n")
    L.append("## Veracity (FAKE vs REAL claims only; abstentions count as wrong)")
    L.append("| System | n | Accuracy | Macro-F1 | Coverage | Acc. when answered |")
    L.append("|---|---|---|---|---|---|")
    for name, m in [("Pipeline, fact-check seen", vb["pipeline_seen"]),
                    ("Pipeline, fact-check unseen", vb["pipeline_unseen"]),
                    ("TF-IDF + LR baseline", vb["tfidf_baseline"]),
                    ("Majority class", vb["majority_baseline"])]:
        if not m or not m.get("n"):
            continue
        L.append(f"| {name} | {m['n']} | {pct(m['accuracy'])} | {m['macro_f1']:.3f} | {pct(m['coverage'])} | {pct(m['accuracy_when_answered'])} |")
    L.append(f"\nFallback to ML model: seen {pct(R['fallback_rate']['seen'])}, unseen {pct(R['fallback_rate']['unseen'])}")
    L.append(f"Raw verdicts: {R['raw_verdict_counts']}\n")
    L.append("## By language (languages with >= 10 test claims)")
    L.append("| Lang | n | Recall@5 | Seen acc. | Unseen acc. | TF-IDF acc. |")
    L.append("|---|---|---|---|---|---|")
    for lang, m in sorted(by_lang.items(), key=lambda kv: -kv[1]["n"]):
        L.append(f"| {lang} | {m['n']} | {pct(m['recall@5'])} | {pct(m['seen_acc'])} | {pct(m['unseen_acc'])} | {pct(m['tfidf_acc'])} |")
    la = R["latency_s"]
    L.append(f"\n## Latency per claim (seen pipeline, incl. translation)\nmean {la['mean']:.2f}s | median {la['median']:.2f}s | p90 {la['p90']:.2f}s")
    L.append("\n_Gold labels come from keyword matching on fact-checkers' investigation text (prepare_factbase.py), not human annotation._")
    with open(os.path.join(args.out, "results.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")

    print("\n".join(L))
    print(f"\nSaved to ./{args.out}/  (send results.md and results.json)")


if __name__ == "__main__":
    main()
