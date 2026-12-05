"""
evaluate_v2.py -- evaluation protocol for CrediCheck v2
=======================================================

Everything below (queries, metrics, tuning grid, selection rule, seeds) was
fixed BEFORE any v2 result was computed. Tuning uses the DEV split only; the
TEST split is evaluated once, with the values written to backend/config.py.

Data
  data/v2/labels_v2.parquet  (scripts/v2_labels_and_split.py)
    label_v2 = explicit publisher rating (FALSE / MISLEADING / TRUE / SATIRE);
    split    = dev (30%) / test (70%), grouped so duplicates never cross splits.

Query   = the first <= 400 characters of a fact-checked claim, cut at a
          sentence boundary (a user pastes a claim, not a whole article).
Gold    = the query row plus every row sharing its normalised claim or summary.

Stages (run in this order; each caches to eval_v2/<split>/):
  translate  --split S   NLLB-translate retrieval queries (frees memory before the others)
  retrieval  --split S   cross-lingual claim matching, v1 vs v2
  veracity   --split S   'unseen' veracity: the claim's own fact-check (gold group)
                         is removed from the index, so the system must decide from
                         OTHER fact-checks. On dev also runs the tuning grid.
  report                 eval_v2/results_v2.md

1. Cross-lingual claim matching (retrieval)
   N_RETRIEVAL rows sampled from the split (seed 7) whose language maps to NLLB.
   The query is translated into another language (non-English -> English,
   English -> Hindi) with facebook/nllb-200-distilled-600M, greedy decoding.
     v2: multilingual-e5 query vs. the v2 claim index (no translation step)
     v1: the English text the v1 app would search with (the English translation
         for non-English claims; for English claims the Hindi query translated
         back to English, as v1 translates every query to English), with
         all-mpnet-base-v2 vs. data/faiss_index.bin.
   Also reported, clearly marked: same-language queries. For v2 these are
   near-identical to the indexed text, so that number is a sanity check only.
   Metrics: Recall@1/5/10, MRR@10, per language.

2. Veracity, 'unseen' (the main result)
   All split rows with label_v2 in {FALSE, MISLEADING, TRUE} (SATIRE excluded).
   Predictions: FAKE->FALSE, MISLEADING->MISLEADING, TRUE->TRUE, UNVERIFIED->ABSTAIN
   (abstentions count as wrong). Metrics: accuracy, macro-F1 over the three
   gold classes, per-class P/R/F1 with support, coverage, confusion matrix,
   95% bootstrap CIs (1000 resamples, seed 0).
   Baselines: majority class; nearest-neighbour rating (label of the most
   similar retrieved fact-check that has a rating); TF-IDF char n-gram + LR
   (dev: 5-fold CV within dev; test: trained on all dev rows).
   Dev tuning grid: use_reranker {0,1} x match_threshold {0.85,0.88,0.90,0.92,
   0.95, off} x stance_threshold {0.5,0.6,0.7,0.8}. Selection: highest dev
   macro-F1; ties -> higher accuracy -> no re-ranker -> higher match_threshold
   -> higher stance_threshold.

3. 'Seen' sanity check (test only, clearly labelled): own fact-check kept in the
   index. v2 should then simply return the stored rating. Not a result.

CAVEAT for the paper: FactDrill contains almost only debunked claims (test has
8 TRUE vs 734 FALSE / 229 MISLEADING), so TRUE-class numbers rest on a handful
of examples and FALSE-vs-TRUE discrimination cannot be measured on this data.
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

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from backend import config  # noqa: E402

OUT_ROOT = os.path.join(ROOT, "eval_v2")
N_RETRIEVAL = {"dev": 150, "test": 300}
SEED_RETRIEVAL = 7
QUERY_CHARS = 400
CLASSES = ["FALSE", "MISLEADING", "TRUE"]
PRED_MAP = {"FAKE": "FALSE", "MISLEADING": "MISLEADING", "TRUE": "TRUE"}
GRID = {"use_reranker": [False, True],
        "match_threshold": [0.85, 0.88, 0.90, 0.92, 0.95, 9.0],   # 9.0 = rule off
        "stance_threshold": [0.5, 0.6, 0.7, 0.8]}
NLLB = "facebook/nllb-200-distilled-600M"
LANG2NLLB = {"en": "eng_Latn", "hi": "hin_Deva", "mr": "mar_Deva", "gu": "guj_Gujr", "ml": "mal_Mlym",
             "bn": "ben_Beng", "ta": "tam_Taml", "ur": "urd_Arab", "te": "tel_Telu", "pa": "pan_Guru",
             "ne": "npi_Deva", "kn": "kan_Knda", "or": "ory_Orya", "as": "asm_Beng"}
SENT_SPLIT = re.compile(r"(?<=[.!?।॥])\s+|\n+")


# ---------------------------------------------------------------- helpers
def norm_key(t):
    return re.sub(r"\s+", " ", str(t).strip().lower())


def make_query(claim):
    claim = re.sub(r"\s+", " ", str(claim)).strip()
    if len(claim) <= QUERY_CHARS:
        return claim
    out = ""
    for s in SENT_SPLIT.split(claim):
        if out and len(out) + 1 + len(s) > QUERY_CHARS:
            break
        out = (out + " " + s).strip()
    return out if out else claim[:QUERY_CHARS]


def load_base():
    df = pd.read_parquet(config.PARQUET_PATH, columns=["claim", "summary"]).reset_index(drop=True)
    for c in ["claim", "summary"]:
        df[c] = df[c].fillna("").astype(str)
    lab = pd.read_parquet(config.LABELS_PATH).set_index("row_id").reindex(range(len(df)))
    df["label_v2"], df["split"] = lab["label_v2"].values, lab["split"].values
    groups = defaultdict(set)
    for col in ["claim", "summary"]:
        for i, t in enumerate(df[col]):
            k = norm_key(t)
            if len(k) > 10:
                groups[(col, k)].add(i)
    gold = [set([i]) for i in range(len(df))]
    for rows in groups.values():
        for i in rows:
            gold[i] |= rows
    return df, gold


def detect(text):
    from langdetect import detect as _d, DetectorFactory
    DetectorFactory.seed = 0
    try:
        return _d(text)
    except Exception:
        return "unknown"


def outdir(split):
    d = os.path.join(OUT_ROOT, split)
    os.makedirs(d, exist_ok=True)
    return d


def bootstrap(gold, pred, fn, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    g, p = np.array(gold, dtype=object), np.array(pred, dtype=object)
    vals = []
    for _ in range(n):
        ix = rng.integers(0, len(g), len(g))
        vals.append(fn(g[ix].tolist(), p[ix].tolist()))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def accuracy(g, p):
    return sum(a == b for a, b in zip(g, p)) / len(g) if g else float("nan")


def macro_f1(g, p):
    return float(np.mean([prf(g, p, c)["f1"] for c in CLASSES]))


def prf(g, p, c):
    tp = sum(a == c and b == c for a, b in zip(g, p))
    fp = sum(a != c and b == c for a, b in zip(g, p))
    fn = sum(a == c and b != c for a, b in zip(g, p))
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": pr, "recall": rc, "f1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0,
            "support": sum(a == c for a in g)}


def metrics(g, p, ci=True):
    m = {"n": len(g), "accuracy": accuracy(g, p), "macro_f1": macro_f1(g, p),
         "coverage": sum(x in CLASSES for x in p) / len(p) if p else float("nan"),
         "per_class": {c: prf(g, p, c) for c in CLASSES},
         "confusion": {c: dict(Counter(b for a, b in zip(g, p) if a == c)) for c in CLASSES}}
    if ci and g:
        m["accuracy_ci95"] = bootstrap(g, p, accuracy)
        m["macro_f1_ci95"] = bootstrap(g, p, macro_f1)
    return m


# ---------------------------------------------------------------- stage: translate
def stage_translate(split):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    df, _ = load_base()
    rows = [i for i in range(len(df)) if df.split[i] == split and len(df.claim[i].strip()) > 10]
    rng = random.Random(SEED_RETRIEVAL)
    rng.shuffle(rows)
    tok = AutoTokenizer.from_pretrained(NLLB)
    mt = AutoModelForSeq2SeqLM.from_pretrained(NLLB).eval()

    def tr(text, src, tgt):
        tok.src_lang = src
        out = []
        sents = [s for s in SENT_SPLIT.split(text) if s.strip()]
        for b in range(0, len(sents), 8):
            enc = tok(sents[b:b + 8], return_tensors="pt", padding=True, truncation=True, max_length=256)
            with torch.inference_mode():
                gen = mt.generate(**enc, forced_bos_token_id=tok.convert_tokens_to_ids(tgt), num_beams=1,
                                  do_sample=False, max_new_tokens=min(512, enc["input_ids"].shape[1] * 2 + 20))
            out += tok.batch_decode(gen, skip_special_tokens=True)
        return " ".join(o.strip() for o in out if o.strip())

    recs, t0 = [], time.time()
    for i in rows:
        if len(recs) >= N_RETRIEVAL[split]:
            break
        q = make_query(df.claim[i])
        lang = detect(q)
        if lang not in LANG2NLLB:
            continue          # pre-declared: only languages NLLB covers
        if lang == "en":
            q_x = tr(q, "eng_Latn", "hin_Deva")
            q_v1 = tr(q_x, "hin_Deva", "eng_Latn")   # v1 translates every query to English
        else:
            q_x = tr(q, LANG2NLLB[lang], "eng_Latn")
            q_v1 = q_x
        recs.append({"row_id": i, "lang": lang, "q_orig": q, "q_xling": q_x, "q_v1_xling": q_v1})
        if len(recs) % 25 == 0:
            print(f"  translated {len(recs)}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
    pd.DataFrame(recs).to_parquet(os.path.join(outdir(split), "queries_xling.parquet"), index=False)
    print("saved", len(recs), "queries")


# ---------------------------------------------------------------- stage: retrieval
def stage_retrieval(split):
    import faiss
    from sentence_transformers import SentenceTransformer
    from backend import retrieval as r2
    df, gold = load_base()
    Q = pd.read_parquet(os.path.join(outdir(split), "queries_xling.parquet"))
    v1_index = faiss.read_index(os.path.join(config.DATA_DIR, "faiss_index.bin"))
    v1_model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")

    def rank_of(ids, g):
        return next((k + 1 for k, d in enumerate(ids) if d in g), None)

    rows = []
    for _, q in Q.iterrows():
        g = gold[q.row_id]
        rec = {"row_id": q.row_id, "lang": q.lang}
        for name, text in [("xling", q.q_xling), ("orig", q.q_orig)]:
            ids = [int(x) for x in r2.faiss_index.search(r2.embed_query(text), 10)[1][0]]
            rec[f"v2_{name}"] = rank_of(ids, g)
        _, I = v1_index.search(v1_model.encode([q.q_v1_xling]).astype("float32"), 10)
        rec["v1_xling"] = rank_of([int(x) for x in I[0]], g)
        # v1 same-language: English claims searched as-is; others would be translated by v1 (= q_xling)
        q_v1_orig = q.q_orig if q.lang == "en" else q.q_xling
        _, I = v1_index.search(v1_model.encode([q_v1_orig]).astype("float32"), 10)
        rec["v1_orig"] = rank_of([int(x) for x in I[0]], g)
        rows.append(rec)
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(outdir(split), "retrieval_per_query.csv"), index=False)

    def stats(col, sub):
        r = sub[col]
        return {"n": int(len(sub)), "recall@1": float((r == 1).mean()), "recall@5": float((r <= 5).mean()),
                "recall@10": float(r.notna().mean()),
                "mrr@10": float(r.apply(lambda x: 0 if pd.isna(x) else 1 / x).mean())}
    res = {col: stats(col, R) for col in ["v1_xling", "v2_xling", "v1_orig", "v2_orig"]}
    res["by_language"] = {lang: {col: stats(col, sub)["recall@5"] for col in ["v1_xling", "v2_xling"]} | {"n": int(len(sub))}
                          for lang, sub in R.groupby("lang")}
    with open(os.path.join(outdir(split), "retrieval.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


# ---------------------------------------------------------------- stage: veracity
def collect_evidence(df, gold, rows, seen=False):
    """Per query: top-k retrieved (gold group removed unless seen), re-ranker scores,
    NLI scores for every retrieved fact-check. Uses the backend functions directly."""
    from backend.reranker import _get_ce
    from backend.retrieval import retrieve_top_facts
    from backend.stance_ml import nli_scores
    ce = _get_ce() if not seen else None
    out, t0 = [], time.time()
    for n, i in enumerate(rows, 1):
        q = make_query(df.claim[i])
        ret = retrieve_top_facts(q, config.RETRIEVE_K, exclude=None if seen else gold[i])
        rec = {"row_id": i, "gold": df.label_v2[i], "lang": detect(q), "query": q,
               "retrieved": [{k: r[k] for k in ("idx", "score", "rating")} for r in ret]}
        if not seen:
            rec["rerank"] = [float(s) for s in ce.predict([[q, (r["claim"] or r["summary"])[:1024]] for r in ret])] if ret else []
            rec["nli"] = [nli_scores(q, r) for r in ret]
        out.append(rec)
        if n % 25 == 0:
            el = time.time() - t0
            print(f"  {n}/{len(rows)}  ({el / 60:.1f} min, ~{el / n * (len(rows) - n) / 60:.1f} min left)", flush=True)
    return out


def predict(rec, use_reranker, match_threshold, stance_threshold):
    """Exactly backend.verdict.verify_claim, applied to cached scores."""
    from backend.stance_ml import aggregate_ml_verdict, apply_stance
    from backend.verdict import matched_rating, select_evidence
    ret = rec["retrieved"]
    if not ret:
        return "ABSTAIN", "no_evidence"
    m = matched_rating(ret, match_threshold)
    if m:
        return PRED_MAP.get(m[0], "ABSTAIN"), "matched_fact_check"
    # same selection function as the app; positions j stand in for the evidence dicts
    pos = [dict(r, _j=j) for j, r in enumerate(ret)]
    sel = [e["_j"] for e in select_evidence(pos, rec["rerank"] if use_reranker else None)]
    stances = [apply_stance({}, rec["nli"][j], stance_threshold) for j in sel]
    v, _ = aggregate_ml_verdict(stances)
    return PRED_MAP.get(v, "ABSTAIN"), "nli"


def nn_rating(rec):
    for r in rec["retrieved"]:
        if r["rating"] in CLASSES:
            return r["rating"]
    return "ABSTAIN"


def tfidf_preds(train_texts, train_y, test_texts):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    if len(set(train_y)) < 2:
        return [train_y[0]] * len(test_texts)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=100000, sublinear_tf=True)
    clf = LogisticRegression(max_iter=1000, class_weight="balanced").fit(vec.fit_transform(train_texts), train_y)
    return list(clf.predict(vec.transform(test_texts)))


def stage_veracity(split):
    df, gold = load_base()
    rows = [i for i in range(len(df)) if df.split[i] == split and df.label_v2[i] in CLASSES
            and len(df.claim[i].strip()) > 10]
    d = outdir(split)
    cache = os.path.join(d, "evidence_cache.json")
    if os.path.exists(cache):
        recs = json.load(open(cache, encoding="utf-8"))
    else:
        print(f"collecting evidence for {len(rows)} {split} claims")
        recs = collect_evidence(df, gold, rows)
        json.dump(recs, open(cache, "w", encoding="utf-8"), ensure_ascii=False)
    g = [r["gold"] for r in recs]
    res = {"split": split, "n": len(recs), "gold_counts": dict(Counter(g))}

    # baselines
    dev_lab = df[(df.split == "dev") & df.label_v2.isin(CLASSES) & (df.claim.str.strip().str.len() > 10)]
    majority = Counter(dev_lab.label_v2).most_common(1)[0][0]
    texts = [r["query"] for r in recs]
    if split == "dev":
        tf = [None] * len(recs)
        idx = list(range(len(recs)))
        random.Random(0).shuffle(idx)
        for k in range(5):
            te = set(idx[k::5])
            tr_i = [j for j in range(len(recs)) if j not in te]
            p = tfidf_preds([texts[j] for j in tr_i], [g[j] for j in tr_i], [texts[j] for j in sorted(te)])
            for j, pj in zip(sorted(te), p):
                tf[j] = pj
    else:
        tf = tfidf_preds([make_query(c) for c in dev_lab.claim], dev_lab.label_v2.tolist(), texts)
    res["baselines"] = {"majority": metrics(g, [majority] * len(g)),
                        "nearest_neighbour_rating": metrics(g, [nn_rating(r) for r in recs]),
                        "tfidf_lr": metrics(g, tf)}

    if split == "dev":
        grid = []
        for ur in GRID["use_reranker"]:
            for mt in GRID["match_threshold"]:
                for st in GRID["stance_threshold"]:
                    p = [predict(r, ur, mt, st)[0] for r in recs]
                    grid.append({"use_reranker": ur, "match_threshold": mt, "stance_threshold": st,
                                 "macro_f1": macro_f1(g, p), "accuracy": accuracy(g, p)})
        best = sorted(grid, key=lambda x: (x["macro_f1"], x["accuracy"], not x["use_reranker"],
                                           x["match_threshold"], x["stance_threshold"]), reverse=True)[0]
        res["grid"], res["selected"] = grid, best
        cfg = (best["use_reranker"], best["match_threshold"], best["stance_threshold"])
        print("selected on dev:", best)
    else:
        cfg = (config.USE_RERANKER, config.MATCH_THRESHOLD, config.STANCE_THRESHOLD)
    res["config_used"] = {"use_reranker": cfg[0], "match_threshold": cfg[1], "stance_threshold": cfg[2]}
    preds = [predict(r, *cfg) for r in recs]
    p = [x[0] for x in preds]
    res["v2_unseen"] = metrics(g, p)
    res["v2_unseen"]["method_counts"] = dict(Counter(x[1] for x in preds))
    res["v2_unseen"]["by_method"] = {m: metrics([gi for gi, x in zip(g, preds) if x[1] == m],
                                                [x[0] for x in preds if x[1] == m], ci=False)
                                     for m in set(x[1] for x in preds)}
    res["v2_unseen"]["by_language"] = {lang: {"n": len(ix), "accuracy": accuracy([g[j] for j in ix], [p[j] for j in ix])}
                                       for lang in sorted(set(r["lang"] for r in recs))
                                       for ix in [[j for j, r in enumerate(recs) if r["lang"] == lang]]}
    pd.DataFrame([{"row_id": r["row_id"], "lang": r["lang"], "gold": r["gold"], "pred": x[0], "method": x[1],
                   "nn_rating": nn_rating(r), "tfidf": t, "top_score": r["retrieved"][0]["score"] if r["retrieved"] else None,
                   "query": r["query"][:200]} for r, x, t in zip(recs, preds, tf)]
                 ).to_csv(os.path.join(d, "veracity_per_claim.csv"), index=False, encoding="utf-8-sig")

    if split == "test":   # 'seen' sanity check
        seen = collect_evidence(df, gold, rows, seen=True)
        ps = []
        for r in seen:
            from backend.verdict import matched_rating
            m = matched_rating(r["retrieved"], cfg[1])
            ps.append(PRED_MAP.get(m[0], "ABSTAIN") if m else "NOT_MATCHED")
        res["seen_sanity_check"] = {"n": len(ps), "returned_stored_rating_correctly": accuracy(g, ps),
                                    "not_matched": ps.count("NOT_MATCHED") / len(ps)}
    with open(os.path.join(d, "veracity.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False, default=str)
    print(json.dumps({k: v for k, v in res.items() if k != "grid"}, indent=2, default=str)[:6000])


# ---------------------------------------------------------------- stage: report
def stage_report():
    L = ["# CrediCheck v2 evaluation results\n"]
    meta = json.load(open(os.path.join(config.V2_DIR, "split_meta.json")))
    L.append(f"- Fact base: {meta['n_rows']} rows; frozen split (seed {meta['seed']}): {meta['split_counts']}")
    L.append(f"- Gold labels: explicit publisher ratings only (`label_v2`): {meta['label_v2_counts']}")
    L.append(f"- Config (backend/config.py): reranker={config.USE_RERANKER}, match_threshold={config.MATCH_THRESHOLD}, "
             f"stance_threshold={config.STANCE_THRESHOLD}; embedder `{config.EMBEDDER}`, NLI `{config.NLI_MODEL}`, "
             f"reranker `{config.RERANKER}`\n")

    def pct(x):
        return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f}%"

    for split in ["test", "dev"]:
        rp = os.path.join(OUT_ROOT, split, "retrieval.json")
        if os.path.exists(rp):
            R = json.load(open(rp))
            L.append(f"## [{split}] Cross-lingual claim matching (query translated to another language)")
            L.append("| System | n | R@1 | R@5 | R@10 | MRR@10 |\n|---|---|---|---|---|---|")
            for col, name in [("v1_xling", "v1 (translate->EN, mpnet, v1 index)"), ("v2_xling", "v2 (multilingual e5, claim index)")]:
                s = R[col]
                L.append(f"| {name} | {s['n']} | {pct(s['recall@1'])} | {pct(s['recall@5'])} | {pct(s['recall@10'])} | {s['mrr@10']:.3f} |")
            L.append("\nSame-language queries (v2 query is near-identical to the indexed claim, so v2's number is a SANITY CHECK, not a result):")
            for col in ["v1_orig", "v2_orig"]:
                s = R[col]
                L.append(f"- {col}: R@1 {pct(s['recall@1'])}, R@5 {pct(s['recall@5'])}, MRR {s['mrr@10']:.3f}")
            L.append("\nRecall@5 by query language: " + "; ".join(
                f"{k} (n={v['n']}): v1 {pct(v['v1_xling'])} / v2 {pct(v['v2_xling'])}" for k, v in R["by_language"].items()) + "\n")
        vp = os.path.join(OUT_ROOT, split, "veracity.json")
        if os.path.exists(vp):
            V = json.load(open(vp, encoding="utf-8"))
            L.append(f"## [{split}] Veracity, own fact-check removed ('unseen')")
            L.append(f"n = {V['n']}, gold = {V['gold_counts']}; config = {V['config_used']}\n")
            L.append("| System | Accuracy [95% CI] | Macro-F1 [95% CI] | Coverage | F1 FALSE | F1 MISLEADING | F1 TRUE |\n|---|---|---|---|---|---|---|")
            for name, m in [("CrediCheck v2", V["v2_unseen"])] + [(k, v) for k, v in V["baselines"].items()]:
                pc = m["per_class"]
                L.append(f"| {name} | {pct(m['accuracy'])} [{pct(m['accuracy_ci95'][0])}, {pct(m['accuracy_ci95'][1])}] | "
                         f"{m['macro_f1']:.3f} [{m['macro_f1_ci95'][0]:.3f}, {m['macro_f1_ci95'][1]:.3f}] | {pct(m['coverage'])} | "
                         f"{pc['FALSE']['f1']:.3f} | {pc['MISLEADING']['f1']:.3f} | {pc['TRUE']['f1']:.3f} (support {pc['TRUE']['support']}) |")
            v = V["v2_unseen"]
            L.append(f"\nv2 decision path: {v['method_counts']}")
            for meth, mm in v["by_method"].items():
                L.append(f"- {meth}: n={mm['n']}, accuracy {pct(mm['accuracy'])}")
            L.append(f"\nv2 confusion (gold -> predicted): {v['confusion']}")
            L.append("\nv2 accuracy by language: " + "; ".join(f"{k} (n={x['n']}) {pct(x['accuracy'])}" for k, x in v["by_language"].items()))
            if "selected" in V:
                L.append(f"\nDev tuning: {len(V['grid'])} configurations; selected {V['selected']}")
            if "seen_sanity_check" in V:
                s = V["seen_sanity_check"]
                L.append(f"\n'Seen' SANITY CHECK (own fact-check kept; not a result): n={s['n']}, stored rating returned "
                         f"correctly {pct(s['returned_stored_rating_correctly'])}, not matched {pct(s['not_matched'])}")
            L.append("")
    L.append("_Caveat: FactDrill is almost entirely debunked claims; TRUE-class figures rest on very few examples and "
             "FALSE-vs-TRUE discrimination cannot be measured on this data. Labels are publisher ratings extracted by "
             "pattern matching (spot-checked, not human-annotated); rows without an explicit rating are not evaluated._")
    with open(os.path.join(OUT_ROOT, "results_v2.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["translate", "retrieval", "veracity", "report"])
    ap.add_argument("--split", choices=["dev", "test"])
    a = ap.parse_args()
    if a.stage != "report" and not a.split:
        sys.exit("--split dev|test required")
    {"translate": stage_translate, "retrieval": stage_retrieval, "veracity": stage_veracity,
     "report": lambda _=None: stage_report()}[a.stage](a.split)
