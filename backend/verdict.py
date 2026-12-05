# backend/verdict.py  (v2)
"""The full CrediCheck v2 decision for one claim. Used by both the API
(backend/app.py) and the evaluation (evaluate_v2.py), so what is evaluated is
exactly what the app runs.

  1. retrieve similar fact-checked claims (multilingual, no translation)
  2. optionally re-rank (config.USE_RERANKER, decided on dev)
  3. "previously fact-checked claim": if the best match is very similar
     (cosine >= MATCH_THRESHOLD) and carries a publisher rating, return it
  4. otherwise: NLI stance of each fact-check's conclusion -> majority vote
"""
from backend import config
from backend.reranker import rerank_with_cross_encoder
from backend.retrieval import retrieve_top_facts
from backend.stance_ml import aggregate_ml_verdict, apply_stance, nli_scores


def matched_rating(retrieved, match_threshold):
    """(verdict, confidence, idx) if the best match is a previously fact-checked claim, else None."""
    if not retrieved:
        return None
    best = max(retrieved, key=lambda r: r["score"])
    if best["score"] >= match_threshold and best.get("rating") in config.RATING_TO_VERDICT:
        return config.RATING_TO_VERDICT[best["rating"]], round(best["score"] * 100, 2), best["idx"]
    return None


def select_evidence(retrieved, rerank_scores=None):
    """Top RERANK_N by re-ranker score if given, else by retrieval order."""
    if rerank_scores is None:
        return retrieved[: config.RERANK_N]
    order = sorted(range(len(retrieved)), key=lambda j: (rerank_scores[j], retrieved[j]["score"]), reverse=True)
    return [retrieved[j] for j in order[: config.RERANK_N]]


def verify_claim(claim: str, exclude=None, q_vec=None,
                 use_reranker=None, match_threshold=None, stance_threshold=None):
    use_reranker = config.USE_RERANKER if use_reranker is None else use_reranker
    match_threshold = config.MATCH_THRESHOLD if match_threshold is None else match_threshold
    stance_threshold = config.STANCE_THRESHOLD if stance_threshold is None else stance_threshold

    retrieved = retrieve_top_facts(claim, config.RETRIEVE_K, exclude=exclude, q_vec=q_vec)
    if not retrieved:
        return {"verdict": "UNVERIFIED", "confidence": 0.0, "method": "no_evidence", "evidence": []}

    if use_reranker:
        ranked = rerank_with_cross_encoder(claim, [dict(r) for r in retrieved], len(retrieved))
        scores = [next(x["_rerank_score"] for x in ranked if x["idx"] == r["idx"]) for r in retrieved]
        evidence = select_evidence(retrieved, scores)
    else:
        evidence = select_evidence(retrieved)

    if config.VERDICT_MODEL == "v3":
        # v3: learned combiner over neighbour ratings + NLI (backend/verdict_v3.py, chosen on dev)
        from backend import verdict_v3
        scores = [nli_scores(claim, ev) for ev in evidence]
        stances = [apply_stance(ev, s, stance_threshold) for ev, s in zip(evidence, scores)]

        def v2_fallback():
            m2 = matched_rating(retrieved, match_threshold)
            if m2:
                return {"FAKE": "FALSE", "MISLEADING": "MISLEADING", "TRUE": "TRUE"}[m2[0]], m2[1] / 100, "matched_fact_check"
            v, c = aggregate_ml_verdict(stances)
            return {"FAKE": "FALSE", "MISLEADING": "MISLEADING", "TRUE": "TRUE"}.get(v, "ABSTAIN"), c / 100, "nli"

        lab, p, method = verdict_v3.predict(verdict_v3.load_model(), retrieved, scores, v2_fallback)
        verdict = {"FALSE": "FAKE", "MISLEADING": "MISLEADING", "TRUE": "TRUE"}.get(lab, "UNVERIFIED")
        return {"verdict": verdict, "confidence": round(p * 100, 2), "method": method, "evidence": stances}

    m = matched_rating(retrieved, match_threshold)
    if m:
        verdict, conf, idx = m
        return {"verdict": verdict, "confidence": conf, "method": "matched_fact_check",
                "matched_idx": idx, "evidence": evidence}

    stances = [apply_stance(ev, nli_scores(claim, ev), stance_threshold) for ev in evidence]
    verdict, conf = aggregate_ml_verdict(stances)
    return {"verdict": verdict, "confidence": round(conf, 2), "method": "nli", "evidence": stances}
