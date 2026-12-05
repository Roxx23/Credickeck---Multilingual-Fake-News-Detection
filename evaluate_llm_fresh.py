"""
evaluate_llm_fresh.py -- open LLM baseline on the FRESH 2025-2026 test set
=========================================================================
Question: does a small open instruction-tuned LLM, given (A) only the claim or (B) the claim plus the
same three FactDrill fact-checks CrediCheck selects, verify fresh claims better than CrediCheck?

Protocol (fixed before any LLM output was seen):
  * Model: qwen2.5:3b-instruct served by Ollama (default Q4_K_M quantisation), temperature 0, seed 0,
    num_ctx 4096, num_predict 8. Chosen because it is open, multilingual and runs on the laptop CPU used
    for all experiments; a larger model would be a stronger baseline.
  * Stage `evidence`: for every fresh claim (data/v2/fresh/fresh_test.csv; query = evaluate_v2.make_query),
    retrieval + re-ranking exactly as backend/verdict.py, the 3 selected fact-checks; for each the indexed
    claim (first 300 chars) and its conclusion sentences (stance_ml.conclusion_sentences, joined, first
    400 chars). The publisher rating is NOT shown. Cached to eval_v2/llm/evidence_fresh.json.
  * Stage `llm`: two prompts (below), one call per claim and prompt. The answer is parsed as the first of
    FALSE / MISLEADING / TRUE / UNVERIFIED appearing in the upper-cased reply; UNVERIFIED or no label -> ABSTAIN
    (counted as wrong, as for v2).
  * Metrics as evaluate_fresh: accuracy, 3-class macro-F1 (primary), 2-class macro-F1 and share predicted
    TRUE (supplementary), per language; paired tests (evaluate_significance.run) LLM-A vs v3, LLM-B vs v3,
    LLM-B vs LLM-A, LLM-B vs majority. Run once: refuses if the output exists.
Output: eval_v2/llm/llm_fresh.json, llm_fresh_per_claim.csv
"""
import json
import os
import re
import sys
import time
from collections import Counter

import pandas as pd
import requests

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
OUT_D = os.path.join(ROOT, "eval_v2", "llm")
EVID = os.path.join(OUT_D, "evidence_fresh.json")
OUT = os.path.join(OUT_D, "llm_fresh.json")
TEST = os.path.join(ROOT, "data", "v2", "fresh", "fresh_test.csv")
MODEL = "qwen2.5:3b-instruct"
OLLAMA = "http://127.0.0.1:11434/api/chat"

SYSTEM = ("You are a fact-checking assistant for Indian news. Classify the claim as FALSE, MISLEADING, TRUE or "
          "UNVERIFIED. FALSE: the claim is wrong. MISLEADING: partly true, out of context or exaggerated. TRUE: the "
          "claim is accurate. UNVERIFIED: you cannot tell. Answer with exactly one word.")
PROMPT_A = "Claim: {claim}\n\nAnswer (FALSE, MISLEADING, TRUE or UNVERIFIED):"
PROMPT_B = ("Claim: {claim}\n\nRelated fact-check articles (they may or may not be about this claim):\n{evidence}\n\n"
            "Answer (FALSE, MISLEADING, TRUE or UNVERIFIED):")


def stage_evidence():
    import evaluate_v2 as v2
    from backend import config
    from backend.reranker import rerank_with_cross_encoder
    from backend.retrieval import retrieve_top_facts
    from backend.stance_ml import conclusion_sentences
    from backend.verdict import select_evidence
    test = pd.read_csv(TEST, encoding="utf-8-sig")
    out = []
    for r in test.itertuples():
        q = v2.make_query(r.claim)
        ret = retrieve_top_facts(q, config.RETRIEVE_K)
        ranked = rerank_with_cross_encoder(q, [dict(x) for x in ret], len(ret))
        rs = [next(x["_rerank_score"] for x in ranked if x["idx"] == y["idx"]) for y in ret]
        ev = select_evidence(ret, rs if config.USE_RERANKER else None)
        out.append({"fresh_id": int(r.fresh_id), "query": q, "evidence": [
            {"idx": int(e["idx"]), "claim": str(e.get("claim") or "")[:300],
             "conclusion": " ".join(conclusion_sentences(e))[:400]} for e in ev]})
    os.makedirs(OUT_D, exist_ok=True)
    json.dump(out, open(EVID, "w", encoding="utf-8"), ensure_ascii=False)
    print("evidence for", len(out), "claims")


def ask(prompt):
    body = {"model": MODEL, "stream": False, "messages": [{"role": "system", "content": SYSTEM},
                                                          {"role": "user", "content": prompt}],
            "options": {"temperature": 0, "seed": 0, "num_ctx": 4096, "num_predict": 8}}
    r = requests.post(OLLAMA, json=body, timeout=600)
    r.raise_for_status()
    return r.json()["message"]["content"]


def parse(reply):
    m = re.search(r"FALSE|MISLEADING|TRUE|UNVERIFIED", reply.upper())
    lab = m.group(0) if m else None
    return lab if lab in ("FALSE", "MISLEADING", "TRUE") else "ABSTAIN"


def stage_llm():
    import evaluate_v2 as v2
    from evaluate_significance import run as paired_tests
    if os.path.exists(OUT):
        sys.exit(f"{OUT} exists; run once only.")
    test = pd.read_csv(TEST, encoding="utf-8-sig")
    ev = {e["fresh_id"]: e for e in json.load(open(EVID, encoding="utf-8"))}
    fresh = pd.read_csv(os.path.join(ROOT, "eval_v2", "fresh", "fresh_per_claim.csv"), encoding="utf-8-sig")
    assert list(fresh.fresh_id) == list(test.fresh_id)
    rows, t0 = [], time.time()
    for n, r in enumerate(test.itertuples(), 1):
        e = ev[int(r.fresh_id)]
        evid = "\n".join(f"[{k + 1}] Checked claim: {x['claim']}\n    Conclusion: {x['conclusion']}"
                         for k, x in enumerate(e["evidence"]))
        ra = ask(PROMPT_A.format(claim=e["query"]))
        rb = ask(PROMPT_B.format(claim=e["query"], evidence=evid))
        rows.append({"fresh_id": r.fresh_id, "lang": r.lang, "gold": r.gold, "reply_A": ra, "pred_A": parse(ra),
                     "reply_B": rb, "pred_B": parse(rb)})
        if n % 25 == 0:
            el = time.time() - t0
            print(f"  {n}/{len(test)} ({el / 60:.1f} min, ~{el / n * (len(test) - n) / 60:.1f} min left)", flush=True)
    R = pd.DataFrame(rows)
    R["pred_v3"], R["majority"] = fresh.pred_v3.values, fresh.majority.values
    R.to_csv(os.path.join(OUT_D, "llm_fresh_per_claim.csv"), index=False, encoding="utf-8-sig")
    g = R.gold.tolist()
    systems = {"LLM-A (claim only)": R.pred_A.tolist(), "LLM-B (claim + evidence)": R.pred_B.tolist(),
               "v3": R.pred_v3.tolist(), "majority": R.majority.tolist()}
    res = {"model": MODEL, "n": len(R), "systems": {}}
    for name, p in systems.items():
        m = v2.metrics(g, p)
        present = sorted(set(g))
        m["supp_macro_f1_present_classes"] = float(sum(v2.prf(g, p, c)["f1"] for c in present) / len(present))
        m["share_predicted_TRUE"] = sum(x == "TRUE" for x in p) / len(p)
        m["by_language"] = {k: v2.metrics(s.gold.tolist(), [p[i] for i in s.index], ci=False) for k, s in R.groupby("lang")}
        res["systems"][name] = m
    res["paired_tests"] = paired_tests(g, systems, [("LLM-A (claim only)", "v3"), ("LLM-B (claim + evidence)", "v3"),
                                                     ("LLM-B (claim + evidence)", "LLM-A (claim only)"),
                                                     ("LLM-B (claim + evidence)", "majority")])
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    for name, m in res["systems"].items():
        print(f"{name:26s} acc {m['accuracy']:.4f} macro-F1 {m['macro_f1']:.4f} 2-class {m['supp_macro_f1_present_classes']:.4f} "
              f"pred TRUE {m['share_predicted_TRUE']:.3f} coverage {m['coverage']:.3f}")
    for t in res["paired_tests"]:
        print(f"  {t['A']} vs {t['B']}: acc {t['acc_diff']:+.4f} p {t['mcnemar_p_holm']:.2e}; F1 {t['f1_diff']:+.4f} p {t['f1_boot_p_holm']:.4f}")


if __name__ == "__main__":
    {"evidence": stage_evidence, "llm": stage_llm}[sys.argv[1]]()
