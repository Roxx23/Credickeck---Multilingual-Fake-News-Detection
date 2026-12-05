# backend/stance_ml.py  (v2)
"""Stance of each retrieved fact-check towards the claim.

Fixes relative to v1:
  1. NLI input order. NLI models score (premise, hypothesis). v1 passed
     (claim, evidence_sentence), i.e. asked whether the CLAIM implies the
     evidence. v2 passes (evidence_sentence, claim).
  2. Evidence text. v1 used `summary` = first 2 sentences of the investigation,
     which usually just restate the claim ("A post claims X...") and so looked
     like support. v2 uses the article's CONCLUSION (its last sentences), where
     fact-checkers state the verdict.
  3. Aggregation. v1 kept the single highest-confidence sentence, which is
     almost always the one repeating the claim. v2 takes, per fact-check, the
     max entailment and max contradiction probability over the conclusion
     sentences and compares them.
  4. Multilingual NLI model, so neither the claim nor the evidence needs to be
     machine-translated (v1 translated both with Google Translate).
"""
import re

import numpy as np
from sentence_transformers import CrossEncoder

from backend import config

_nli = None
_label_idx = None   # {"entailment": i, "neutral": j, "contradiction": k}

_SENT_SPLIT = re.compile(r"(?<=[.!?।॥])\s+|\n+")
_BOILERPLATE = re.compile(r"@|https?://|whatsapp|e-?mail|subscribe|follow us|tools used", re.I)


def get_nli():
    global _nli, _label_idx
    if _nli is None:
        _nli = CrossEncoder(config.NLI_MODEL, max_length=config.NLI_MAX_LENGTH)
        id2label = {int(k): v.lower() for k, v in _nli.model.config.id2label.items()}
        _label_idx = {}
        for i, name in id2label.items():
            for key in ("entailment", "neutral", "contradiction"):
                if name.startswith(key[:5]):
                    _label_idx[key] = i
        if len(_label_idx) != 3:
            raise RuntimeError(f"unexpected NLI labels: {id2label}")
    return _nli


def conclusion_sentences(ev: dict, n: int = config.CONCLUSION_SENTENCES):
    """Last n substantive sentences of the fact-check article (falls back to the summary)."""
    text = ev.get("full_text") or ev.get("summary") or ""
    sents = [s.strip() for s in _SENT_SPLIT.split(text) if s and s.strip()]
    sents = [s for s in sents if len(s) >= 20 and not _BOILERPLATE.search(s)]
    if not sents:
        s = (ev.get("summary") or "").strip()
        return [s] if s else []
    return sents[-n:]


def _softmax(x):
    x = np.asarray(x, dtype="float64")
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def nli_scores(claim: str, ev: dict):
    """Max entailment / contradiction probability of the claim given each of the
    fact-check's conclusion sentences (premise = evidence, hypothesis = claim)."""
    sents = conclusion_sentences(ev)
    if not sents:
        return {"p_support": 0.0, "p_contradict": 0.0, "sent_support": "", "sent_contradict": ""}
    nli = get_nli()
    probs = _softmax(np.atleast_2d(nli.predict([(s, claim) for s in sents])))
    p_ent = probs[:, _label_idx["entailment"]]
    p_con = probs[:, _label_idx["contradiction"]]
    i_ent, i_con = int(p_ent.argmax()), int(p_con.argmax())
    return {"p_support": float(p_ent[i_ent]), "p_contradict": float(p_con[i_con]),
            "sent_support": sents[i_ent], "sent_contradict": sents[i_con]}


def decide_stance(p_support: float, p_contradict: float, threshold: float = config.STANCE_THRESHOLD):
    """Pure decision rule (shared by the app and the evaluation)."""
    if p_contradict >= p_support and p_contradict >= threshold:
        return "contradict", p_contradict
    if p_support > p_contradict and p_support >= threshold:
        return "support", p_support
    return "neutral", max(p_support, p_contradict)


def apply_stance(ev: dict, scores: dict, threshold: float = config.STANCE_THRESHOLD) -> dict:
    stance, conf = decide_stance(scores["p_support"], scores["p_contradict"], threshold)
    best = scores["sent_support"] if stance == "support" else scores["sent_contradict"]
    out = dict(ev)
    out.update(scores, stance=stance, stance_confidence=float(conf) * 100, best_sentence=best)
    return out


def classify_stance_ml(claim: str, evidence_list, threshold: float = config.STANCE_THRESHOLD):
    return [apply_stance(ev, nli_scores(claim, ev), threshold) for ev in evidence_list]


def aggregate_ml_verdict(evidences):
    """Majority vote of the non-neutral stances.
    v1 returned "USE_ML_MODEL" for low confidence, but no ML model was ever
    wired in (the app just showed that string); v2 returns UNVERIFIED instead."""
    if not evidences:
        return "UNVERIFIED", 0.0
    support = [e for e in evidences if e["stance"] == "support"]
    contra = [e for e in evidences if e["stance"] == "contradict"]
    if not support and not contra:
        return "UNVERIFIED", max(e["stance_confidence"] for e in evidences)
    if len(contra) > len(support):
        return "FAKE", max(e["stance_confidence"] for e in contra)
    if len(support) > len(contra):
        return "TRUE", max(e["stance_confidence"] for e in support)
    return "MISLEADING", max(e["stance_confidence"] for e in support + contra)
