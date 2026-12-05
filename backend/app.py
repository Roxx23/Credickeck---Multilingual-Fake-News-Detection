# backend/app.py  (v2)
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend.translate import detect_lang, safe_lang, translate_to_lang
from backend.utils import extract_text_from_pdf
from backend.verdict import verify_claim

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ClaimRequest(BaseModel):
    claim: str


@app.get("/")
def root():
    return {"status": "ok"}


@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        tmp_path = "tmp_uploaded.pdf"
        with open(tmp_path, "wb") as f:
            f.write(contents)
        text = extract_text_from_pdf(tmp_path)
        return {"text": text}
    except Exception as e:
        return {"error": str(e)}


@app.post("/verify")
def verify(req: ClaimRequest):
    try:
        claim = req.claim.strip()
        user_lang = safe_lang(detect_lang(claim) or "en")

        # v2: the claim is used in its ORIGINAL language (multilingual retrieval + NLI);
        # translation is only used below to display evidence in the user's language.
        result = verify_claim(claim)
        print(f"[verify] lang={user_lang} verdict={result['verdict']} method={result['method']} "
              f"evidence={[e.get('idx') for e in result['evidence']]}")

        evidence_out = []
        for ev in result["evidence"]:
            shown = ev.get("summary") or ev.get("claim") or ""
            evidence_out.append({
                "idx": ev.get("idx"),
                "score": ev.get("score"),
                "source": ev.get("source"),
                "rating": ev.get("rating"),
                "summary_origlang": shown,
                "summary_translated": translate_to_lang(shown, user_lang),
                "rerank_score": ev.get("_rerank_score"),
                "stance": ev.get("stance"),
                "stance_confidence": ev.get("stance_confidence"),
                "best_sentence": ev.get("best_sentence"),
            })

        if result["method"] == "matched_fact_check":
            reason = (f"This claim closely matches a claim already fact-checked by "
                      f"{evidence_out[0]['source'] if evidence_out else 'a fact-checker'}, "
                      f"rated: {result['verdict']}.")
        else:
            best = max(result["evidence"], key=lambda e: e.get("stance_confidence") or 0, default={})
            reason = best.get("best_sentence") or "No strong evidence found in the fact-check database."
        reason = translate_to_lang(reason, user_lang)

        return {
            "verdict": result["verdict"],
            "confidence": result["confidence"],
            "method": result["method"],
            "reason": reason,
            "evidence": evidence_out,
        }

    except Exception as e:
        print("ERROR in /verify:", e)
        import traceback
        traceback.print_exc()
        return {"error": str(e), "verdict": "ERROR", "confidence": 0}
