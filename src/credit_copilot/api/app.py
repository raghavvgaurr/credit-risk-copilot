"""Backend API. The frontend talks only to this.

Run: uvicorn credit_copilot.api.app:app --reload
Docs: http://127.0.0.1:8000/docs
"""
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from credit_copilot.decision.scorer import Scorer
from credit_copilot.llm.letters import generate_letter

app = FastAPI(title="Credit Risk Copilot", version="0.1.0")
scorer = None


def get_scorer() -> Scorer:
    # Loaded on first request so the API still starts (and /health answers) before training.
    global scorer
    if scorer is None:
        try:
            scorer = Scorer()
        except FileNotFoundError:
            raise HTTPException(503, "Model not trained yet. Run python -m credit_copilot.modeling.train first.")
    return scorer


class Applicant(BaseModel):
    """Raw amounts are enough (loan, EMI, income); ratios are computed for you.
    Any other feature-table column can be added. Unknown keys are ignored, missing ones become NaN."""
    features: dict = Field(..., examples=[{
        "AMT_INCOME_TOTAL": 180000, "AMT_CREDIT": 600000, "AMT_ANNUITY": 30000,
        "AMT_GOODS_PRICE": 540000, "EXT_SOURCE_2": 0.55, "EXT_SOURCE_3": 0.45,
        "AGE_YEARS": 34,
    }])


@app.get("/health")
def health():
    trained = scorer is not None
    return {"status": "ok", "model_loaded": trained}


@app.get("/model")
def model_info():
    s = get_scorer()
    return {
        "trained_at": s.meta["trained_at"],
        "n_features": len(s.features),
        "threshold": s.threshold,
        "holdout_metrics": s.meta["metrics"],
    }


@app.get("/applicants/{applicant_id}/score")
def score_existing(applicant_id: int):
    result = get_scorer().score_id(applicant_id)
    if result is None:
        raise HTTPException(404, f"No applicant with id {applicant_id}")
    return result


@app.post("/score")
def score_new(applicant: Applicant):
    return get_scorer().score_one(applicant.features)


class LetterRequest(BaseModel):
    """The JSON that /score returned, passed back as is."""
    decision: dict
    language: Literal["en", "hi"] = "en"


def letter_or_503(decision: dict, language: str) -> dict:
    try:
        return generate_letter(decision, language)
    except (RuntimeError, ImportError) as err:
        # No GROQ_API_KEY or langchain-groq not installed: say so instead of a 500.
        raise HTTPException(503, f"LLM not available: {err}")


@app.post("/letter")
def letter_for_decision(request: LetterRequest):
    return letter_or_503(request.decision, request.language)


@app.get("/applicants/{applicant_id}/letter")
def letter_existing(applicant_id: int, language: Literal["en", "hi"] = "en"):
    result = get_scorer().score_id(applicant_id)
    if result is None:
        raise HTTPException(404, f"No applicant with id {applicant_id}")
    return letter_or_503(result, language)
