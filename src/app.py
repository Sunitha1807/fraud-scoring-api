from contextlib import asynccontextmanager
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.explain import get_top_risk_reasons

BUNDLE_PATH = Path("models/fraud_explainer_bundle.joblib")
state: dict = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    if not BUNDLE_PATH.exists():
        raise RuntimeError(f"Model bundle not found at {BUNDLE_PATH}. Run `python -m src.explain` first.")
    bundle = joblib.load(BUNDLE_PATH)

    # Use single-threaded execution on single-row requests to avoid thread-pool overhead
    clf = bundle["pipeline"].named_steps["clf"]
    if hasattr(clf, "n_jobs"):
        clf.n_jobs = 1

    state["bundle"] = bundle
    yield
    state.clear()

app = FastAPI(
    title="Real-Time Fraud Scoring API",
    description="Scores credit card transactions with cost-optimized decisions and top-3 SHAP explanations.",
    version="1.0.0",
    lifespan=lifespan,
)

class TransactionRequest(BaseModel):
    Time: float = Field(..., ge=0, description="Seconds elapsed since first transaction")
    V1: float; V2: float; V3: float; V4: float; V5: float; V6: float; V7: float
    V8: float; V9: float; V10: float; V11: float; V12: float; V13: float; V14: float
    V15: float; V16: float; V17: float; V18: float; V19: float; V20: float; V21: float
    V22: float; V23: float; V24: float; V25: float; V26: float; V27: float; V28: float
    Amount: float = Field(..., ge=0, description="Transaction amount in USD")

class RiskReason(BaseModel):
    feature: str
    description: str
    feature_value: float
    shap_impact: float
    direction: str

class ScoreResponse(BaseModel):
    fraud_probability: float
    decision: str
    top_reasons: list[RiskReason]
    model_name: str
    thresholds: dict[str, float]

@app.get("/health")
def health_check():
    bundle = state.get("bundle")
    if not bundle:
        raise HTTPException(status_code=503, detail="Model bundle not loaded")
    return {
        "status": "ok",
        "model_name": bundle["model_name"],
        "val_pr_auc": bundle["val_pr_auc"],
    }

@app.post("/score", response_model=ScoreResponse)
def score_transaction(tx: TransactionRequest, explain: bool = False):
    bundle = state.get("bundle")
    if not bundle:
        raise HTTPException(status_code=503, detail="Model bundle not loaded")

    pipeline = bundle["pipeline"]
    explainer = bundle["explainer"]
    review_thresh = bundle["review_threshold"]
    block_thresh = bundle["block_threshold"]

    # Convert validated payload to single-row DataFrame
    tx_df = pd.DataFrame([tx.model_dump()])

    # 1. Compute calibrated fraud probability
    prob = float(pipeline.predict_proba(tx_df)[0, 1])

    # 2. Apply cost-optimized 3-tier decision policy
    if prob >= block_thresh:
        decision = "block"
    elif prob >= review_thresh:
        decision = "review"
    else:
        decision = "approve"

    # 3. Compute top 3 SHAP risk reasons for flagged transactions (or when explain=True)
    if decision != "approve" or explain:
        top_reasons = get_top_risk_reasons(tx_df, pipeline, explainer, top_k=3)
    else:
        top_reasons = []

    return ScoreResponse(
        fraud_probability=round(prob, 6),
        decision=decision,
        top_reasons=top_reasons,
        model_name=bundle["model_name"],
        thresholds={
            "review": review_thresh,
            "block": block_thresh,
        },
    )
