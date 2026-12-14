"""Fraud scoring API (Phase 2 demo).

Run:   uvicorn api:app --app-dir src --port 8000
Docs:  http://localhost:8000/docs   (interactive page to try a transaction)

It loads the final model from notebook 03 and the threshold from notebook 04,
then returns for each transaction: fraud probability, APPROVE/BLOCK decision
and, for blocked ones, the top 3 SHAP reasons.
"""
from __future__ import annotations

import json
import os
import sys
from typing import List

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI
from pydantic import BaseModel, Field, create_model

sys.path.insert(0, os.path.dirname(__file__))
from fraud_utils import MODEL_DIR, MODEL_FEATURES, add_features  # noqa: E402

model = joblib.load(os.path.join(MODEL_DIR, "final_model.joblib"))
cfg = json.load(open(os.path.join(MODEL_DIR, "threshold.json")))
THRESHOLD = float(cfg["threshold"])
prep, clf = model.named_steps["prep"], model.named_steps["clf"]
NAMES = list(prep.get_feature_names_out())
explainer = shap.TreeExplainer(clf)

# Input schema: Time, V1..V28, Amount (exactly the columns of creditcard.csv)
_fields = {"Time": (float, Field(..., description="seconds since the first transaction"))}
_fields.update({f"V{i}": (float, 0.0) for i in range(1, 29)})
_fields["Amount"] = (float, Field(..., ge=0, description="transaction amount in EUR"))
Transaction = create_model("Transaction", **_fields)


class Reason(BaseModel):
    feature: str
    value: float
    shap: float


class Decision(BaseModel):
    fraud_probability: float
    decision: str
    threshold: float
    top_reasons: List[Reason]


app = FastAPI(title="Fraud & ATO scoring API", version="2.0",
              description=f"Model: {cfg.get('model')} | threshold {THRESHOLD} (cost-optimal, FP = EUR {cfg.get('fp_cost_eur')})")


def score_frame(raw: pd.DataFrame) -> list[dict]:
    X = add_features(raw)[MODEL_FEATURES]
    proba = model.predict_proba(X)[:, 1]
    sv = explainer.shap_values(prep.transform(X))
    out = []
    for i, p in enumerate(proba):
        block = bool(p >= THRESHOLD)
        top = np.argsort(-sv[i])[:3] if block else np.argsort(sv[i])[:3]
        out.append({
            "fraud_probability": round(float(p), 6),
            "decision": "BLOCK" if block else "APPROVE",
            "threshold": THRESHOLD,
            # BLOCK: features pushing towards fraud; APPROVE: features pushing towards legit
            "top_reasons": [{"feature": NAMES[j], "value": round(float(X[NAMES[j]].iloc[i]), 4),
                             "shap": round(float(sv[i][j]), 4)} for j in top],
        })
    return out


@app.get("/health")
def health():
    return {"status": "ok", "model": cfg.get("model"), "threshold": THRESHOLD}


@app.post("/score", response_model=Decision)
def score(txn: Transaction):
    return score_frame(pd.DataFrame([txn.model_dump()]))[0]


@app.post("/score_batch", response_model=List[Decision])
def score_batch(txns: List[Transaction]):
    return score_frame(pd.DataFrame([t.model_dump() for t in txns]))
