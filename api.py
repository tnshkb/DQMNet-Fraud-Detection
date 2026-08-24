from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
import joblib
import traceback
import warnings
warnings.filterwarnings("ignore")

from validation.quality_model import QualityModel
from utils.shap_explainer import FraudExplainer

app = FastAPI(
    title="DQMNet Fraud Detection API",
    description="Dynamic Quality-aware MLOps Network for Credit Card Fraud Detection",
    version="1.0.0"
)

print("Loading models...")
try:
    rf        = joblib.load("models/rf_model.pkl")
    scaler    = joblib.load("models/scaler.pkl")
    thr       = joblib.load("models/threshold.pkl")
    qm        = QualityModel.load("models/quality_model.pkl")
    explainer = FraudExplainer.load("models/shap_explainer.pkl")
    print("All models loaded!")
except Exception as e:
    print(f"Warning loading models: {e}")
    rf = scaler = thr = qm = explainer = None

FEATURES = [f"V{i}" for i in range(1, 29)] + ["Time", "Amount"]

class Transaction(BaseModel):
    features: Dict[str, float]
    explain: Optional[bool] = False

class FraudPrediction(BaseModel):
    fraud_probability: float
    is_fraud: bool
    quality_score: float
    confidence: float
    risk_level: str
    explanation: Optional[List[Dict]] = None

class BatchRequest(BaseModel):
    transactions: List[Dict[str, float]]

def get_risk_level(prob):
    if prob >= 0.8:
        return "CRITICAL"
    elif prob >= 0.6:
        return "HIGH"
    elif prob >= 0.4:
        return "MEDIUM"
    elif prob >= 0.2:
        return "LOW"
    else:
        return "MINIMAL"

def prepare_features(features):
    row = {col: features.get(col, 0.0) for col in FEATURES}
    return pd.DataFrame([row])

def predict_single(X):
    X_np = X.values
    X_sc = pd.DataFrame(
        scaler.transform(X_np),
        columns=X.columns
    )
    prob = float(rf.predict_proba(X_sc)[:, 1][0])
    # Pass as numpy to avoid alignment issues
    X_for_quality = pd.DataFrame(
        X.values,
        columns=X.columns
    )
    Q = float(qm.predict_quality(X_for_quality)[0])
    gamma = 1.6674
    prior = 0.0017
    Q_g = float(Q ** gamma)
    prob_c = Q_g * prob + (1 - Q_g) * prior
    return prob_c, Q

@app.get("/")
def root():
    return {"message": "DQMNet Fraud Detection API", "version": "1.0.0", "docs": "/docs"}

@app.get("/health")
def health():
    return {"status": "healthy", "models_loaded": rf is not None, "version": "1.0.0"}

@app.post("/predict", response_model=FraudPrediction)
def predict_fraud(transaction: Transaction):
    if rf is None:
        raise HTTPException(status_code=503, detail="Models not loaded")
    try:
        X = prepare_features(transaction.features)
        prob_c, Q = predict_single(X)
        is_fraud = prob_c >= float(thr)
        confidence = float(abs(prob_c - 0.5) * 2)
        explanation = None
        if transaction.explain and explainer:
            exp = explainer.explain_transaction(
                X.iloc[0],
                feature_names=list(X.columns)
            )
            explanation = exp["top_features"]
        return FraudPrediction(
            fraud_probability=round(prob_c, 4),
            is_fraud=is_fraud,
            quality_score=round(Q, 4),
            confidence=round(confidence, 4),
            risk_level=get_risk_level(prob_c),
            explanation=explanation
        )
    except Exception as e:
        error_detail = traceback.format_exc()
        print(f"ERROR in /predict: {error_detail}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict/batch")
def predict_batch(request: BatchRequest):
    if rf is None:
        raise HTTPException(status_code=503, detail="Models not loaded")
    try:
        results = []
        for txn in request.transactions:
            X = prepare_features(txn)
            prob_c, Q = predict_single(X)
            results.append({
                "fraud_probability": round(prob_c, 4),
                "is_fraud": prob_c >= float(thr),
                "quality_score": round(Q, 4),
                "risk_level": get_risk_level(prob_c)
            })
        return {
            "predictions": results,
            "total": len(results),
            "fraud_count": sum(1 for r in results if r["is_fraud"])
        }
    except Exception as e:
        error_detail = traceback.format_exc()
        print(f"ERROR in /predict/batch: {error_detail}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/model/info")
def model_info():
    return {
        "framework": "DQMNet",
        "version": "1.0.0",
        "components": {
            "TQE": "Transaction Quality Estimator",
            "QASE": "Quality-Aware Stacking Ensemble",
            "TDIC": "Temporal Drift Intelligence and Continual MLOps"
        },
        "datasets": ["ULB Credit Card", "PaySim"],
        "threshold": float(thr) if thr else None,
        "features": 30
    }
