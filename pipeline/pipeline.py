import numpy as np
import joblib

from validation.data_validation import DataValidator
from drift.drift_detection import detect_drift
from pipeline.meta_features import build_meta_features


def compute_drift_score(report):
    psi_vals = [v["psi"] for v in report["feature_drift"].values()]
    return np.mean(psi_vals)


def adaptive_threshold(base, drift, quality):
    t = base

    if drift > 0.2:
        t -= 0.05
    if drift > 0.3:
        t -= 0.05

    if quality < 0.6:
        t += 0.05

    return np.clip(t, 0.3, 0.7)


def run_pipeline(train_df, test_df):

    rf = joblib.load("models/rf_model.pkl")
    iso = joblib.load("models/if_model.pkl")
    meta = joblib.load("models/meta_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    base_thr = joblib.load("models/threshold.pkl")

    X_train = train_df.drop("Class", axis=1).copy()
    X_test = test_df.drop("Class", axis=1).copy()

    if "Amount" in X_test.columns:
        X_train[["Amount","Time"]] = scaler.transform(X_train[["Amount","Time"]])
        X_test[["Amount","Time"]] = scaler.transform(X_test[["Amount","Time"]])

    validator = DataValidator(X_test)
    quality = validator.dataset_score()

    drift_report = detect_drift(X_train, X_test)
    drift_score = compute_drift_score(drift_report)

    meta_X = build_meta_features(rf, iso, validator, X_test)
    probs = meta.predict_proba(meta_X)[:, 1]

    iso_score = -iso.decision_function(X_test)
    iso_score = (iso_score - iso_score.min()) / (iso_score.max() - iso_score.min() + 1e-6)

    anomalies = (iso_score > 0.6).astype(int)

    confidence = np.abs(probs - 0.5) * 2

    final_scores = (
        (0.75 + 0.25 * confidence) * probs +
        (0.25 - 0.25 * confidence) * iso_score
    )

    threshold = adaptive_threshold(base_thr, drift_score, quality)

    preds = []
    severity = []

    for s, a in zip(final_scores, anomalies):

        if s > threshold:
            preds.append(1)

        elif s > threshold - 0.12 and a == 1:
            preds.append(1)

        elif a == 1 and s > 0.3:
            preds.append(1)

        elif s > 0.65:
            preds.append(1)

        else:
            preds.append(0)
        # 🔥 Fraud severity scoring
        severity.append(min(1, s * (1 + a)))

    # 🔥 Retraining trigger
    retrain_flag = drift_score > 0.25 or quality < 0.5

    return {
        "scores": final_scores.tolist(),
        "fraud_predictions": preds,
        "threshold": float(threshold),
        "quality_score": float(quality),
        "drift": drift_report,
        "anomalies": anomalies.tolist(),
        "severity": severity,
        "retrain": retrain_flag
    }