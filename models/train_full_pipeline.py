import pandas as pd
import joblib
import os
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, IsolationForest, GradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    average_precision_score, confusion_matrix
)

from imblearn.over_sampling import SMOTE

from validation.data_validation import DataValidator
from pipeline.meta_features import build_meta_features


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "creditcard.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODEL_DIR, exist_ok=True)


def train_all(df):

    X = df.drop("Class", axis=1)
    y = df["Class"]

    print("Fraud Ratio:", round(y.mean(), 6))

    # ======================
    # 🔥 70 / 20 / 10 SPLIT
    # ======================
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, stratify=y, test_size=0.3, random_state=42
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, stratify=y_temp, test_size=1/3, random_state=42
    )

    scaler = RobustScaler()

    X_train = X_train.copy()
    X_val = X_val.copy()
    X_test = X_test.copy()

    X_train[["Amount","Time"]] = scaler.fit_transform(X_train[["Amount","Time"]])
    X_val[["Amount","Time"]] = scaler.transform(X_val[["Amount","Time"]])
    X_test[["Amount","Time"]] = scaler.transform(X_test[["Amount","Time"]])

    # ======================
    # 🔥 SMOTE
    # ======================
    sm = SMOTE(random_state=42)
    X_bal, y_bal = sm.fit_resample(X_train, y_train)

    # ======================
    # 🔥 RF
    # ======================
    rf = RandomForestClassifier(
        n_estimators=150,
        max_depth=12,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42
    )
    rf.fit(X_bal, y_bal)

    # ======================
    # 🔥 IF
    # ======================
    iso = IsolationForest(
        n_estimators=100,
        contamination=0.002,
        random_state=42,
        n_jobs=-1
    )
    iso.fit(X_train)

    # ======================
    # 🔥 META MODEL
    # ======================
    validator_train = DataValidator(df.loc[X_train.index])
    meta_X_train = build_meta_features(rf, iso, validator_train, X_train)

    meta_model = CalibratedClassifierCV(
        GradientBoostingClassifier(
            n_estimators=250,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.8,
            random_state=42
        ),
        method='sigmoid',
        cv=2
    )

    # 🔥 KEY FIX: CLASS WEIGHTING
    weights = pd.Series(y_train).map({0: 1, 1: 6}).values
    meta_model.fit(meta_X_train, y_train, sample_weight=weights)

    # ======================
    # 🔥 VALIDATION
    # ======================
    validator_val = DataValidator(df.loc[X_val.index])
    val_meta = build_meta_features(rf, iso, validator_val, X_val)
    val_probs = meta_model.predict_proba(val_meta)[:, 1]

    # 🔥 RECALL-PRIORITY THRESHOLD
    best_thr = 0.35
    best_score = 0

    for t in np.linspace(0.25, 0.6, 60):
        preds = (val_probs > t).astype(int)

        p = precision_score(y_val, preds, zero_division=0)
        r = recall_score(y_val, preds, zero_division=0)

        score = (0.75 * r) + (0.25 * p)

        if score > best_score and p > 0.7:
            best_score = score
            best_thr = t

    val_preds = (val_probs > best_thr).astype(int)

    print("\n===== VALIDATION =====")
    print("Threshold:", round(best_thr, 4))
    print("Precision:", round(precision_score(y_val, val_preds), 4))
    print("Recall:", round(recall_score(y_val, val_preds), 4))
    print("F1:", round(f1_score(y_val, val_preds), 4))
    print("AUPRC:", round(average_precision_score(y_val, val_probs), 4))

    # ======================
    # 🔥 TEST
    # ======================
    validator_test = DataValidator(df.loc[X_test.index])
    test_meta = build_meta_features(rf, iso, validator_test, X_test)
    test_probs = meta_model.predict_proba(test_meta)[:, 1]

    test_preds = (test_probs > best_thr).astype(int)

    print("\n===== TEST (FINAL) =====")
    print("Precision:", round(precision_score(y_test, test_preds), 4))
    print("Recall:", round(recall_score(y_test, test_preds), 4))
    print("F1:", round(f1_score(y_test, test_preds), 4))
    print("AUPRC:", round(average_precision_score(y_test, test_probs), 4))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, test_preds))

    # ======================
    # 🔥 SAVE
    # ======================
    joblib.dump(rf, os.path.join(MODEL_DIR, "rf_model.pkl"))
    joblib.dump(iso, os.path.join(MODEL_DIR, "if_model.pkl"))
    joblib.dump(meta_model, os.path.join(MODEL_DIR, "meta_model.pkl"))
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
    joblib.dump(best_thr, os.path.join(MODEL_DIR, "threshold.pkl"))


    print("\n✅ TRAIN COMPLETE")


if __name__ == "__main__":
    df = pd.read_csv(DATA_PATH)
    train_all(df)