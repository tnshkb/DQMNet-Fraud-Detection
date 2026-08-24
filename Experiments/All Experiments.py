

import os
import sys

# Move working directory to project root
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.join(BASE_DIR, "..")
os.chdir(ROOT_DIR)

# ensure imports work
sys.path.append(ROOT_DIR)
import numpy as np
import pandas as pd

from sklearn.metrics import recall_score, precision_score, f1_score, confusion_matrix
from sklearn.ensemble import IsolationForest
from scipy.stats import zscore

from pipeline.pipeline import run_pipeline


# ======================
# LOAD DATA
# ======================
def load_data():
    df = pd.read_csv("data/raw/creditcard.csv")
    df = df.sort_values("Time").reset_index(drop=True)

    split = int(len(df) * 0.7)
    train_df = df.iloc[:split]
    test_df = df.iloc[split:]

    return train_df, test_df


# ======================
# EXP 1: Missing Data
# ======================
def exp1_missing(train_df, test_df):
    print("\n===== EXP 1: Missing Data =====")

    levels = [0.05, 0.1, 0.2, 0.4]

    for lvl in levels:
        df = test_df.copy()

        np.random.seed(42)
        mask = np.random.rand(*df.shape) < lvl
        df = df.mask(mask)

        df = df.fillna(df.median())

        result = run_pipeline(train_df, df)

        y_true = df["Class"]
        y_pred = result["fraud_predictions"]

        rec = recall_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)

        print(f"Missing {int(lvl*100)}% -> Recall: {rec:.4f}, F1: {f1:.4f}")


# ======================
# EXP 2: Duplicates
# ======================
def exp2_duplicates(train_df, test_df):
    print("\n===== EXP 2: Duplicates =====")

    dup_df = pd.concat([test_df, test_df.sample(frac=0.2, random_state=42)])

    result_dup = run_pipeline(train_df, dup_df)
    rec_dup = recall_score(dup_df["Class"], result_dup["fraud_predictions"])
    f1_dup = f1_score(dup_df["Class"], result_dup["fraud_predictions"])

    clean_df = dup_df.drop_duplicates()

    result_clean = run_pipeline(train_df, clean_df)
    rec_clean = recall_score(clean_df["Class"], result_clean["fraud_predictions"])
    f1_clean = f1_score(clean_df["Class"], result_clean["fraud_predictions"])

    print(f"With Duplicates -> Recall: {rec_dup:.4f}, F1: {f1_dup:.4f}")
    print(f"Without Duplicates -> Recall: {rec_clean:.4f}, F1: {f1_clean:.4f}")


# ======================
# EXP 3: Anomaly Comparison
# ======================
def exp3_anomaly(train_df, test_df):
    print("\n===== EXP 3: Anomaly Comparison =====")

    X = test_df.drop("Class", axis=1)
    y = test_df["Class"]

    # Isolation Forest
    iso = IsolationForest(contamination=0.002, random_state=42)
    iso.fit(X)
    iso_pred = (iso.predict(X) == -1).astype(int)

    # Z-score
    z = np.abs(zscore(X))
    z_pred = (z > 3).any(axis=1).astype(int)

    # Hybrid
    result = run_pipeline(train_df, test_df)
    hybrid_pred = result["fraud_predictions"]

    print(f"Isolation Forest -> Recall: {recall_score(y, iso_pred):.4f}")
    print(f"Z-score -> Recall: {recall_score(y, z_pred):.4f}")
    print(f"Hybrid Model -> Recall: {recall_score(y, hybrid_pred):.4f}")


# ======================
# EXP 4: Drift Impact
# ======================
def exp4_drift(train_df, test_df):
    print("\n===== EXP 4: Drift Impact =====")

    factors = [1.0, 1.2, 1.5, 2.0]

    for f in factors:
        df = test_df.copy()

        if "Amount" in df.columns:
            df["Amount"] *= f

        result = run_pipeline(train_df, df)

        y_true = df["Class"]
        y_pred = result["fraud_predictions"]

        rec = recall_score(y_true, y_pred)

        psi = np.mean([
            v["psi"] for v in result["drift"]["feature_drift"].values()
        ])

        print(f"Drift x{f} -> Recall: {rec:.4f}, PSI: {psi:.4f}")


# ======================
# EXP 5: Cost Evaluation
# ======================
def exp5_cost(train_df, test_df):
    print("\n===== EXP 5: Cost Evaluation =====")

    result = run_pipeline(train_df, test_df)

    y_true = test_df["Class"]
    y_pred = result["fraud_predictions"]

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    cost = (fn * 10000) + (fp * 100)

    print(f"TP: {tp}, FP: {fp}, FN: {fn}, TN: {tn}")
    print(f"Total Cost: {cost}")


# ======================
# RUN ALL
# ======================
if __name__ == "__main__":
    train_df, test_df = load_data()

    exp1_missing(train_df, test_df)
    exp2_duplicates(train_df, test_df)
    exp3_anomaly(train_df, test_df)
    exp4_drift(train_df, test_df)
    exp5_cost(train_df, test_df)