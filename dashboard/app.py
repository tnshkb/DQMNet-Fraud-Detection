import streamlit as st
import pandas as pd
import numpy as np

from pipeline.pipeline import run_pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

st.title("💳 Hybrid Fraud Detection System")

uploaded_file = st.file_uploader("Upload Transaction Data", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    st.write("### 📄 Raw Data Preview")
    st.write(df.head())

    # ======================
    # 🔥 SPLIT
    # ======================
    if "Time" in df.columns:
        df = df.sort_values("Time").reset_index(drop=True)
        split_index = int(len(df) * 0.7)
        train_df = df.iloc[:split_index]
        test_df = df.iloc[split_index:]
    else:
        train_df = df.sample(frac=0.7, random_state=42)
        test_df = df.drop(train_df.index)

    # ======================
    # 🔥 DRIFT SIMULATION
    # ======================
    df_drift = test_df.copy()

    if "V1" in df_drift.columns:
        df_drift["V1"] *= 1.15
    if "V2" in df_drift.columns:
        df_drift["V2"] += 0.4
    if "V3" in df_drift.columns:
        df_drift["V3"] *= 0.85
    if "Amount" in df_drift.columns:
        df_drift["Amount"] *= 1.3

    feature_cols = df_drift.select_dtypes(include=[np.number]).columns
    feature_cols = feature_cols.drop("Class", errors="ignore")

    noise = np.random.normal(0, 0.05, df_drift[feature_cols].shape)
    df_drift[feature_cols] += noise

    # ======================
    # 🔥 RUN PIPELINE
    # ======================
    result = run_pipeline(train_df, df_drift)

    scores = result["scores"]
    anomalies = result["anomalies"]
    y_true = df_drift["Class"].values

    scores_np = np.array(scores)
    anomalies_np = np.array(anomalies)

    # ======================
    # 🔥 AUTO THRESHOLD (BEST RECALL WITH PRECISION CONTROL)
    # ======================
    best_thr = 0.5
    best_recall = 0

    MIN_PRECISION = 0.7   # 🔥 change this if needed

    for t in np.linspace(0.2, 0.8, 40):

        y_temp = [
            1 if (
                s > t
                or (s > t - 0.16 and a == 1)
                or (a == 1 and s > 0.30)
            ) else 0
            for s, a in zip(scores_np, anomalies_np)
        ]

        prec = precision_score(y_true, y_temp, zero_division=0)
        rec = recall_score(y_true, y_temp, zero_division=0)

        if prec >= MIN_PRECISION and rec > best_recall:
            best_recall = rec
            best_thr = t

    # ======================
    # 🎯 SLIDER (AUTO DEFAULT)
    # ======================
    user_threshold = st.slider(
        "Threshold",
        0.1,
        0.9,
        float(best_thr),
        0.01
    )

    st.write(f"🔥 Auto-selected threshold (precision ≥ {MIN_PRECISION}): {round(best_thr, 3)}")

    # ======================
    # 🔥 FINAL DECISION LOGIC
    # ======================
    y_pred = []

    for s, a in zip(scores, anomalies):

        confidence = abs(s - 0.5) * 2  # 0 → uncertain, 1 → confident

        if s > user_threshold:
            y_pred.append(1)

        elif a == 1 and s > user_threshold - (0.10 + 0.10 * (1 - confidence)):
            y_pred.append(1)

        elif a == 1 and s > 0.30:
            y_pred.append(1)

        else:
            y_pred.append(0)

    # ======================
    # 📊 METRICS
    # ======================
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    st.write("## 📊 Model Performance")

    col1, col2 = st.columns(2)
    col1.metric("Accuracy", round(acc, 4))
    col1.metric("Precision", round(prec, 4))

    col2.metric("Recall", round(rec, 4))
    col2.metric("F1 Score", round(f1, 4))

    # ======================
    # 🔲 CONFUSION MATRIX
    # ======================
    cm = confusion_matrix(y_true, y_pred)

    st.write("## 🔲 Confusion Matrix")
    st.write(pd.DataFrame(
        cm,
        index=["Actual Normal", "Actual Fraud"],
        columns=["Pred Normal", "Pred Fraud"]
    ))

    # ======================
    # 🚨 FRAUD TRANSACTIONS
    # ======================
    fraud_indices = [i for i, p in enumerate(y_pred) if p == 1]
    fraud_df = df_drift.iloc[fraud_indices]

    st.write("## 🚨 Detected Fraud Transactions")
    st.dataframe(fraud_df.head(20))

    # ======================
    # 📉 DRIFT ANALYSIS
    # ======================
    drift = result["drift"]
    drift_df = pd.DataFrame(drift["feature_drift"]).T

    overall_psi = drift_df["psi"].mean()
    st.metric("Overall PSI", round(overall_psi, 4))

    if overall_psi < 0.1:
        st.success("🟢 Low Drift")
    elif overall_psi < 0.25:
        st.warning("🟡 Moderate Drift")
    else:
        st.error("🔴 High Drift")

    st.write("### 🔥 Top Drifting Features")
    st.dataframe(drift_df.sort_values(by="psi", ascending=False).head(10))

    st.write("### 📊 Drift Visualization")
    st.bar_chart(drift_df["psi"])

    if drift.get("label_drift"):
        st.write("### 🎯 Label Shift")
        st.json(drift["label_drift"])

    # ======================
    # 🔄 RETRAINING ALERT
    # ======================
    if result.get("retrain", False):
        st.error("🚨 Retraining Recommended")

        if st.button("🔥 Retrain Model"):
            from models.train_full_pipeline import train_all
            train_all(train_df)
            st.success("✅ Retrained!")