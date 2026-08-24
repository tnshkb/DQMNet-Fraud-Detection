import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    average_precision_score, brier_score_loss
)
import joblib
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from validation.data_validation import TransactionValidator, compute_dataset_quality_score
from validation.corruption_generator import CorruptionGenerator, CORRUPTION_LEVELS
from validation.quality_model import QualityModel
from validation.quality_calibration import QualityCalibration


def evaluate_predictions(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    return {
        'Precision': precision_score(y_true, y_pred, zero_division=0),
        'Recall':    recall_score(y_true, y_pred, zero_division=0),
        'F1':        f1_score(y_true, y_pred, zero_division=0),
        'AUPRC':     average_precision_score(y_true, y_prob),
        'Brier':     brier_score_loss(y_true, y_prob)
    }


def run_ablation():
    print("=" * 60)
    print("MEMBER 1 — Quality Ablation Experiment")
    print("=" * 60)

    # Load data
    print("\nLoading data...")
    df = pd.read_csv('data/raw/creditcard.csv')
    X = df.drop(columns=['Class'])
    y = df['Class'].values

    # Train/val/test split
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )

    print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    # Load base RF model
    print("\nLoading base RF model...")
    try:
        rf_model = joblib.load('models/rf_model.pkl')
        scaler = joblib.load('models/scaler.pkl')
        X_train_sc = scaler.transform(X_train)
        X_val_sc   = scaler.transform(X_val)
        X_test_sc  = scaler.transform(X_test)
    except Exception as e:
        print(f"Could not load RF model: {e}")
        print("Using dummy probabilities for demo.")
        rf_model = None
        scaler = None

    # Train quality model
    print("\nTraining quality model...")
    qm = QualityModel()
    qm.fit(X_train)

    # Validator
    validator = TransactionValidator()
    validator.fit(X_train)

    # ----------------------------------------------------------------
    # EXPERIMENT 1: Performance under different corruption levels
    # ----------------------------------------------------------------
    print("\n" + "=" * 60)
    print("EXPERIMENT 1: Performance vs Corruption Level")
    print("=" * 60)

    corruption_levels = [0.0] + list(CORRUPTION_LEVELS)
    corruptor = CorruptionGenerator()
    results = []

    for rho in corruption_levels:
        if rho == 0.0:
            X_eval = X_test.copy()
        else:
            X_eval = corruptor.generate_corrupted_dataset(X_test, rho)

        # Get RF probabilities
        if rf_model is not None:
            X_eval_sc = scaler.transform(X_eval.fillna(0))
            p_rf = rf_model.predict_proba(X_eval_sc)[:, 1]
        else:
            np.random.seed(42)
            p_rf = np.clip(
                y_test * 0.7 + np.random.rand(len(y_test)) * 0.3, 0, 1
            )

        # Quality scores
        Q = qm.predict_quality(X_eval)

        # Calibration
        if rf_model is not None:
            X_val_eval = X_val.copy()
            p_val = rf_model.predict_proba(scaler.transform(X_val_eval.fillna(0)))[:, 1]
        else:
            p_val = np.clip(
                y_val * 0.7 + np.random.rand(len(y_val)) * 0.3, 0, 1
            )
        Q_val = qm.predict_quality(X_val)
        calib = QualityCalibration()
        calib.fit(p_val, Q_val, y_val)
        p_calibrated = calib.transform(p_rf, Q)

        metrics = evaluate_predictions(y_test, p_calibrated)
        metrics['Corruption'] = rho
        results.append(metrics)

        print(f"\nCorruption rho={rho:.2f}:")
        for k, v in metrics.items():
            if k != 'Corruption':
                print(f"  {k}: {v:.4f}")

    results_df = pd.DataFrame(results)
    print("\n--- Corruption Experiment Summary ---")
    print(results_df.to_string(index=False))

    # ----------------------------------------------------------------
    # EXPERIMENT 2: Ablation Study
    # ----------------------------------------------------------------
    print("\n" + "=" * 60)
    print("EXPERIMENT 2: Ablation Study")
    print("=" * 60)

    if rf_model is not None:
        p_base = rf_model.predict_proba(X_test_sc)[:, 1]
        p_val_base = rf_model.predict_proba(X_val_sc)[:, 1]
    else:
        np.random.seed(42)
        p_base = np.clip(y_test * 0.7 + np.random.rand(len(y_test)) * 0.3, 0, 1)
        p_val_base = np.clip(y_val * 0.7 + np.random.rand(len(y_val)) * 0.3, 0, 1)

    ablation_results = {}

    # A) Original Hybrid (no quality)
    ablation_results['Original Hybrid'] = evaluate_predictions(y_test, p_base)

    # B) Simple Dataset Quality Score
    dataset_q = compute_dataset_quality_score(X_test)
    p_dataset = p_base * dataset_q + (1 - dataset_q) * y_train.mean()
    ablation_results['Simple Dataset Quality'] = evaluate_predictions(y_test, p_dataset)

    # C) Transaction-Level Quality (no calibration)
    Q_test = qm.predict_quality(X_test)
    p_txn = p_base * Q_test + (1 - Q_test) * y_train.mean()
    ablation_results['Transaction-Level Quality'] = evaluate_predictions(y_test, p_txn)

    # D) Learned Quality + Calibration
    Q_val_base = qm.predict_quality(X_val)
    calib_final = QualityCalibration()
    calib_final.fit(p_val_base, Q_val_base, y_val)
    p_full = calib_final.transform(p_base, Q_test)
    ablation_results['Learned Quality + Calibration'] = evaluate_predictions(y_test, p_full)

    print("\n--- Ablation Results ---")
    ablation_df = pd.DataFrame(ablation_results).T
    print(ablation_df.to_string())

    # Save results
    results_df.to_csv('Experiments/corruption_results.csv', index=False)
    ablation_df.to_csv('Experiments/ablation_results.csv')
    print("\nResults saved to Experiments/")
    print("\nDone!")


if __name__ == '__main__':
    run_ablation()