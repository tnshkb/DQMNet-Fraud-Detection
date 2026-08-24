import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, entropy


def calculate_psi(expected, actual, buckets=10):

    expected = expected.dropna()
    actual = actual.dropna()

    breakpoints = np.percentile(expected, np.linspace(0, 100, buckets + 1))
    breakpoints = np.unique(breakpoints)

    if len(breakpoints) < 3:
        return 0.0

    expected_bins = np.digitize(expected, breakpoints[1:-1], right=True)
    actual_bins = np.digitize(actual, breakpoints[1:-1], right=True)

    psi = 0
    epsilon = 1e-6

    for b in range(len(breakpoints) - 1):
        e_perc = (expected_bins == b).sum() / len(expected)
        a_perc = (actual_bins == b).sum() / len(actual)

        e_perc = max(e_perc, epsilon)
        a_perc = max(a_perc, epsilon)

        psi += (e_perc - a_perc) * np.log(e_perc / a_perc)

    return float(psi)


def calculate_kl(expected, actual, bins=20):

    expected = expected.dropna()
    actual = actual.dropna()

    hist_range = (
        min(expected.min(), actual.min()),
        max(expected.max(), actual.max())
    )

    e_hist, _ = np.histogram(expected, bins=bins, range=hist_range, density=True)
    a_hist, _ = np.histogram(actual, bins=bins, range=hist_range, density=True)

    epsilon = 1e-6
    e_hist = np.where(e_hist == 0, epsilon, e_hist)
    a_hist = np.where(a_hist == 0, epsilon, a_hist)

    return float(entropy(e_hist, a_hist))


def calculate_ks(expected, actual):
    stat, p_value = ks_2samp(expected, actual)
    return float(stat), float(p_value)


def detect_label_shift(train_df, test_df):

    if "Class" not in train_df.columns or "Class" not in test_df.columns:
        return None

    train_dist = train_df["Class"].value_counts(normalize=True)
    test_dist = test_df["Class"].value_counts(normalize=True)

    train_dist = train_dist.reindex([0, 1], fill_value=0)
    test_dist = test_dist.reindex([0, 1], fill_value=0)

    shift = abs(train_dist - test_dist)

    return {
        "train_distribution": train_dist.to_dict(),
        "test_distribution": test_dist.to_dict(),
        "shift": shift.to_dict(),
        "drift": float(shift.max()) > 0.05
    }


def detect_drift(train_df, test_df):

    drift_report = {}

    for col in train_df.columns:

        if col in ["Class", "Time"]:
            continue

        if not np.issubdtype(train_df[col].dtype, np.number):
            continue

        try:
            psi = calculate_psi(train_df[col], test_df[col])
            kl = calculate_kl(train_df[col], test_df[col])
            ks_stat, ks_p = calculate_ks(train_df[col], test_df[col])

            # 🔥 Weighted decision (more stable)
            drift_score = (
                0.5 * psi +
                0.3 * kl +
                0.2 * ks_stat
            )

            drift_flag = drift_score > 0.25 or ks_p < 0.05

            drift_report[col] = {
                "psi": round(psi, 4),
                "kl": round(kl, 4),
                "ks_stat": round(ks_stat, 4),
                "ks_pvalue": round(ks_p, 4),
                "drift": drift_flag
            }

        except Exception:
            drift_report[col] = {
                "psi": 0,
                "kl": 0,
                "ks_stat": 0,
                "ks_pvalue": 1,
                "drift": False
            }

    label_shift = detect_label_shift(train_df, test_df)

    return {
        "feature_drift": drift_report,
        "label_drift": label_shift
    }
