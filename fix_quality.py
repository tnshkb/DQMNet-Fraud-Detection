with open('validation/data_validation.py', 'w') as f:
    f.write('''import numpy as np
import pandas as pd
from scipy import stats


class TransactionValidator:

    def __init__(self):
        self.train_mean = None
        self.train_std = None
        self.lower_bounds = None
        self.upper_bounds = None
        self.amount_col = None
        self.fitted = False
        self.feature_names = None

    def fit(self, X, amount_field=None):
        self.feature_names = list(X.columns)
        self.train_mean = X.mean()
        self.train_std = X.std().replace(0, 1)
        self.lower_bounds = self.train_mean - 5 * self.train_std
        self.upper_bounds = self.train_mean + 5 * self.train_std
        if amount_field is not None:
            self.amount_col = amount_field
        else:
            self.amount_col = None
            for col in ["Amount", "amount", "AMOUNT", "trans_amount"]:
                if col in X.columns:
                    self.amount_col = col
                    break
        self.fitted = True
        return self

    def transform(self, X):
        if not self.fitted:
            raise RuntimeError("Call fit() first.")

        # Align columns to training order
        X = X.copy()
        if self.feature_names is not None:
            missing = [c for c in self.feature_names if c not in X.columns]
            for c in missing:
                X[c] = 0.0
            X = X[self.feature_names]

        # 1. Missing severity
        missing_sev = X.isna().mean(axis=1).values

        # 2. Outlier severity
        mean = self.train_mean.reindex(X.columns).fillna(0)
        std  = self.train_std.reindex(X.columns).fillna(1)
        z = np.abs((X - mean) / std).fillna(0)
        outlier_sev = (z > 3).mean(axis=1).values

        # 3. Range violation using numpy
        X_np = X.fillna(0).values
        lb = self.lower_bounds.reindex(X.columns).fillna(-999).values
        ub = self.upper_bounds.reindex(X.columns).fillna(999).values
        range_viol = ((X_np < lb) | (X_np > ub)).mean(axis=1)

        # 4. Consistency violation
        consistency_viol = np.zeros(len(X))
        if self.amount_col is not None and self.amount_col in X.columns:
            consistency_viol = (
                X[self.amount_col].fillna(0) < 0
            ).astype(float).values

        return np.column_stack([
            missing_sev, outlier_sev,
            range_viol, consistency_viol
        ])

    def fit_transform(self, X, amount_field=None):
        return self.fit(X, amount_field).transform(X)


def compute_dataset_quality_score(X):
    missing = X.isna().mean().mean()
    duplicate = X.duplicated().mean()
    amount_col = None
    for col in ["Amount", "amount", "AMOUNT"]:
        if col in X.columns:
            amount_col = col
            break
    negative_amount = float(
        (X[amount_col] < 0).mean()
    ) if amount_col else 0.0
    numeric_cols = X.select_dtypes(include=[np.number])
    z_scores = np.abs(stats.zscore(numeric_cols.fillna(0)))
    outlier_ratio = (z_scores > 3).mean().mean()
    return float(
        np.clip(1.0 - (missing + duplicate +
                negative_amount + outlier_ratio),
                0.0, 1.0)
    )
''')
print("Done!")