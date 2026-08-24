import numpy as np
import pandas as pd

CORRUPTION_LEVELS = [0.01, 0.05, 0.10, 0.20]

class CorruptionGenerator:
    def __init__(self, random_state=42):
        self.rng = np.random.RandomState(random_state)

    def generate_corrupted_dataset(self, X, rho):
        X_c = X.copy().values.astype(float)
        n, m = X_c.shape
        n_corrupt = max(1, int(n * rho))

        # Missing values
        rows = self.rng.randint(0, n, n_corrupt)
        cols = self.rng.randint(0, m, n_corrupt)
        X_c[rows, cols] = np.nan

        # Gaussian noise
        rows = self.rng.randint(0, n, n_corrupt)
        cols = self.rng.randint(0, m, n_corrupt)
        std = np.nanstd(X_c, axis=0)
        std[std == 0] = 1
        X_c[rows, cols] += self.rng.randn(n_corrupt) * 3 * std[cols]

        # Extreme outliers
        rows = self.rng.randint(0, n, n_corrupt)
        cols = self.rng.randint(0, m, n_corrupt)
        X_c[rows, cols] = self.rng.choice([-1, 1], n_corrupt) * 10 * std[cols]

        # Negative Amount (last column assumed or find it)
        amount_idx = list(X.columns).index('Amount') if 'Amount' in X.columns else -1
        if amount_idx >= 0:
            rows = self.rng.randint(0, n, n_corrupt)
            X_c[rows, amount_idx] = -np.abs(self.rng.randn(n_corrupt) * 100 + 100)

        return pd.DataFrame(X_c, columns=X.columns)

    def generate_all_levels(self, X):
        return {rho: self.generate_corrupted_dataset(X, rho) for rho in CORRUPTION_LEVELS}
