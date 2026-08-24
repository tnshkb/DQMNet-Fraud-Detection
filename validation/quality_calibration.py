import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import brier_score_loss


class QualityCalibration:
    """
    Adjusts fraud probability using transaction quality score.

    Formula:
    P_Q(x) = Q^gamma * P(x) + (1 - Q^gamma) * P_prior

    gamma* = argmin BrierScore(P_Q, y)
    """

    def _init_(self):
        self.gamma = 1.0
        self.prior = 0.5
        self.fitted = False

    def fit(self, P: np.ndarray, Q: np.ndarray, y: np.ndarray):
        """
        Learn best gamma using validation data.

        P : fraud probabilities from the model, shape (n,)
        Q : transaction quality scores from QualityModel, shape (n,)
        y : true labels (0 or 1), shape (n,)
        """
        # Estimate prior from training labels
        self.prior = float(np.mean(y))

        def brier(gamma):
            P_Q = self._calibrate(P, Q, gamma)
            return brier_score_loss(y, P_Q)

        result = minimize_scalar(brier, bounds=(0.1, 5.0), method='bounded')
        self.gamma = float(result.x)
        self.fitted = True

        print(f"Optimal gamma: {self.gamma:.4f}")
        print(f"Prior fraud rate: {self.prior:.4f}")
        return self

    def _calibrate(self, P: np.ndarray, Q: np.ndarray, gamma: float) -> np.ndarray:
        Q_gamma = np.power(np.clip(Q, 1e-6, 1.0), gamma)
        P_Q = Q_gamma * P + (1 - Q_gamma) * self.prior
        return np.clip(P_Q, 0.0, 1.0)

    def transform(self, P: np.ndarray, Q: np.ndarray) -> np.ndarray:
        """
        Apply calibration to new predictions.

        P : raw fraud probabilities, shape (n,)
        Q : quality scores, shape (n,)

        Returns calibrated probabilities.
        """
        if not self.fitted:
            raise RuntimeError("Call fit() before transform().")
        return self._calibrate(P, Q, self.gamma)

    def fit_transform(self, P: np.ndarray, Q: np.ndarray, y: np.ndarray) -> np.ndarray:
        self.fit(P, Q, y)
        return self.transform(P, Q)