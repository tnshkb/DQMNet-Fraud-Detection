import numpy as np
from sklearn.ensemble import IsolationForest

class AnomalyDetector:

    def __init__(self):
        self.model = IsolationForest(
            n_estimators=150,
            contamination=0.002,
            random_state=42,
            n_jobs=-1
        )

    def train(self, X):
        self.model.fit(X)


    def score(self, X):
        s = -self.model.decision_function(X)
        return (s - s.min()) / (s.max() - s.min() + 1e-6)

    def predict(self, X, threshold=0.65):
        return (self.score(X) > threshold).astype(int)