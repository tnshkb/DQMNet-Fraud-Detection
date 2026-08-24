import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
import joblib

from validation.data_validation import TransactionValidator
from validation.corruption_generator import CorruptionGenerator, CORRUPTION_LEVELS


class QualityModel:

    def __init__(self, random_state=42):
        self.random_state = random_state
        self.validator = TransactionValidator()
        self.corruptor = CorruptionGenerator(random_state=random_state)
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=6,
            random_state=random_state
        )
        self.fitted = False

    def build_training_data(self, X_clean):
        self.validator.fit(X_clean)
        q_clean = self.validator.transform(X_clean)
        y_clean = np.ones(len(q_clean))
        q_list = []
        for rho in CORRUPTION_LEVELS:
            X_c = self.corruptor.generate_corrupted_dataset(X_clean, rho)
            q_list.append(self.validator.transform(X_c))
        q_corrupt = np.vstack(q_list)
        y_corrupt = np.zeros(len(q_corrupt))
        return np.vstack([q_clean, q_corrupt]), np.concatenate([y_clean, y_corrupt])

    def fit(self, X_clean):
        print("Building training data...")
        X_tr, y_tr = self.build_training_data(X_clean)
        print("Training on {} samples...".format(len(X_tr)))
        self.model.fit(X_tr, y_tr)
        self.fitted = True
        scores = cross_val_score(self.model, X_tr, y_tr, cv=3, scoring='f1')
        print("CV F1: {:.4f}".format(scores.mean()))
        return self

    def predict_quality(self, X):
        if not self.fitted:
            raise RuntimeError("Call fit() first.")
        return self.model.predict_proba(self.validator.transform(X))[:, 1]

    def save(self, path):
        joblib.dump(self, path)
        print("Saved to {}".format(path))

    @staticmethod
    def load(path):
        return joblib.load(path)
