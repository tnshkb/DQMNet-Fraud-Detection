import joblib

class FraudPredictor:
    def __init__(self, model_path):
        self.model = joblib.load(model_path)

        # 🔥 store training feature names
        self.feature_names = self.model.feature_names_in_

    def predict_proba(self, X):
        # 🔥 align input to model features
        for col in self.feature_names:
            if col not in X.columns:
                X[col] = 0

        X = X[self.feature_names]

        return self.model.predict_proba(X)[:, 1]