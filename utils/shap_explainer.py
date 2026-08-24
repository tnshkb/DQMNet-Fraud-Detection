import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
import joblib
import warnings
warnings.filterwarnings("ignore")


class FraudExplainer:

    def __init__(self):
        self.explainer = None
        self.rf_model = None
        self.fitted = False

    def fit(self, rf_model, X_background):
        self.rf_model = rf_model
        self.explainer = shap.TreeExplainer(rf_model)
        self.fitted = True
        print("SHAP explainer fitted!")
        return self

    def _get_shap_values(self, X):
        sv = self.explainer.shap_values(X)
        sv = np.array(sv)
        # Handle shape (n_samples, n_features, 2)
        if sv.ndim == 3:
            sv = sv[:, :, 1]
        # Handle list [class0, class1]
        elif isinstance(sv, list):
            sv = np.array(sv[1])
        return sv

    def explain_transaction(self, transaction,
                            feature_names=None):
        if not self.fitted:
            raise RuntimeError("Call fit() first.")
        if isinstance(transaction, pd.Series):
            X = transaction.values.reshape(1, -1)
            if feature_names is None:
                feature_names = list(transaction.index)
        else:
            X = np.array(transaction).reshape(1, -1)

        sv_matrix = self._get_shap_values(X)
        sv = sv_matrix[0]

        abs_sv  = np.abs(sv)
        sorted_idx = np.argsort(abs_sv)[::-1][:10]

        top_features = []
        for idx in sorted_idx:
            idx = int(idx)
            fname = (feature_names[idx]
                     if feature_names
                     else f"Feature_{idx}")
            top_features.append({
                "feature":    fname,
                "shap_value": round(float(sv[idx]), 4),
                "direction":  (
                    "increases fraud risk"
                    if sv[idx] > 0
                    else "decreases fraud risk")
            })

        base = self.explainer.expected_value
        if isinstance(base, (list, np.ndarray)):
            base = float(np.array(base).flatten()[1])
        else:
            base = float(base)

        return {
            "shap_values":  sv,
            "top_features": top_features,
            "base_value":   base
        }

    def explain_batch(self, X, feature_names=None):
        if not self.fitted:
            raise RuntimeError("Call fit() first.")
        return self._get_shap_values(X)

    def plot_summary(self, X,
                     feature_names=None,
                     max_display=15,
                     save_path=None):
        if not self.fitted:
            raise RuntimeError("Call fit() first.")
        sv = self.explain_batch(X, feature_names)
        plt.figure(figsize=(10, 8))
        shap.summary_plot(
            sv, X,
            feature_names=feature_names,
            max_display=max_display,
            show=False)
        plt.title(
            "SHAP Feature Importance"
            " - DQMNet Fraud Detection",
            fontsize=13, pad=15)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150,
                        bbox_inches="tight")
            print(f"Saved to {save_path}")
        else:
            plt.show()

    def plot_waterfall(self, transaction,
                       feature_names=None,
                       save_path=None):
        if not self.fitted:
            raise RuntimeError("Call fit() first.")
        exp = self.explain_transaction(
            transaction, feature_names)
        sv  = exp["shap_values"]
        abs_sv = np.abs(sv)
        sorted_idx = list(
            np.argsort(abs_sv)[::-1][:10])
        top_sv = [float(sv[int(i)])
                  for i in sorted_idx]
        top_fn = ([feature_names[int(i)]
                   for i in sorted_idx]
                  if feature_names
                  else [f"F{int(i)}"
                        for i in sorted_idx])
        colors = ["#e74c3c" if v > 0
                  else "#2ecc71" for v in top_sv]
        plt.figure(figsize=(10, 6))
        plt.barh(range(len(top_sv)),
                 top_sv[::-1],
                 color=colors[::-1])
        plt.yticks(range(len(top_sv)),
                   top_fn[::-1])
        plt.xlabel(
            "SHAP Value"
            " (Impact on Fraud Probability)")
        plt.title(
            "Transaction Explanation"
            " - Top 10 Features")
        plt.axvline(x=0, color="black",
                    linewidth=0.8)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150,
                        bbox_inches="tight")
            print(f"Saved to {save_path}")
        else:
            plt.show()

    def save(self, path):
        joblib.dump(self, path)
        print(f"Saved to {path}")

    @staticmethod
    def load(path):
        return joblib.load(path)
