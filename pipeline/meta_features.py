import numpy as np

def build_meta_features(rf, iso, validator, X):

    rf_probs = rf.predict_proba(X)[:, 1]

    if_scores = -iso.decision_function(X)
    if_scores = (if_scores - if_scores.min()) / (if_scores.max() - if_scores.min() + 1e-6)

    confidence = np.abs(rf_probs - 0.5) * 2
    quality = validator.dataset_score()

    return np.column_stack((

        rf_probs,
        if_scores,
        confidence,

        rf_probs * if_scores,
        rf_probs * confidence,

        rf_probs**2,

        # 🔥 NEW (critical)
        (rf_probs > 0.4).astype(int),
        (rf_probs > 0.6).astype(int),
        (rf_probs < 0.3).astype(int),

        (if_scores > 0.45).astype(int),

        rf_probs * quality,
        np.abs(rf_probs - if_scores)
    ))