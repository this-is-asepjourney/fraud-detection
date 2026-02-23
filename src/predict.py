"""
Load saved model + scaler and run prediction (for API or CLI).
"""
import os
import joblib
import numpy as np

DEFAULT_MODEL_DIR = os.environ.get("FRAUD_MODEL_DIR", "models")


def load_artifacts(model_dir: str = None):
    """Load model.pkl, scaler.pkl, meta.pkl from model_dir."""
    model_dir = model_dir or DEFAULT_MODEL_DIR
    model = joblib.load(os.path.join(model_dir, "model.pkl"))
    scaler = joblib.load(os.path.join(model_dir, "scaler.pkl"))
    meta = joblib.load(os.path.join(model_dir, "meta.pkl"))
    return model, scaler, meta


def predict(model, scaler, meta, features: np.ndarray) -> np.ndarray:
    """Predict fraud (1) or not (0). features: shape (n_samples, n_features) in same order as training."""
    if scaler is not None:
        features = scaler.transform(features)
    return model.predict(features)


def predict_proba(model, scaler, meta, features: np.ndarray) -> np.ndarray:
    """Predict probability of fraud (class 1)."""
    if scaler is not None:
        features = scaler.transform(features)
    return model.predict_proba(features)[:, 1]
