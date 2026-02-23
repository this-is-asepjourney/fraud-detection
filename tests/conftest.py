"""
Pytest fixtures: fake model/scaler/meta for API tests (no real model file needed).
"""
import os
import sys
from unittest.mock import patch
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# Project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 30 features like credit card dataset (Time, V1..V28, Amount)
N_FEATURES = 30
FEATURE_NAMES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


def _make_fake_artifacts():
    np.random.seed(42)
    X = np.random.randn(100, N_FEATURES).astype(np.float64)
    y = (np.random.rand(100) > 0.98).astype(int)  # few positives
    if np.sum(y) < 2:
        y[0] = y[1] = 1
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    model = LogisticRegression(random_state=42, max_iter=200)
    model.fit(Xs, y)
    meta = {
        "feature_names": FEATURE_NAMES,
        "trained_at": "2025-01-01T00:00:00Z",
        "metrics": {"precision": 0.5, "recall": 0.5, "f1": 0.5, "roc_auc": 0.8},
    }
    return model, scaler, meta


_fake_model, _fake_scaler, _fake_meta = _make_fake_artifacts()


def fake_load_artifacts(model_dir=None):
    return _fake_model, _fake_scaler, _fake_meta


@pytest.fixture
def client():
    """FastAPI TestClient with patched load_artifacts (no real model files)."""
    from fastapi.testclient import TestClient
    from api.main import app
    with patch("api.main.load_artifacts", side_effect=fake_load_artifacts):
        with TestClient(app) as c:
            yield c


@pytest.fixture
def sample_features():
    """One valid 30-dim feature vector."""
    return list(np.random.randn(N_FEATURES).astype(float))
