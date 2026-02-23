"""
Integration tests for FastAPI: /health, /model-info, /predict.
"""
import pytest


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True


def test_model_info(client):
    r = client.get("/model-info")
    assert r.status_code == 200
    data = r.json()
    assert "feature_names" in data
    assert data["n_features"] == 30
    assert "trained_at" in data


def test_predict_single(client, sample_features):
    r = client.post("/predict", json={"features": [sample_features]})
    assert r.status_code == 200
    data = r.json()
    assert "predictions" in data
    assert "probabilities" in data
    assert len(data["predictions"]) == 1
    assert len(data["probabilities"]) == 1
    assert data["predictions"][0] in (0, 1)
    assert 0 <= data["probabilities"][0] <= 1


def test_predict_batch(client, sample_features):
    r = client.post("/predict", json={"features": [sample_features, sample_features]})
    assert r.status_code == 200
    data = r.json()
    assert len(data["predictions"]) == 2
    assert len(data["probabilities"]) == 2


def test_predict_bad_dim(client):
    # 5 features instead of 30
    r = client.post("/predict", json={"features": [[1.0] * 5]})
    assert r.status_code == 400
