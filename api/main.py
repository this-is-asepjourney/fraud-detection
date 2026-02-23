"""
FastAPI REST API: POST /predict for credit card fraud detection.
Includes: logging, rate limiting, optional API key auth, model-info, prediction logging.
"""
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager
import numpy as np
from fastapi import FastAPI, HTTPException, Depends, Request
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

# Project root on path for src
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.predict import load_artifacts, predict, predict_proba

from api.config import MODEL_DIR, API_KEY, RATE_LIMIT
from api.logging_config import API_LOG
from api.prediction_logger import log_predictions

# Rate limiting
try:
    from slowapi import Limiter, _rate_limit_exceeded_handler
    from slowapi.util import get_remote_address
    from slowapi.errors import RateLimitExceeded
    limiter = Limiter(key_func=get_remote_address)
    HAS_SLOWAPI = True
except ImportError:
    limiter = None
    HAS_SLOWAPI = False

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, scaler, meta
    try:
        model, scaler, meta = load_artifacts(MODEL_DIR)
        API_LOG.info("Model loaded from %s", MODEL_DIR)
    except Exception as e:
        API_LOG.exception("Failed to load model from %s", MODEL_DIR)
        raise RuntimeError(f"Failed to load model from {MODEL_DIR}: {e}") from e
    yield
    # shutdown: nothing to clean up


app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="Predict fraud from transaction features (V1..V28, Time, Amount).",
    version="1.0.0",
    lifespan=lifespan,
)
if HAS_SLOWAPI:
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

model, scaler, meta = None, None, None

# Optional API key
API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)

def require_api_key(api_key: str = Depends(API_KEY_HEADER)):
    if API_KEY is None:
        return
    if not api_key or api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
    return api_key


class TransactionRequest(BaseModel):
    """One or more transactions. Features must match training order (Time, V1..V28, Amount)."""
    features: list[list[float]] = Field(
        ...,
        description="List of feature vectors. Each vector: [Time, V1, V2, ..., V28, Amount]",
        min_length=1,
    )


class PredictionResponse(BaseModel):
    predictions: list[int] = Field(..., description="0 = normal, 1 = fraud")
    probabilities: list[float] | None = Field(None, description="Probability of fraud (class 1)")


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.get("/model-info")
def model_info():
    """Return model metadata (version, trained_at, feature count) for monitoring."""
    if meta is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    info = {
        "feature_names": meta.get("feature_names", []),
        "n_features": len(meta.get("feature_names", [])),
        "trained_at": meta.get("trained_at"),
        "metrics": meta.get("metrics"),
    }
    return info


def _predict_impl(req: TransactionRequest):
    global model, scaler, meta
    feature_names = meta["feature_names"]
    expected_dim = len(feature_names)

    X = np.array(req.features, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    if X.shape[1] != expected_dim:
        raise HTTPException(
            status_code=400,
            detail=f"Expected {expected_dim} features (order: {feature_names}), got {X.shape[1]}",
        )

    preds = predict(model, scaler, meta, X)
    probs = predict_proba(model, scaler, meta, X)
    return PredictionResponse(
        predictions=preds.tolist(),
        probabilities=probs.tolist(),
    ), len(preds), preds.tolist(), probs.tolist()


def predict_endpoint(
    request: Request,
    req: TransactionRequest,
    _auth=Depends(require_api_key),
):
    """Predict fraud (1) or normal (0) for each transaction. Rate-limited and optionally API-key protected."""
    request_id = str(uuid.uuid4())[:8]
    start = time.perf_counter()
    try:
        resp, n, preds, probs = _predict_impl(req)
        latency_ms = (time.perf_counter() - start) * 1000
        API_LOG.info(
            "request_id=%s path=/predict n_samples=%s n_fraud=%s latency_ms=%.2f",
            request_id, n, sum(preds), latency_ms,
        )
        log_predictions(n_samples=n, predictions=preds, probabilities=probs, latency_ms=latency_ms)
        return resp
    except HTTPException:
        raise
    except Exception as e:
        API_LOG.exception("request_id=%s /predict error=%s", request_id, e)
        raise HTTPException(status_code=500, detail="Prediction failed") from e


if HAS_SLOWAPI:
    app.add_api_route(
        "/predict",
        limiter.limit(RATE_LIMIT)(predict_endpoint),
        methods=["POST"],
        response_model=PredictionResponse,
    )
else:
    app.add_api_route(
        "/predict",
        predict_endpoint,
        methods=["POST"],
        response_model=PredictionResponse,
    )
