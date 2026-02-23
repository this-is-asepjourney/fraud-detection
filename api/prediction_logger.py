"""
Append prediction events to a JSONL file for monitoring and drift analysis.
"""
import json
import os
from datetime import datetime
from typing import Any, Optional

from api.config import PREDICTION_LOG_DIR
from api.logging_config import API_LOG

def log_predictions(
    n_samples: int,
    predictions: list[int],
    probabilities: Optional[list[float]] = None,
    latency_ms: Optional[float] = None,
) -> None:
    """Append one log line per request (no raw features to keep logs small)."""
    if not PREDICTION_LOG_DIR:
        return
    try:
        os.makedirs(PREDICTION_LOG_DIR, exist_ok=True)
        path = os.path.join(PREDICTION_LOG_DIR, "predictions.jsonl")
        event: dict[str, Any] = {
            "ts": datetime.utcnow().isoformat() + "Z",
            "n_samples": n_samples,
            "n_fraud": sum(predictions),
            "predictions": predictions,
            "latency_ms": round(latency_ms, 2) if latency_ms is not None else None,
        }
        if probabilities is not None:
            event["probabilities"] = [round(p, 4) for p in probabilities]
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")
    except Exception as e:
        API_LOG.warning("Prediction log write failed: %s", e)
