"""
API configuration from environment variables.
"""
import os
from typing import Optional

# Model
MODEL_DIR: str = os.environ.get("FRAUD_MODEL_DIR", "models")

# Auth: if set, POST /predict requires X-API-Key header
API_KEY: Optional[str] = os.environ.get("FRAUD_API_KEY", "").strip() or None

# Rate limit: e.g. "100/minute" for slowapi
RATE_LIMIT: str = os.environ.get("FRAUD_RATE_LIMIT", "60/minute")

# Logging
LOG_LEVEL: str = os.environ.get("LOG_LEVEL", "INFO").upper()
PREDICTION_LOG_DIR: Optional[str] = (
    os.environ.get("FRAUD_PREDICTION_LOG_DIR", "logs").strip() or None
)
