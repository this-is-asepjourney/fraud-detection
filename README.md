# Credit Card Fraud Detection

**Built an end-to-end Credit Card Fraud Detection system handling highly imbalanced data, deployed as a REST API using FastAPI and Docker.**

## Overview

- **Dataset**: 284,807 transactions, 492 frauds — severe class imbalance.
- **Pipeline**: Data preprocessing (scaling, train-test split), imbalance handling (SMOTE / class weight / undersampling), model training (Logistic Regression, Random Forest, XGBoost), evaluation (Precision, Recall, F1-score, ROC-AUC), model persistence with joblib, REST API with FastAPI, Dockerized deployment.

## Project structure

```
fraud-detection/
├── data/
│   └── creditcard.csv          # Kaggle Credit Card Fraud Detection dataset
├── models/
│   ├── model.pkl                # Best model (joblib)
│   ├── scaler.pkl               # StandardScaler
│   └── meta.pkl                 # Feature names, trained_at, metrics
├── src/
│   ├── data_loader.py           # Load + preprocess (scale, split, SMOTE/balance)
│   ├── train.py                 # Train LR, RF, XGBoost; compare & save best
│   ├── evaluate.py              # Precision, Recall, F1, ROC-AUC
│   └── predict.py               # Load model & predict
├── api/
│   ├── main.py                  # FastAPI: /health, /model-info, POST /predict
│   ├── config.py                # Env config (API key, rate limit, log dir)
│   ├── logging_config.py       # Structured logging
│   └── prediction_logger.py     # JSONL prediction log for monitoring
├── tests/
│   ├── conftest.py              # Fixtures (fake model for API tests)
│   ├── test_api.py              # Integration tests
│   ├── test_data_loader.py      # Unit tests
│   └── test_evaluate.py         # Unit tests
├── requirements.txt
├── Dockerfile
├── .env.example                 # Optional env vars
└── README.md
```

## Setup

1. **Data**: Download [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) from Kaggle and place `creditcard.csv` in `data/`.

2. **Environment**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Train** (from project root):
   ```bash
   python -m src.train --data data/creditcard.csv --model-dir models --balance smote
   ```
   Options for `--balance`: `smote` (default), `class_weight`, `undersample`, `none`.

4. **Run API locally**:
   ```bash
   uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
   ```

5. **Docker**:
   ```bash
   docker build -t fraud-api .
   docker run -p 8000:8000 fraud-api
   ```

6. **Tests**:
   ```bash
   pytest tests/ -v
   ```

**Optional env** (see `.env.example`): `FRAUD_API_KEY` (require X-API-Key on /predict), `FRAUD_RATE_LIMIT` (e.g. 60/minute), `LOG_LEVEL`, `FRAUD_PREDICTION_LOG_DIR` (JSONL log path).

## API

- **GET /health** — Health check.
- **GET /model-info** — Model metadata (trained_at, n_features, metrics) for monitoring.
- **POST /predict** — Body: `{"features": [[time, v1, v2, ..., v28, amount], ...]}`  
  Returns: `{"predictions": [0|1, ...], "probabilities": [0.0..1.0, ...]}` (0 = normal, 1 = fraud).  
  Rate-limited (default 60/min). If `FRAUD_API_KEY` is set, send header `X-API-Key: <key>`.

Example:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [[0, -1.36, -0.07, 0.2, ..., 10.0]]}'
```

## Tech stack

- **ML**: scikit-learn, imbalanced-learn (SMOTE), XGBoost, joblib
- **API**: FastAPI, Pydantic, Uvicorn, SlowAPI (rate limit), optional API key auth
- **Ops**: Structured logging, prediction JSONL log, model-info endpoint
- **Tests**: pytest (unit + API integration)
- **Deploy**: Docker

## Why this project

- Real-world financial problem (fraud detection).
- Industry-relevant pipeline: imbalanced data, multiple models, metrics suited for fraud (Recall, F1, ROC-AUC), REST API, containerized deployment — suitable for CV and interviews.
