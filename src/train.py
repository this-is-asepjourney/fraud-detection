"""
Train Logistic Regression, Random Forest, XGBoost on credit card fraud data.
Compare with Precision, Recall, F1-score, ROC-AUC. Save best model + scaler with joblib.
"""
import argparse
import os
from datetime import datetime
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from src.data_loader import load_data, get_feature_target, preprocess
from src.evaluate import evaluate, print_evaluation

DEFAULT_MODEL_DIR = "models"
DEFAULT_DATA_PATH = os.environ.get("FRAUD_DATA_PATH", "data/creditcard.csv")


def get_models(balance_strategy: str):
    """Build models. Use class_weight='balanced' when not using SMOTE/undersample."""
    use_weights = balance_strategy in ("class_weight", "none")
    weight = "balanced" if use_weights else None

    return {
        "Logistic Regression": LogisticRegression(
            class_weight=weight, max_iter=1000, random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            class_weight=weight, n_estimators=100, random_state=42
        ),
        "XGBoost": XGBClassifier(
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=42,
        ),
    }


def main(
    data_path: str = DEFAULT_DATA_PATH,
    model_dir: str = DEFAULT_MODEL_DIR,
    balance: str = "smote",
    test_size: float = 0.2,
):
    os.makedirs(model_dir, exist_ok=True)

    print("Loading data...")
    df = load_data(data_path)
    X, y, feature_cols = get_feature_target(df)
    n_pos = int(np.sum(y))
    n_neg = int(len(y) - n_pos)
    print(f"Total: {len(y)}, Fraud: {n_pos}, Normal: {n_neg} (imbalanced)")

    print("Preprocessing (scale + split + balance)...")
    X_train, X_test, y_train, y_test, scaler = preprocess(
        X, y, test_size=test_size, balance=balance
    )

    # Scale pos weight for XGBoost
    scale_pos = n_neg / max(n_pos, 1)

    models = get_models(balance)
    models["XGBoost"].set_params(scale_pos_weight=scale_pos)

    best_f1 = -1.0
    best_name = None
    best_model = None

    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
        metrics = evaluate(y_test, y_pred, y_prob)
        print_evaluation(metrics, name)
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_name = name
            best_model = model

    print(f"\n>>> Best model by F1: {best_name} (F1={best_f1:.4f})")

    # Final metrics for best model (for /model-info)
    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]
    best_metrics = evaluate(y_test, y_pred, y_prob)

    # Save best model + scaler + meta (feature names, trained_at, metrics)
    model_path = os.path.join(model_dir, "model.pkl")
    scaler_path = os.path.join(model_dir, "scaler.pkl")
    meta_path = os.path.join(model_dir, "meta.pkl")
    joblib.dump(best_model, model_path)
    joblib.dump(scaler, scaler_path)
    def _to_serializable(v):
        if hasattr(v, "item"):
            return float(v)
        return v

    meta = {
        "feature_names": feature_cols,
        "trained_at": datetime.utcnow().isoformat() + "Z",
        "best_model_name": best_name,
        "metrics": {
            k: _to_serializable(v)
            for k, v in best_metrics.items()
            if k != "confusion_matrix"
        },
    }
    joblib.dump(meta, meta_path)
    print(f"Saved: {model_path}, {scaler_path}, {meta_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DEFAULT_DATA_PATH, help="Path to creditcard.csv")
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR, help="Directory to save model")
    parser.add_argument(
        "--balance",
        choices=["smote", "class_weight", "undersample", "none"],
        default="smote",
        help="Imbalance handling",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args()
    main(data_path=args.data, model_dir=args.model_dir, balance=args.balance, test_size=args.test_size)
