"""
Unit tests for data_loader: get_feature_target, preprocess.
"""
import numpy as np
import pandas as pd
import pytest

from src.data_loader import get_feature_target, preprocess


def test_get_feature_target():
    df = pd.DataFrame({"Time": [0], "V1": [1.0], "Amount": [10.0], "Class": [0]})
    X, y, names = get_feature_target(df)
    assert X.shape == (1, 3)
    assert list(names) == ["Time", "V1", "Amount"]
    assert y.shape == (1,)
    assert y[0] == 0


def test_preprocess_shape_and_split():
    np.random.seed(42)
    X = np.random.randn(100, 5)
    y = (np.random.rand(100) > 0.9).astype(int)
    y[0] = y[1] = 1  # ensure at least 2 positives for stratify
    X_train, X_test, y_train, y_test, scaler = preprocess(
        X, y, test_size=0.2, balance="none"
    )
    assert len(X_train) == 80
    assert len(X_test) == 20
    assert scaler is not None


def test_preprocess_smote_balances():
    # SMOTE needs at least k_neighbors (default 5) in minority class in train
    np.random.seed(42)
    X = np.random.randn(200, 5)
    y = np.zeros(200, dtype=int)
    y[:10] = 1  # 10 positives so after split train has enough for SMOTE
    X_train, X_test, y_train, y_test, scaler = preprocess(
        X, y, test_size=0.2, balance="smote"
    )
    assert np.sum(y_train) >= 8
    assert X_train.shape[0] == y_train.shape[0]
