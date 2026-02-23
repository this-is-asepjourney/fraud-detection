"""
Unit tests for evaluate: precision, recall, f1, roc_auc.
"""
import numpy as np
import pytest

from src.evaluate import evaluate


def test_evaluate_basic():
    y_true = np.array([1, 0, 1, 0])
    y_pred = np.array([1, 0, 0, 0])
    y_prob = np.array([0.9, 0.1, 0.4, 0.2])
    m = evaluate(y_true, y_pred, y_prob)
    assert "precision" in m
    assert "recall" in m
    assert "f1" in m
    assert m["roc_auc"] is not None
    assert m["confusion_matrix"] is not None


def test_evaluate_no_positive_pred():
    y_true = np.array([1, 0])
    y_pred = np.array([0, 0])
    m = evaluate(y_true, y_pred, None)
    assert m["precision"] == 0.0
    assert m["f1"] == 0.0
