"""
Data loading and preprocessing for Credit Card Fraud Detection.
Handles: load CSV, scaling, train-test split, imbalance (SMOTE / class weight / undersampling).
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline

# Default path: project root or env
DEFAULT_DATA_PATH = os.environ.get("FRAUD_DATA_PATH", "data/creditcard.csv")


def load_data(path: str = None) -> pd.DataFrame:
    """Load credit card fraud CSV. Expects columns: Time, V1..V28, Amount, Class."""
    path = path or DEFAULT_DATA_PATH
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Data not found at {path}. "
            "Download from Kaggle: Credit Card Fraud Detection, save as data/creditcard.csv"
        )
    return pd.read_csv(path)


def get_feature_target(df: pd.DataFrame):
    """Return X (all features except Class) and y (Class)."""
    feature_cols = [c for c in df.columns if c != "Class"]
    X = df[feature_cols].values
    y = df["Class"].values
    return X, y, feature_cols


def preprocess(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 42,
    scale: bool = True,
    balance: str = "smote",  # "smote" | "class_weight" | "undersample" | "none"
):
    """
    Scale features, split train/test, optionally balance training set.
    Returns: X_train, X_test, y_train, y_test, scaler (or None).
    """
    if scale:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
    else:
        scaler = None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    if balance == "smote":
        smote = SMOTE(random_state=random_state, k_neighbors=5)
        X_train, y_train = smote.fit_resample(X_train, y_train)
    elif balance == "undersample":
        rus = RandomUnderSampler(random_state=random_state)
        X_train, y_train = rus.fit_resample(X_train, y_train)
    # "class_weight" is handled in the model (e.g. class_weight='balanced')
    # "none": no resampling

    return X_train, X_test, y_train, y_test, scaler
