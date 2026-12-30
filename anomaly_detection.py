"""Unsupervised Isolation Forest anomaly detection module for PharmaGuard AI."""

from __future__ import annotations

from typing import Dict, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from preprocessing import build_preprocessor


def train_isolation_forest(
    X_train: pd.DataFrame,
    contamination: float = 0.022,
    seed: int = 42,
) -> Pipeline:
    """Fit an unsupervised Isolation Forest pipeline strictly on training features."""
    pipe = Pipeline([
        ("prep", build_preprocessor()),
        ("model", IsolationForest(
            n_estimators=200,
            contamination=float(np.clip(contamination, 0.005, 0.25)),
            random_state=seed,
            n_jobs=-1,
        )),
    ])
    pipe.fit(X_train)
    return pipe


def compute_anomaly_scores(iso_pipe: Pipeline, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Return normalized [0, 1] anomaly scores (higher = more anomalous) and binary flags."""
    raw_neg = -iso_pipe.decision_function(X)
    # Smooth logistic transform centered around 0 decision boundary
    norm_scores = 1.0 / (1.0 + np.exp(-5.0 * raw_neg))
    flags = (iso_pipe.predict(X) == -1).astype(int)
    return np.round(norm_scores, 6), flags


def evaluate_anomaly_detector(
    name: str,
    iso_pipe: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Dict[str, object]:
    """Evaluate Isolation Forest predictions and continuous anomaly scores on held-out test data."""
    scores, y_pred = compute_anomaly_scores(iso_pipe, X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    return {
        "Model": name,
        "Precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "F1-Score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "PR-AUC": round(float(average_precision_score(y_test, scores)), 4),
        "ROC-AUC": round(float(roc_auc_score(y_test, scores)), 4),
        "Accuracy (Addtl.)": round(float(accuracy_score(y_test, y_pred)), 4),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }
