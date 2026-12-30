"""Isolated public benchmark experiment (OpenML ID 42477, CC0 License).

Citation: Yeh, I. C., & Lien, C. H. (2009). The comparisons of data mining
techniques for the predictive accuracy of probability of default of credit card
clients. Expert Systems with Applications, 36(2), 2473-2480.
Source: OpenML ID 42477 (default-of-credit-card-clients), Licence: CC0.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


BENCHMARK_INFO = {
    "dataset_name": "Default of Credit Card Clients (OpenML ID 42477)",
    "license": "CC0 (Public Domain)",
    "citation": "Yeh & Lien (2009), Expert Systems with Applications; UCI / OpenML ID 42477",
}


def run_benchmark_experiment(
    benchmark_csv: Path,
    out_metrics_csv: Path,
    seed: int = 42,
) -> pd.DataFrame:
    """Run leak-free preprocessing, modeling, and evaluation on the public benchmark CSV."""
    df = pd.read_csv(benchmark_csv)
    target_col = "y"
    X = df.drop(columns=[target_col])
    y = df[target_col].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=seed
    )

    num_cols = X.columns.tolist()
    preprocessor = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols)
    ])

    models = {
        "Baseline (Majority Class)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed),
        "Decision Tree": DecisionTreeClassifier(class_weight="balanced", max_depth=8, min_samples_leaf=20, random_state=seed),
        "Random Forest": RandomForestClassifier(
            n_estimators=150, max_depth=12, min_samples_leaf=10, class_weight="balanced_subsample", random_state=seed, n_jobs=-1
        ),
    }

    rows: List[Dict[str, object]] = []
    for name, est in models.items():
        pipe = Pipeline([("prep", preprocessor), ("model", est)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        scores = pipe.predict_proba(X_test)[:, 1]
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        rows.append({
            "Model": name,
            "Precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "Recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "F1-Score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "PR-AUC": round(float(average_precision_score(y_test, scores)), 4),
            "ROC-AUC": round(float(roc_auc_score(y_test, scores)), 4),
            "Accuracy (Addtl.)": round(float(accuracy_score(y_test, y_pred)), 4),
            "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        })

    iso_pipe = Pipeline([
        ("prep", preprocessor),
        ("model", IsolationForest(n_estimators=150, contamination=float(y_train.mean()), random_state=seed, n_jobs=-1)),
    ])
    iso_pipe.fit(X_train)
    iso_pred = (iso_pipe.predict(X_test) == -1).astype(int)
    iso_scores = 1.0 / (1.0 + np.exp(5.0 * iso_pipe.decision_function(X_test)))
    tn, fp, fn, tp = confusion_matrix(y_test, iso_pred).ravel()
    rows.append({
        "Model": "Isolation Forest",
        "Precision": round(float(precision_score(y_test, iso_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_test, iso_pred, zero_division=0)), 4),
        "F1-Score": round(float(f1_score(y_test, iso_pred, zero_division=0)), 4),
        "PR-AUC": round(float(average_precision_score(y_test, iso_scores)), 4),
        "ROC-AUC": round(float(roc_auc_score(y_test, iso_scores)), 4),
        "Accuracy (Addtl.)": round(float(accuracy_score(y_test, iso_pred)), 4),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    })

    out_df = pd.DataFrame(rows)
    out_metrics_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_metrics_csv, index=False)
    return out_df
