"""Supervised fraud classification models and evaluation for PharmaGuard AI."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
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
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from anomaly_detection import evaluate_anomaly_detector, train_isolation_forest
from preprocessing import build_preprocessor, prepare_stratified_split, validate_pharmacy_dataframe


SEED = 42


def build_supervised_pipelines(seed: int = SEED) -> Dict[str, Pipeline]:
    """Create baseline and balanced supervised classification pipelines."""
    return {
        "Baseline (Majority Class)": Pipeline([
            ("prep", build_preprocessor()),
            ("model", DummyClassifier(strategy="most_frequent")),
        ]),
        "Logistic Regression": Pipeline([
            ("prep", build_preprocessor()),
            ("model", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)),
        ]),
        "Decision Tree": Pipeline([
            ("prep", build_preprocessor()),
            ("model", DecisionTreeClassifier(
                class_weight="balanced", max_depth=9, min_samples_leaf=8, random_state=seed
            )),
        ]),
        "Random Forest": Pipeline([
            ("prep", build_preprocessor()),
            ("model", RandomForestClassifier(
                n_estimators=200,
                max_depth=14,
                min_samples_leaf=4,
                class_weight="balanced_subsample",
                random_state=seed,
                n_jobs=-1,
            )),
        ]),
    }


def evaluate_classifier(name: str, pipe: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, object]:
    """Evaluate a fitted classifier pipeline using imbalanced-data metrics."""
    y_pred = pipe.predict(X_test)
    scores = pipe.predict_proba(X_test)[:, 1]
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


def extract_feature_importance(rf_pipeline: Pipeline) -> pd.DataFrame:
    """Extract sorted feature importances from the fitted Random Forest pipeline."""
    names = rf_pipeline.named_steps["prep"].named_steps["columns"].get_feature_names_out()
    importances = rf_pipeline.named_steps["model"].feature_importances_
    df_imp = pd.DataFrame({
        "Feature": [n.replace("num__", "").replace("bool__", "").replace("cat__", "") for n in names],
        "Importance": np.round(importances, 5),
    })
    return df_imp.sort_values("Importance", ascending=False).reset_index(drop=True)


def train_and_save_all_models(
    data_path: Path,
    models_dir: Path,
    seed: int = SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Train all supervised classifiers and Isolation Forest, evaluate, and save artifacts."""
    df = pd.read_csv(data_path)
    validate_pharmacy_dataframe(df)

    X_train, X_test, y_train, y_test = prepare_stratified_split(df, test_size=0.20, random_state=seed)
    models_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, object]] = []
    fitted_supervised: Dict[str, Pipeline] = {}
    for name, pipe in build_supervised_pipelines(seed=seed).items():
        pipe.fit(X_train, y_train)
        fitted_supervised[name] = pipe
        rows.append(evaluate_classifier(name, pipe, X_test, y_test))

    iso_pipe = train_isolation_forest(X_train, contamination=float(y_train.mean()), seed=seed)
    rows.append(evaluate_anomaly_detector("Isolation Forest", iso_pipe, X_test, y_test))

    save_names = {
        "Logistic Regression": "logistic_regression.joblib",
        "Decision Tree": "decision_tree.joblib",
        "Random Forest": "random_forest.joblib",
    }
    for model_name, filename in save_names.items():
        joblib.dump(fitted_supervised[model_name], models_dir / filename)
    joblib.dump(iso_pipe, models_dir / "isolation_forest.joblib")

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(models_dir / "evaluation_metrics.csv", index=False)

    importance_df = extract_feature_importance(fitted_supervised["Random Forest"])
    importance_df.to_csv(models_dir / "feature_importance.csv", index=False)

    return metrics_df, importance_df
