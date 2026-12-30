"""Scikit-learn preprocessing pipeline and leak-free splits for PharmaGuard AI."""

from __future__ import annotations

from typing import Tuple
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from feature_engineering import (
    BOOLEAN_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    add_behavioral_history_features,
    engineer_features,
)


TARGET_COL = "fraud_label"


def validate_pharmacy_dataframe(df: pd.DataFrame) -> None:
    """Run integrity assertions on the pharmacy transaction dataset."""
    assert not df.empty, "Dataset must not be empty."
    assert df.isna().sum().sum() == 0, "Unexpected missing values found."
    assert df["transaction_id"].nunique() == len(df), "Duplicate transaction_id values found."
    assert (df["quantity"] >= 1).all(), "Invalid quantity < 1 found."
    assert (df["unit_price"] > 0).all(), "Non-positive unit_price found."
    assert (df["total_amount"] > 0).all(), "Non-positive total_amount found."
    assert set(df[TARGET_COL].unique()).issubset({0, 1}), "Invalid fraud_label values."


def prepare_stratified_split(
    df: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Compute causal history features and perform a stratified 80/20 train/test split."""
    enriched = add_behavioral_history_features(df)
    X = enriched.drop(columns=[TARGET_COL])
    y = enriched[TARGET_COL].astype(int)
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)


def build_preprocessor() -> Pipeline:
    """Build a scikit-learn Pipeline with FunctionTransformer and ColumnTransformer."""
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    boolean_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    col_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("bool", boolean_pipeline, BOOLEAN_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    return Pipeline([
        ("features", FunctionTransformer(engineer_features, validate=False)),
        ("columns", col_transformer),
    ])
