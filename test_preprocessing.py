"""Unit tests for leak-free preprocessing, feature engineering, and stratification."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from preprocessing import (  # noqa: E402
    build_preprocessor,
    prepare_stratified_split,
    validate_pharmacy_dataframe,
)


def test_stratified_split_and_zero_leakage() -> None:
    """Verify 80/20 stratification, zero NaNs, and train-only StandardScaler fit."""
    df = pd.read_csv(PROJECT_ROOT / "data" / "pharmacy_transactions.csv")
    validate_pharmacy_dataframe(df)

    X_train, X_test, y_train, y_test = prepare_stratified_split(df, test_size=0.20, random_state=42)
    assert len(X_train) == 20000
    assert len(X_test) == 5000
    assert abs(y_train.mean() - y_test.mean()) < 1e-3

    prep = build_preprocessor()
    Xt_train = prep.fit_transform(X_train)
    Xt_test = prep.transform(X_test)

    assert not np.isnan(Xt_train).any()
    assert not np.isnan(Xt_test).any()
    # First 13 numeric columns standardized on train must have ~0 mean
    assert np.allclose(Xt_train[:, :13].mean(axis=0), 0.0, atol=1e-9)

    out_names = prep.named_steps["columns"].get_feature_names_out()
    assert all("transaction_id" not in c and "customer_id" not in c for c in out_names)
