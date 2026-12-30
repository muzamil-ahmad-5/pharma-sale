"""Unit tests for PharmaGuard AI synthetic pharmacy dataset generator."""

from __future__ import annotations

import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data_generator import MARKET_PRICE_BY_NAME, generate_pharmacy_dataset  # noqa: E402


def test_dataset_meets_ds505_volume_and_fraud_rate() -> None:
    """Dataset must have >= 20,000 rows, >= 100 customers, and 1%-3% fraud rate."""
    df = generate_pharmacy_dataset(n_transactions=20000, n_customers=150, fraud_rate=0.022, seed=42)
    assert len(df) == 20000
    assert df["customer_id"].nunique() >= 100
    assert 0.01 <= df["fraud_label"].mean() <= 0.03
    assert df["transaction_id"].nunique() == len(df)


def test_seed_reproducibility() -> None:
    """Same random seed must produce identical DataFrames."""
    df1 = generate_pharmacy_dataset(n_transactions=20000, n_customers=120, seed=99)
    df2 = generate_pharmacy_dataset(n_transactions=20000, n_customers=120, seed=99)
    pd.testing.assert_frame_equal(df1, df2)


def test_three_compulsory_pharmacy_patterns_present() -> None:
    """Duplicate claims, inflated prices, and high-risk bursts must appear in fraud rows."""
    df = pd.read_csv(PROJECT_ROOT / "data" / "pharmacy_transactions.csv")
    fraud = df[df["fraud_label"] == 1].copy()
    fraud["price_ratio"] = fraud["unit_price"] / fraud["medicine_name"].map(MARKET_PRICE_BY_NAME)

    assert fraud["duplicate_invoice_flag"].sum() >= 50
    assert (fraud["price_ratio"] >= 1.8).sum() >= 50
    assert fraud["high_risk_item"].sum() >= 50
