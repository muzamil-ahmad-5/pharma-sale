"""End-to-end prediction, Apriori association mining, and benchmark tests."""

from __future__ import annotations

import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from association_analysis import (  # noqa: E402
    build_invoice_baskets,
    encode_baskets,
    find_never_bought_together,
    mine_cold_and_flu_patterns,
    run_apriori_mining,
)
from predict import enrich_for_rules_and_model, predict_transactions  # noqa: E402


def test_saved_models_and_predict_parity() -> None:
    """predict_transactions must match saved Random Forest probabilities and validate schema."""
    df = pd.read_csv(PROJECT_ROOT / "data" / "pharmacy_transactions.csv").head(40)
    rf = joblib.load(PROJECT_ROOT / "models" / "random_forest.joblib")
    enriched = enrich_for_rules_and_model(df)
    expected_probs = rf.predict_proba(enriched)[:, 1]

    scored = predict_transactions(df)
    assert len(scored) == 40
    assert np.allclose(scored["fraud_probability"].to_numpy(), expected_probs, atol=1e-4)
    assert set(scored["decision"]).issubset({"APPROVE", "REVIEW", "BLOCK"})

    with pytest.raises(ValueError, match="missing required columns"):
        predict_transactions(pd.DataFrame({"transaction_id": ["X"]}))


def test_apriori_cold_flu_and_never_bought_together() -> None:
    """Verify real Apriori mining discovers Cold & Flu rules and exact 0-co-occurrence pairs."""
    df = pd.read_csv(PROJECT_ROOT / "data" / "pharmacy_transactions.csv")
    baskets = build_invoice_baskets(df)
    bm = encode_baskets(baskets)
    freq_df, _, rules_df = run_apriori_mining(bm, min_support=0.015, min_confidence=0.35)
    cold_combos, cold_rules = mine_cold_and_flu_patterns(freq_df, rules_df)
    assert not cold_combos.empty
    assert not cold_rules.empty

    never_df, co_mat = find_never_bought_together(bm, min_invoice_count=20)
    assert not never_df.empty
    assert (never_df["Co-occurrence Count"] == 0).all()
    for _, row in never_df.head(20).iterrows():
        assert co_mat.loc[row["Medicine A"], row["Medicine B"]] == 0


def test_clean_sales_isolation_forest_model() -> None:
    """Saved sales_isolation_forest.joblib must load and score pharmacy_sales_clean.csv."""
    sales_df = pd.read_csv(PROJECT_ROOT / "data" / "pharmacy_sales_clean.csv")
    pipe = joblib.load(PROJECT_ROOT / "models" / "sales_isolation_forest.joblib")
    preds = pipe.predict(sales_df)
    assert len(preds) == 333
    assert set(preds).issubset({-1, 1})
    assert (preds == -1).sum() == 17
