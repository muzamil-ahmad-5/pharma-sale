"""Unit tests for all six configurable pharmacy business rules."""

from __future__ import annotations

import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from business_rules import RuleConfig, evaluate_row_rules, get_rules_metadata  # noqa: E402


def _clean_row(**overrides) -> pd.Series:
    base = {
        "duplicate_invoice_flag": False,
        "invoice_dup_count": 1,
        "price_to_market_ratio": 1.0,
        "quantity": 2,
        "high_risk_item": False,
        "customer_high_risk_count_7d": 0,
        "customer_txn_count_24h": 1,
        "amount_vs_customer_avg": 1.0,
    }
    base.update(overrides)
    return pd.Series(base)


def test_six_rules_trigger_and_stay_clean() -> None:
    """Each of the 6 rules must trigger on matching anomalies and ignore clean bills."""
    assert len(get_rules_metadata()) == 6
    ids_clean, _, _ = evaluate_row_rules(_clean_row())
    assert ids_clean == []

    assert "R1_DUPLICATE_INVOICE" in evaluate_row_rules(_clean_row(duplicate_invoice_flag=True))[0]
    assert "R2_UNUSUAL_PRICE" in evaluate_row_rules(_clean_row(price_to_market_ratio=1.9))[0]
    assert "R3_LARGE_QUANTITY" in evaluate_row_rules(_clean_row(quantity=12))[0]
    assert "R4_HIGH_RISK_BURST" in evaluate_row_rules(_clean_row(high_risk_item=True, customer_high_risk_count_7d=3))[0]
    assert "R5_SHORT_PERIOD_BURST" in evaluate_row_rules(_clean_row(customer_txn_count_24h=9))[0]
    assert "R6_UNUSUAL_CUSTOMER_AMOUNT" in evaluate_row_rules(_clean_row(amount_vs_customer_avg=3.8))[0]


def test_rules_are_configurable() -> None:
    """Custom RuleConfig thresholds must adjust rule triggering."""
    strict_cfg = RuleConfig(large_quantity_threshold=4)
    ids, _, _ = evaluate_row_rules(_clean_row(quantity=5), cfg=strict_cfg)
    assert "R3_LARGE_QUANTITY" in ids
