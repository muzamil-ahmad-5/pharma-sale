"""Unit tests for the APPROVE / REVIEW / BLOCK decision engine and cost analysis."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from decision_engine import (  # noqa: E402
    DecisionConfig,
    compute_decision_cost,
    decide_single_transaction,
)


def test_approve_review_block_outcomes() -> None:
    """Decision engine must produce APPROVE, REVIEW, and BLOCK with explanations."""
    clean = pd.Series({
        "duplicate_invoice_flag": False, "invoice_dup_count": 1,
        "price_to_market_ratio": 1.0, "quantity": 1, "high_risk_item": False,
        "customer_high_risk_count_7d": 0, "customer_txn_count_24h": 1, "amount_vs_customer_avg": 1.0,
    })

    d_app, r_app, exp_app = decide_single_transaction(0.02, 0.15, clean)
    d_rev, _, exp_rev = decide_single_transaction(0.35, 0.40, clean)
    d_blk, _, exp_blk = decide_single_transaction(0.88, 0.78, clean)

    assert d_app == "APPROVE" and r_app == "NONE" and "legitimate" in exp_app
    assert d_rev == "REVIEW" and "ML p=0.350" in exp_rev
    assert d_blk == "BLOCK" and "ML p=0.880" in exp_blk


def test_cost_accounting_and_capture_rate() -> None:
    """Verify operational cost and capture rate calculations."""
    y_true = np.array([0, 0, 1, 1])
    decisions = pd.Series(["APPROVE", "REVIEW", "BLOCK", "APPROVE"])
    summary = compute_decision_cost(y_true, decisions, DecisionConfig())
    assert summary["fraud_caught"] == 1
    assert summary["fraud_missed"] == 1
    assert summary["fraud_capture_rate"] == 0.5
    assert summary["total_cost"] == 8500.0 + 250.0
