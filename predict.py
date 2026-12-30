"""Prediction script for scoring new pharmacy billing CSVs via saved models and rules."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from anomaly_detection import compute_anomaly_scores  # noqa: E402
from business_rules import RuleConfig  # noqa: E402
from data_generator import MARKET_PRICE_BY_NAME  # noqa: E402
from decision_engine import DecisionConfig, apply_decision_engine  # noqa: E402
from feature_engineering import add_behavioral_history_features  # noqa: E402
from preprocessing import TARGET_COL  # noqa: E402


REQUIRED_COLUMNS = [
    "transaction_id",
    "customer_id",
    "invoice_id",
    "medicine_id",
    "medicine_name",
    "medicine_category",
    "quantity",
    "unit_price",
    "total_amount",
    "payment_method",
    "transaction_timestamp",
    "pharmacist_id",
    "prescription_required",
    "high_risk_item",
    "duplicate_invoice_flag",
]


def enrich_for_rules_and_model(df: pd.DataFrame) -> pd.DataFrame:
    """Validate required fields and attach causal history + market price ratios."""
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {missing}")

    working = df.drop(columns=[TARGET_COL], errors="ignore").copy()
    if not {
        "customer_txn_count_24h",
        "customer_high_risk_count_7d",
        "amount_vs_customer_avg",
        "invoice_dup_count",
    }.issubset(working.columns):
        working = add_behavioral_history_features(working)

    if "price_to_market_ratio" not in working.columns:
        up = pd.to_numeric(working["unit_price"], errors="coerce").fillna(1.0)
        mp = working["medicine_name"].map(MARKET_PRICE_BY_NAME).fillna(up)
        working["price_to_market_ratio"] = np.round(up / np.maximum(mp, 1.0), 4)
    return working


def predict_transactions(
    df: pd.DataFrame,
    rf_model_path: Path | None = None,
    iso_model_path: Path | None = None,
    decision_cfg: DecisionConfig | None = None,
    rule_cfg: RuleConfig | None = None,
) -> pd.DataFrame:
    """Score transactions using saved Random Forest, Isolation Forest, and business rules."""
    models_dir = PROJECT_ROOT / "models"
    rf_path = rf_model_path or (models_dir / "random_forest.joblib")
    iso_path = iso_model_path or (models_dir / "isolation_forest.joblib")

    if not rf_path.exists() or not iso_path.exists():
        raise FileNotFoundError("Trained models not found in models/. Run training first.")

    enriched = enrich_for_rules_and_model(df)
    rf_pipe = joblib.load(rf_path)
    iso_pipe = joblib.load(iso_path)

    fraud_probs = rf_pipe.predict_proba(enriched)[:, 1]
    anomaly_scores, _ = compute_anomaly_scores(iso_pipe, enriched)
    decisions_df = apply_decision_engine(
        enriched,
        fraud_probs,
        anomaly_scores,
        decision_cfg=decision_cfg,
        rule_cfg=rule_cfg,
    )

    keep_cols = [
        "transaction_id",
        "customer_id",
        "invoice_id",
        "medicine_name",
        "quantity",
        "unit_price",
        "total_amount",
        "transaction_timestamp",
    ]
    return pd.concat([enriched[keep_cols].reset_index(drop=True), decisions_df.reset_index(drop=True)], axis=1)


def main() -> None:
    """CLI entry point to score a pharmacy transaction CSV file."""
    parser = argparse.ArgumentParser(description="Score pharmacy billing CSV using PharmaGuard AI.")
    parser.add_argument("--input", type=Path, required=True, help="Input transactions CSV path")
    parser.add_argument("--output", type=Path, required=True, help="Output scored CSV path")
    args = parser.parse_args()

    raw_df = pd.read_csv(args.input)
    scored_df = predict_transactions(raw_df)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    scored_df.to_csv(args.output, index=False)
    print(f"Scored {len(scored_df):,} transactions -> {args.output}")
    print(f"Decisions: {scored_df['decision'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
