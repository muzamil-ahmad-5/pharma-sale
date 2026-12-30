"""Hybrid APPROVE / REVIEW / BLOCK decision engine and cost analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

from business_rules import RuleConfig, evaluate_row_rules


@dataclass
class DecisionConfig:
    """Configurable thresholds and operational cost constants."""

    review_prob_threshold: float = 0.25
    block_prob_threshold: float = 0.75
    anomaly_review_threshold: float = 0.70
    cost_missed_fraud: float = 8500.0
    cost_manual_review: float = 250.0
    cost_false_block: float = 950.0


def decide_single_transaction(
    fraud_prob: float,
    anomaly_score: float,
    row: pd.Series,
    decision_cfg: DecisionConfig | None = None,
    rule_cfg: RuleConfig | None = None,
) -> Tuple[str, str, str]:
    """Combine ML probability, anomaly score, and rules into APPROVE / REVIEW / BLOCK."""
    d_cfg = decision_cfg or DecisionConfig()
    triggered_ids, actions, reasons = evaluate_row_rules(row, rule_cfg)
    n_rules = len(triggered_ids)

    has_block_rule = "BLOCK" in actions
    if (
        fraud_prob >= d_cfg.block_prob_threshold
        or (has_block_rule and fraud_prob >= d_cfg.review_prob_threshold)
        or (n_rules >= 2 and fraud_prob >= 0.35)
    ):
        decision = "BLOCK"
    elif (
        fraud_prob >= d_cfg.review_prob_threshold
        or anomaly_score >= d_cfg.anomaly_review_threshold
        or n_rules >= 1
    ):
        decision = "REVIEW"
    else:
        decision = "APPROVE"

    rules_str = "; ".join(triggered_ids) if triggered_ids else "NONE"
    if decision == "APPROVE":
        explanation = (
            f"Transaction appears legitimate (ML p={fraud_prob:.3f}, anomaly={anomaly_score:.3f}); "
            "no risk rules triggered."
        )
    else:
        detail = "; ".join(reasons) if reasons else "Elevated ML fraud probability or anomaly score"
        explanation = f"ML p={fraud_prob:.3f}, anomaly={anomaly_score:.3f} | {detail}"

    return decision, rules_str, explanation


def apply_decision_engine(
    enriched_df: pd.DataFrame,
    fraud_probs: np.ndarray,
    anomaly_scores: np.ndarray,
    decision_cfg: DecisionConfig | None = None,
    rule_cfg: RuleConfig | None = None,
) -> pd.DataFrame:
    """Apply the hybrid decision engine across a DataFrame of transactions."""
    decisions: List[str] = []
    rule_lists: List[str] = []
    explanations: List[str] = []

    for idx in range(len(enriched_df)):
        dec, r_str, exp = decide_single_transaction(
            float(fraud_probs[idx]),
            float(anomaly_scores[idx]),
            enriched_df.iloc[idx],
            decision_cfg=decision_cfg,
            rule_cfg=rule_cfg,
        )
        decisions.append(dec)
        rule_lists.append(r_str)
        explanations.append(exp)

    return pd.DataFrame({
        "fraud_probability": np.round(fraud_probs, 4),
        "anomaly_score": np.round(anomaly_scores, 4),
        "triggered_rules": rule_lists,
        "decision": decisions,
        "explanation": explanations,
    }, index=enriched_df.index)


def sweep_threshold_costs(
    y_true: np.ndarray,
    fraud_probs: np.ndarray,
    cost_missed_fraud: float = 8500.0,
    cost_manual_review: float = 250.0,
) -> pd.DataFrame:
    """Sweep probability thresholds to quantify missed fraud vs. manual review cost."""
    y_arr = np.asarray(y_true, dtype=int)
    rows: List[Dict[str, float]] = []
    for thr in np.round(np.arange(0.05, 0.96, 0.05), 2):
        flagged = (fraud_probs >= thr).astype(int)
        fn = int(((y_arr == 1) & (flagged == 0)).sum())
        fp = int(((y_arr == 0) & (flagged == 1)).sum())
        tp = int(((y_arr == 1) & (flagged == 1)).sum())
        rows.append({
            "Threshold": float(thr),
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "Precision": round(tp / max(tp + fp, 1), 4),
            "Recall": round(tp / max(int((y_arr == 1).sum()), 1), 4),
            "Missed Fraud Cost": fn * cost_missed_fraud,
            "Review Cost": fp * cost_manual_review,
            "Total Cost": fn * cost_missed_fraud + fp * cost_manual_review,
        })
    return pd.DataFrame(rows)


def compute_decision_cost(
    y_true: np.ndarray,
    decisions: pd.Series,
    decision_cfg: DecisionConfig | None = None,
) -> Dict[str, float]:
    """Compute capture rate and operational cost for APPROVE / REVIEW / BLOCK outputs."""
    d_cfg = decision_cfg or DecisionConfig()
    y_arr = np.asarray(y_true, dtype=int)
    dec = decisions.to_numpy()

    missed_fraud = int(((y_arr == 1) & (dec == "APPROVE")).sum())
    caught_fraud = int(((y_arr == 1) & (dec != "APPROVE")).sum())
    reviewed = int((dec == "REVIEW").sum())
    blocked = int((dec == "BLOCK").sum())
    legit_blocked = int(((y_arr == 0) & (dec == "BLOCK")).sum())

    total_cost = (
        missed_fraud * d_cfg.cost_missed_fraud
        + reviewed * d_cfg.cost_manual_review
        + legit_blocked * d_cfg.cost_false_block
    )
    return {
        "total_transactions": len(y_arr),
        "fraud_total": int((y_arr == 1).sum()),
        "fraud_caught": caught_fraud,
        "fraud_missed": missed_fraud,
        "fraud_capture_rate": round(caught_fraud / max(int((y_arr == 1).sum()), 1), 4),
        "approved": int((dec == "APPROVE").sum()),
        "reviewed": reviewed,
        "blocked": blocked,
        "legit_blocked": legit_blocked,
        "total_cost": round(float(total_cost), 2),
        "no_detection_cost": round(float((y_arr == 1).sum() * d_cfg.cost_missed_fraud), 2),
    }
