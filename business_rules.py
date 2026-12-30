"""Configurable pharmacy billing business rule engine for PharmaGuard AI."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple
import pandas as pd


@dataclass
class RuleConfig:
    """Configurable thresholds for pharmacy fraud business rules."""

    price_ratio_review: float = 1.65
    price_ratio_block: float = 2.20
    large_quantity_threshold: int = 10
    high_risk_burst_threshold: int = 2
    short_period_txn_threshold: int = 8
    customer_amount_ratio_threshold: float = 3.0


@dataclass(frozen=True)
class BusinessRule:
    """Metadata describing an individual pharmacy rule."""

    rule_id: str
    rule_name: str
    condition_template: str
    action: str
    explanation: str
    false_positive_risk: str


def get_rules_metadata(cfg: RuleConfig | None = None) -> pd.DataFrame:
    """Return a structured table describing all configured pharmacy rules."""
    c = cfg or RuleConfig()
    rules = [
        BusinessRule(
            "R1_DUPLICATE_INVOICE",
            "Duplicate Invoice Detection",
            "duplicate_invoice_flag == True or invoice_dup_count >= 2",
            "BLOCK",
            "Same invoice/medicine line billed multiple times",
            "Low (legitimate invoice adjustments should use credit notes)",
        ),
        BusinessRule(
            "R2_UNUSUAL_PRICE",
            "Unusual Medicine Pricing",
            f"price_to_market_ratio >= {c.price_ratio_review:.2f} (BLOCK >= {c.price_ratio_block:.2f})",
            "REVIEW / BLOCK",
            "Medicine billed significantly above reference market price",
            "Low-Medium (rare imported or specialty brand price variance)",
        ),
        BusinessRule(
            "R3_LARGE_QUANTITY",
            "Unusually Large Quantity",
            f"quantity >= {c.large_quantity_threshold}",
            "REVIEW",
            "Single-line dispensed quantity exceeds standard retail pack limit",
            "Medium (valid 90-day chronic care multi-box refills)",
        ),
        BusinessRule(
            "R4_HIGH_RISK_BURST",
            "Repeated High-Risk Purchases",
            f"high_risk_item == True and customer_high_risk_count_7d >= {c.high_risk_burst_threshold}",
            "BLOCK",
            "Multiple controlled/high-risk items purchased by same customer within 7 days",
            "Low-Medium (hospital or palliative care multi-visit refills)",
        ),
        BusinessRule(
            "R5_SHORT_PERIOD_BURST",
            "Short-Period Transaction Burst",
            f"customer_txn_count_24h >= {c.short_period_txn_threshold}",
            "REVIEW",
            "Customer has unusually high billing frequency within 24 hours",
            "Medium (family members sharing one customer ID)",
        ),
        BusinessRule(
            "R6_UNUSUAL_CUSTOMER_AMOUNT",
            "Unusual Amount vs. Customer History",
            f"amount_vs_customer_avg >= {c.customer_amount_ratio_threshold:.1f}x",
            "REVIEW",
            "Total bill is far above customer's historical average spend",
            "Medium (new acute treatment or multi-month refill)",
        ),
    ]
    return pd.DataFrame([
        {
            "Rule ID": r.rule_id,
            "Rule Name": r.rule_name,
            "Detection Condition": r.condition_template,
            "Action": r.action,
            "Explanation": r.explanation,
            "False-Positive Risk": r.false_positive_risk,
        }
        for r in rules
    ])


def evaluate_row_rules(row: pd.Series, cfg: RuleConfig | None = None) -> Tuple[List[str], List[str], List[str]]:
    """Evaluate all six pharmacy rules on one enriched transaction row."""
    c = cfg or RuleConfig()
    triggered_ids: List[str] = []
    actions: List[str] = []
    reasons: List[str] = []

    dup_flag = bool(row.get("duplicate_invoice_flag", False)) or float(row.get("invoice_dup_count", 1)) >= 2
    price_ratio = float(row.get("price_to_market_ratio", 1.0))
    qty = float(row.get("quantity", 1))
    is_hr = bool(row.get("high_risk_item", False))
    hr_7d = float(row.get("customer_high_risk_count_7d", 0))
    txn_24h = float(row.get("customer_txn_count_24h", 1))
    cust_amt_ratio = float(row.get("amount_vs_customer_avg", 1.0))

    if dup_flag:
        triggered_ids.append("R1_DUPLICATE_INVOICE")
        actions.append("BLOCK")
        reasons.append("Duplicate invoice claim detected")

    if price_ratio >= c.price_ratio_review:
        triggered_ids.append("R2_UNUSUAL_PRICE")
        actions.append("BLOCK" if price_ratio >= c.price_ratio_block else "REVIEW")
        reasons.append(f"Unit price is {price_ratio:.2f}x above catalog market price")

    if qty >= c.large_quantity_threshold:
        triggered_ids.append("R3_LARGE_QUANTITY")
        actions.append("REVIEW")
        reasons.append(f"High dispensed quantity ({int(qty)} units)")

    if is_hr and hr_7d >= c.high_risk_burst_threshold:
        triggered_ids.append("R4_HIGH_RISK_BURST")
        actions.append("BLOCK")
        reasons.append(f"Repeated high-risk item purchases ({int(hr_7d)} in 7 days)")

    if txn_24h >= c.short_period_txn_threshold:
        triggered_ids.append("R5_SHORT_PERIOD_BURST")
        actions.append("REVIEW")
        reasons.append(f"High short-period activity ({int(txn_24h)} txns in 24h)")

    if cust_amt_ratio >= c.customer_amount_ratio_threshold:
        triggered_ids.append("R6_UNUSUAL_CUSTOMER_AMOUNT")
        actions.append("REVIEW")
        reasons.append(f"Bill amount is {cust_amt_ratio:.1f}x customer average")

    return triggered_ids, actions, reasons
