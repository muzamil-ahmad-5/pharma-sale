"""Leak-free feature engineering for PharmaGuard AI pharmacy transactions."""

from __future__ import annotations

from typing import Dict, List
import numpy as np
import pandas as pd
from data_generator import MARKET_PRICE_BY_NAME


NUMERIC_FEATURES: List[str] = [
    "quantity",
    "unit_price",
    "total_amount",
    "price_to_market_ratio",
    "log_total_amount",
    "log_unit_price",
    "log_quantity",
    "txn_hour",
    "day_of_week",
    "customer_txn_count_24h",
    "customer_high_risk_count_7d",
    "amount_vs_customer_avg",
    "invoice_dup_count",
]

BOOLEAN_FEATURES: List[str] = [
    "prescription_required",
    "high_risk_item",
    "duplicate_invoice_flag",
    "is_weekend",
    "is_night",
]

CATEGORICAL_FEATURES: List[str] = [
    "medicine_category",
    "payment_method",
]

ALL_MODEL_FEATURES: List[str] = NUMERIC_FEATURES + BOOLEAN_FEATURES + CATEGORICAL_FEATURES


def add_behavioral_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute causal per-customer and per-invoice behavioral counts without future leakage."""
    out = df.copy()
    out["_orig_idx"] = np.arange(len(out))
    out["_ts"] = pd.to_datetime(out["transaction_timestamp"])
    out = out.sort_values(["_ts", "invoice_id", "_orig_idx"]).reset_index(drop=True)

    n = len(out)
    ts_sec = (out["_ts"] - pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy(dtype=np.int64)
    amounts = pd.to_numeric(out["total_amount"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    high_risk = out["high_risk_item"].astype(bool).to_numpy()

    txn_24h = np.ones(n, dtype=int)
    hr_7d = np.zeros(n, dtype=int)
    amt_ratio = np.ones(n, dtype=float)

    for _, idx_list in out.groupby("customer_id", sort=False).groups.items():
        pos = np.asarray(list(idx_list), dtype=int)
        left_24h = 0
        left_7d = 0
        running_sum = 0.0
        running_hr = 0

        for right in range(len(pos)):
            cur = pos[right]
            cur_t = ts_sec[cur]

            while cur_t - ts_sec[pos[left_24h]] > 86400:
                left_24h += 1
            while left_7d < right and cur_t - ts_sec[pos[left_7d]] > 7 * 86400:
                if high_risk[pos[left_7d]]:
                    running_hr -= 1
                left_7d += 1

            txn_24h[cur] = right - left_24h + 1
            if high_risk[cur]:
                running_hr += 1
            hr_7d[cur] = running_hr

            if right > 0:
                hist_avg = running_sum / right
                amt_ratio[cur] = amounts[cur] / max(hist_avg, 1.0)
            else:
                amt_ratio[cur] = 1.0
            running_sum += amounts[cur]

    # Causal duplicate count for (invoice_id, medicine_id)
    dup_seen: Dict[tuple, int] = {}
    dup_counts = np.ones(n, dtype=int)
    inv_vals = out["invoice_id"].astype(str).tolist()
    med_vals = out["medicine_id"].astype(str).tolist()
    for i in range(n):
        key = (inv_vals[i], med_vals[i])
        dup_seen[key] = dup_seen.get(key, 0) + 1
        dup_counts[i] = dup_seen[key]

    out["customer_txn_count_24h"] = txn_24h
    out["customer_high_risk_count_7d"] = hr_7d
    out["amount_vs_customer_avg"] = np.round(amt_ratio, 3)
    out["invoice_dup_count"] = dup_counts

    out = out.sort_values("_orig_idx").drop(columns=["_orig_idx", "_ts"]).reset_index(drop=True)
    return out


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create all model-ready features from raw pharmacy billing records."""
    out = df.copy()
    if not {
        "customer_txn_count_24h",
        "customer_high_risk_count_7d",
        "amount_vs_customer_avg",
        "invoice_dup_count",
    }.issubset(out.columns):
        out = add_behavioral_history_features(out)

    ts = pd.to_datetime(out["transaction_timestamp"])
    out["txn_hour"] = ts.dt.hour.astype(int)
    out["day_of_week"] = ts.dt.dayofweek.astype(int)
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["is_night"] = out["txn_hour"].isin([22, 23, 0, 1, 2, 3, 4, 5]).astype(int)

    unit_price = pd.to_numeric(out["unit_price"], errors="coerce").clip(lower=0.0)
    quantity = pd.to_numeric(out["quantity"], errors="coerce").clip(lower=1.0)
    total_amount = pd.to_numeric(out["total_amount"], errors="coerce").clip(lower=0.0)

    market_prices = out["medicine_name"].map(MARKET_PRICE_BY_NAME).fillna(unit_price)
    out["price_to_market_ratio"] = np.round(unit_price / np.maximum(market_prices, 1.0), 4)
    out["log_total_amount"] = np.log1p(total_amount)
    out["log_unit_price"] = np.log1p(unit_price)
    out["log_quantity"] = np.log1p(quantity)

    for col in BOOLEAN_FEATURES:
        out[col] = out[col].astype(int)

    return out[ALL_MODEL_FEATURES]
