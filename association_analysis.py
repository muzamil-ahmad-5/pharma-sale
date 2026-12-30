"""Apriori association rule mining and co-occurrence analysis for PharmaGuard AI.

Note: Identifies customer purchasing patterns from invoice baskets for retail
and billing analytics only; not intended as medical advice or recommendations.
"""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder


COLD_FLU_MEDICINES = {
    "Paracetamol",
    "Cetirizine",
    "Panadol",
    "Cough Syrup",
    "Vitamin C",
    "Loratadine",
    "Decongestant",
}


def build_invoice_baskets(df: pd.DataFrame) -> List[List[str]]:
    """Group pharmacy line-item transactions by invoice_id into unique medicine baskets."""
    grouped = (
        df.groupby("invoice_id", sort=False)["medicine_name"]
        .apply(lambda s: sorted({str(x).strip() for x in s if str(x).strip()}))
    )
    return [items for items in grouped.tolist() if items]


def encode_baskets(baskets: List[List[str]]) -> pd.DataFrame:
    """One-hot encode invoice baskets into a boolean DataFrame via MLxtend."""
    te = TransactionEncoder()
    arr = te.fit(baskets).transform(baskets)
    return pd.DataFrame(arr, columns=te.columns_)


def run_apriori_mining(
    basket_df: pd.DataFrame,
    min_support: float = 0.015,
    min_confidence: float = 0.35,
    min_lift: float = 1.0,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run Apriori frequent itemset and association rule mining on invoice baskets."""
    n_baskets = len(basket_df)
    freq_raw = apriori(basket_df, min_support=min_support, use_colnames=True)
    if freq_raw.empty:
        empty_f = pd.DataFrame(columns=["Combination", "Size", "Invoices", "Support (%)"])
        empty_p = pd.DataFrame(columns=["Medicine A", "Medicine B", "Pair", "Co-occurrences", "Support (%)"])
        empty_r = pd.DataFrame(columns=["Antecedent", "Consequent", "Rule", "Support (%)", "Confidence (%)", "Lift"])
        return empty_f, empty_p, empty_r

    freq_raw["size"] = freq_raw["itemsets"].apply(len)
    fmt = lambda s: ", ".join(sorted(s))

    freq_df = pd.DataFrame({
        "Combination": freq_raw["itemsets"].apply(fmt),
        "Size": freq_raw["size"].astype(int),
        "Invoices": np.round(freq_raw["support"] * n_baskets).astype(int),
        "Support (%)": np.round(freq_raw["support"] * 100.0, 2),
        "_itemset": freq_raw["itemsets"],
    }).sort_values(["Support (%)", "Size"], ascending=[False, False]).reset_index(drop=True)

    pairs_sub = freq_df[freq_df["Size"] == 2]
    if pairs_sub.empty:
        pairs_df = pd.DataFrame(columns=["Medicine A", "Medicine B", "Pair", "Co-occurrences", "Support (%)"])
    else:
        split_p = [sorted(s) for s in pairs_sub["_itemset"]]
        pairs_df = pd.DataFrame({
            "Medicine A": [p[0] for p in split_p],
            "Medicine B": [p[1] for p in split_p],
            "Pair": [f"{p[0]} + {p[1]}" for p in split_p],
            "Co-occurrences": pairs_sub["Invoices"].values,
            "Support (%)": pairs_sub["Support (%)"].values,
        }).sort_values("Co-occurrences", ascending=False).reset_index(drop=True)

    raw_rules = association_rules(freq_raw, metric="confidence", min_threshold=min_confidence)
    if raw_rules.empty:
        rules_df = pd.DataFrame(columns=["Antecedent", "Consequent", "Rule", "Support (%)", "Confidence (%)", "Lift"])
    else:
        raw_rules = raw_rules[raw_rules["lift"] >= min_lift].copy()
        if raw_rules.empty:
            rules_df = pd.DataFrame(columns=["Antecedent", "Consequent", "Rule", "Support (%)", "Confidence (%)", "Lift"])
        else:
            ant = raw_rules["antecedents"].apply(fmt)
            con = raw_rules["consequents"].apply(fmt)
            rules_df = pd.DataFrame({
                "Antecedent": ant.values,
                "Consequent": con.values,
                "Rule": [f"{a} -> {c}" for a, c in zip(ant, con)],
                "Support (%)": np.round(raw_rules["support"].values * 100.0, 2),
                "Confidence (%)": np.round(raw_rules["confidence"].values * 100.0, 2),
                "Lift": np.round(raw_rules["lift"].values, 3),
                "_all_items": [a | c for a, c in zip(raw_rules["antecedents"], raw_rules["consequents"])],
            }).sort_values(["Lift", "Confidence (%)", "Support (%)"], ascending=False).reset_index(drop=True)

    return freq_df, pairs_df, rules_df


def mine_cold_and_flu_patterns(
    freq_df: pd.DataFrame,
    rules_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Filter mined itemsets and rules for Cold & Flu combinations."""
    if freq_df.empty:
        cold_combos = pd.DataFrame(columns=["Combination", "Size", "Invoices", "Support (%)"])
    else:
        mask_c = freq_df["Size"].ge(2) & freq_df["_itemset"].apply(
            lambda s: len(s & COLD_FLU_MEDICINES) >= 2
        )
        cold_combos = freq_df.loc[
            mask_c, ["Combination", "Size", "Invoices", "Support (%)"]
        ].reset_index(drop=True)

    if rules_df.empty:
        cold_rules = pd.DataFrame(columns=["Antecedent", "Consequent", "Rule", "Support (%)", "Confidence (%)", "Lift"])
    else:
        mask_r = rules_df["_all_items"].apply(lambda s: len(s & COLD_FLU_MEDICINES) >= 2)
        cold_rules = rules_df.loc[
            mask_r, ["Antecedent", "Consequent", "Rule", "Support (%)", "Confidence (%)", "Lift"]
        ].reset_index(drop=True)

    return cold_combos, cold_rules


def find_never_bought_together(
    basket_df: pd.DataFrame,
    min_invoice_count: int = 20,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute exact invoice co-occurrence matrix and identify pairs with count == 0."""
    counts = basket_df.sum(axis=0).astype(int)
    eligible = counts[counts >= min_invoice_count].index.tolist()
    if len(eligible) < 2:
        empty = pd.DataFrame(
            columns=["Medicine A", "Medicine B", "Medicine A Invoices", "Medicine B Invoices", "Co-occurrence Count", "Explanation"]
        )
        return empty, pd.DataFrame()

    sub_int = basket_df[eligible].astype(int)
    co_mat = sub_int.T.dot(sub_int)

    rows: List[Dict[str, object]] = []
    cols = co_mat.columns.tolist()
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            med_a, med_b = cols[i], cols[j]
            if int(co_mat.iloc[i, j]) == 0:
                cnt_a, cnt_b = int(counts[med_a]), int(counts[med_b])
                rows.append({
                    "Medicine A": med_a,
                    "Medicine B": med_b,
                    "Medicine A Invoices": cnt_a,
                    "Medicine B Invoices": cnt_b,
                    "Co-occurrence Count": 0,
                    "Explanation": (
                        f"{med_a} ({cnt_a} invoices) and {med_b} ({cnt_b} invoices) never share an "
                        "invoice, reflecting separate therapeutic categories or patient groups."
                    ),
                })

    never_df = pd.DataFrame(rows)
    if not never_df.empty:
        never_df["Total"] = never_df["Medicine A Invoices"] + never_df["Medicine B Invoices"]
        never_df = never_df.sort_values("Total", ascending=False).drop(columns=["Total"]).reset_index(drop=True)
    return never_df, co_mat
