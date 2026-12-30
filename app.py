"""PHARMAGUARD AI — 7-Page Intelligent Pharmacy Fraud Detection Dashboard."""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from anomaly_detection import compute_anomaly_scores  # noqa: E402
from association_analysis import (  # noqa: E402
    COLD_FLU_MEDICINES,
    build_invoice_baskets,
    encode_baskets,
    find_never_bought_together,
    mine_cold_and_flu_patterns,
    run_apriori_mining,
)
from benchmark_experiment import BENCHMARK_INFO  # noqa: E402
from business_rules import RuleConfig, get_rules_metadata  # noqa: E402
from data_generator import CATALOG_BY_NAME, MEDICINE_CATALOG, PAYMENT_METHODS, PHARMACISTS  # noqa: E402
from decision_engine import (  # noqa: E402
    DecisionConfig,
    apply_decision_engine,
    compute_decision_cost,
    sweep_threshold_costs,
)
from predict import enrich_for_rules_and_model, predict_transactions  # noqa: E402
from preprocessing import prepare_stratified_split  # noqa: E402


DATA_PATH = PROJECT_ROOT / "data" / "pharmacy_transactions.csv"
MODELS_DIR = PROJECT_ROOT / "models"

THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif !important;
}

.stApp {
    background:
        radial-gradient(circle at 92% 4%, rgba(16, 185, 129, 0.08), transparent 28%),
        radial-gradient(circle at 8% 12%, rgba(2, 132, 199, 0.07), transparent 32%),
        #f8fbfc;
    color: #0f2942;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0b1f35 0%, #0f2942 62%, #0d4a46 100%);
    color: #ffffff;
    border-right: 1px solid rgba(255, 255, 255, 0.10);
}
[data-testid="stSidebar"] * { color: #f8fafc !important; }
[data-testid="stSidebar"] input, [data-testid="stSidebar"] select { color: #0f2942 !important; }

.sb-brand {
    background: rgba(255, 255, 255, 0.08);
    border: 1px solid rgba(110, 231, 183, 0.28);
    border-radius: 14px;
    padding: 0.9rem 1rem;
    margin-bottom: 0.9rem;
    display: flex;
    align-items: center;
    gap: 11px;
}

.sb-brand-title { font-size: 1.08rem; font-weight: 800; letter-spacing: 0.04em; color: #ffffff !important; margin: 0; }
.sb-brand-sub { font-size: 0.74rem; color: #a7f3d0 !important; margin: 2px 0 0; }

.pg-banner {
    background: linear-gradient(125deg, #0b1f35 0%, #0f2942 42%, #0f766e 100%);
    color: #ffffff;
    padding: 1.45rem 1.8rem;
    border-radius: 16px;
    margin-bottom: 1.25rem;
    box-shadow: 0 10px 28px rgba(15, 41, 66, 0.16);
    border: 1px solid rgba(16, 185, 129, 0.28);
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 1rem;
}

.pg-banner-left { display: flex; align-items: center; gap: 1rem; }
.pg-banner h1 { color: #ffffff !important; margin: 0; font-size: 1.85rem; font-weight: 800; letter-spacing: -0.01em; }
.pg-banner p { color: #d1fae5; margin: 0.3rem 0 0; font-size: 0.92rem; }

.pg-pills { display: flex; flex-wrap: wrap; gap: 8px; }
.pg-pill {
    background: rgba(255, 255, 255, 0.12);
    border: 1px solid rgba(167, 243, 208, 0.35);
    color: #ecfdf5;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
}

.pg-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-top: 4px solid #0f766e;
    border-radius: 14px;
    padding: 0.95rem 1.05rem;
    box-shadow: 0 6px 18px rgba(15, 41, 66, 0.05);
    transition: transform 0.16s ease, box-shadow 0.16s ease;
}
.pg-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 10px 24px rgba(15, 118, 110, 0.11);
}
.pg-card.navy { border-top-color: #0284c7; }
.pg-card.warn { border-top-color: #d97706; background: linear-gradient(180deg, #fffbeb 0%, #ffffff 100%); }
.pg-card.danger { border-top-color: #dc2626; background: linear-gradient(180deg, #fef2f2 0%, #ffffff 100%); }
.pg-label { font-size: 0.73rem; font-weight: 700; text-transform: uppercase; color: #475569; letter-spacing: 0.04em; }
.pg-val { font-size: 1.68rem; font-weight: 800; color: #0f2942; margin-top: 0.25rem; }

.callout-green {
    background: linear-gradient(90deg, #ecfdf5 0%, #f0fdfa 100%);
    border: 1px solid #6ee7b7; border-left: 5px solid #059669;
    border-radius: 12px; padding: 1rem 1.2rem; margin-bottom: 1rem;
    box-shadow: 0 4px 14px rgba(5, 150, 105, 0.07);
}
.callout-warn {
    background: linear-gradient(90deg, #fef2f2 0%, #fff7ed 100%);
    border: 1px solid #fca5a5; border-left: 5px solid #dc2626;
    border-radius: 12px; padding: 1rem 1.2rem; margin-bottom: 1rem;
    box-shadow: 0 4px 14px rgba(220, 38, 38, 0.07);
}

.rx-chip {
    display: inline-block;
    background: #ecfdf5;
    border: 1px solid #a7f3d0;
    color: #065f46;
    border-radius: 999px;
    padding: 3px 10px;
    font-size: 0.76rem;
    font-weight: 600;
    margin: 2px 4px 2px 0;
}
.rx-chip.controlled {
    background: #fef2f2;
    border-color: #fecaca;
    color: #991b1b;
}

div.stButton > button, div.stFormSubmitButton > button, div.stDownloadButton > button {
    background: linear-gradient(90deg, #0f766e 0%, #0284c7 100%) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    padding: 0.5rem 1.15rem !important;
    box-shadow: 0 4px 12px rgba(15, 118, 110, 0.20);
}
div.stButton > button:hover, div.stFormSubmitButton > button:hover, div.stDownloadButton > button:hover {
    opacity: 0.93;
    transform: translateY(-1px);
}

.stTabs [data-baseweb="tab-list"] { gap: 8px; }
.stTabs [data-baseweb="tab"] {
    background: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 10px;
    padding: 8px 16px;
    font-weight: 600;
    color: #334155;
}
.stTabs [aria-selected="true"] {
    background: #ecfdf5 !important;
    border-color: #0f766e !important;
    color: #0f766e !important;
}
</style>
"""

PHARMACY_LOGO_SVG = (
    '<svg width="46" height="46" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<rect width="64" height="64" rx="16" fill="rgba(255,255,255,0.14)" stroke="#6ee7b7" stroke-width="2"/>'
    '<path d="M27 14H37V27H50V37H37V50H27V37H14V27H27V14Z" fill="#10b981"/>'
    '<circle cx="48" cy="16" r="6" fill="#38bdf8"/>'
    '</svg>'
)


def _html(markup: str) -> str:
    """Strip leading indentation so CommonMark never turns HTML into code blocks."""
    return "\n".join(line.lstrip() for line in markup.strip().splitlines())


@st.cache_data
def load_pharmacy_data() -> pd.DataFrame:
    """Load the generated pharmacy billing dataset."""
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_scored_dataset(
    review_thr: float,
    block_thr: float,
    anom_thr: float,
    price_review: float,
    qty_thr: int,
    hr_burst_thr: int,
) -> pd.DataFrame:
    """Score the full pharmacy dataset with current decision and rule thresholds."""
    raw_df = load_pharmacy_data()
    enriched = enrich_for_rules_and_model(raw_df)
    rf_pipe = joblib.load(MODELS_DIR / "random_forest.joblib")
    iso_pipe = joblib.load(MODELS_DIR / "isolation_forest.joblib")

    probs = rf_pipe.predict_proba(enriched)[:, 1]
    anoms, _ = compute_anomaly_scores(iso_pipe, enriched)

    d_cfg = DecisionConfig(
        review_prob_threshold=review_thr,
        block_prob_threshold=block_thr,
        anomaly_review_threshold=anom_thr,
    )
    r_cfg = RuleConfig(
        price_ratio_review=price_review,
        large_quantity_threshold=qty_thr,
        high_risk_burst_threshold=hr_burst_thr,
    )
    dec_df = apply_decision_engine(enriched, probs, anoms, decision_cfg=d_cfg, rule_cfg=r_cfg)
    merged = pd.concat([enriched.reset_index(drop=True), dec_df.reset_index(drop=True)], axis=1)
    merged["fraud_label"] = raw_df["fraud_label"].values
    return merged


@st.cache_data
def load_encoded_baskets() -> pd.DataFrame:
    """Build one-hot invoice-medicine matrix for Apriori association analysis."""
    df = load_pharmacy_data()
    baskets = build_invoice_baskets(df)
    return encode_baskets(baskets)


def _metric_row(items: list[tuple[str, str, str]]) -> None:
    cols = st.columns(len(items))
    for col, (label, val, cls) in zip(cols, items):
        col.markdown(
            f'<div class="pg-card {cls}"><div class="pg-label">{label}</div>'
            f'<div class="pg-val">{val}</div></div>',
            unsafe_allow_html=True,
        )


def _clean_fig(fig: go.Figure, title: str, height: int = 380) -> go.Figure:
    fig.update_layout(
        title=title,
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(color="#0f2942"),
        height=height,
        margin=dict(l=20, r=20, t=46, b=20),
    )
    return fig


def main() -> None:
    """Render the 7-page PharmaGuard AI Streamlit application."""
    st.set_page_config(page_title="PHARMAGUARD AI", layout="wide")
    st.markdown(THEME_CSS, unsafe_allow_html=True)

    st.sidebar.markdown(
        _html(
            f"""
            <div class="sb-brand">
              {PHARMACY_LOGO_SVG}
              <div>
                <div class="sb-brand-title">PHARMAGUARD AI</div>
                <div class="sb-brand-sub">Rx Billing Audit &amp; Fraud Shield</div>
              </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )
    st.sidebar.caption("DS-505 Data Mining | MNSUA Multan")
    page = st.sidebar.radio(
        "Navigation",
        [
            "PAGE 1: OVERVIEW",
            "PAGE 2: TRANSACTION MONITORING",
            "PAGE 3: FRAUD DETECTION",
            "PAGE 4: MACHINE LEARNING",
            "PAGE 5: ASSOCIATION ANALYSIS",
            "PAGE 6: DECISION CENTER",
            "PAGE 7: REPORTS",
        ],
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("Engine Thresholds")
    review_thr = st.sidebar.slider("Review Probability Threshold", 0.05, 0.60, 0.25, 0.05)
    block_thr = st.sidebar.slider("Block Probability Threshold", 0.50, 0.95, 0.75, 0.05)
    anom_thr = st.sidebar.slider("Anomaly Score Threshold", 0.50, 0.95, 0.70, 0.05)
    price_review = st.sidebar.slider("Price-to-Market Rule Ratio", 1.30, 2.50, 1.65, 0.05)
    qty_thr = st.sidebar.slider("Large Quantity Threshold", 6, 20, 10, 1)
    hr_burst_thr = st.sidebar.slider("High-Risk 7d Burst Threshold", 2, 5, 2, 1)

    d_cfg = DecisionConfig(
        review_prob_threshold=review_thr,
        block_prob_threshold=block_thr,
        anomaly_review_threshold=anom_thr,
    )
    r_cfg = RuleConfig(
        price_ratio_review=price_review,
        large_quantity_threshold=qty_thr,
        high_risk_burst_threshold=hr_burst_thr,
    )

    st.markdown(
        _html(
            f"""
            <div class="pg-banner">
              <div class="pg-banner-left">
                {PHARMACY_LOGO_SVG}
                <div>
                  <h1>PHARMAGUARD AI</h1>
                  <p>Intelligent Pharmacy Fraud &amp; Suspicious Transaction Detection — Clinical Billing Analytics</p>
                </div>
              </div>
              <div class="pg-pills">
                <span class="pg-pill">Rx Catalog: 25 Medicines</span>
                <span class="pg-pill">6 Clinical Rules</span>
                <span class="pg-pill">RF + Isolation Forest</span>
                <span class="pg-pill">Apriori Rx Basket</span>
              </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    scored_df = load_scored_dataset(review_thr, block_thr, anom_thr, price_review, qty_thr, hr_burst_thr)

    # =========================================================================
    # PAGE 1: OVERVIEW
    # =========================================================================
    if page == "PAGE 1: OVERVIEW":
        total_txns = len(scored_df)
        fraud_txns = int(scored_df["fraud_label"].sum())
        suspicious_txns = int((scored_df["decision"] == "REVIEW").sum())
        blocked_txns = int((scored_df["decision"] == "BLOCK").sum())
        approved_txns = int((scored_df["decision"] == "APPROVE").sum())
        fraud_pct = fraud_txns / total_txns * 100.0

        _metric_row([
            ("💊 Total Billings", f"{total_txns:,}", "navy"),
            ("🚨 Confirmed Fraud", f"{fraud_txns:,}", "danger"),
            ("🔍 Manual Review", f"{suspicious_txns:,}", "warn"),
            ("🛑 Blocked Claims", f"{blocked_txns:,}", "danger"),
            ("✅ Approved Claims", f"{approved_txns:,}", ""),
            ("📊 Fraud Rate", f"{fraud_pct:.2f}%", "navy"),
        ])
        st.markdown("<br>", unsafe_allow_html=True)

        controlled_chips = "".join(
            f'<span class="rx-chip controlled">⚠ {m.name}</span>'
            for m in MEDICINE_CATALOG if m.high_risk_item
        )
        cold_chips = "".join(
            f'<span class="rx-chip">💊 {m.name}</span>'
            for m in MEDICINE_CATALOG if m.category == "Cold & Flu"
        )
        st.markdown(
            _html(
                f"""
                <div class="callout-green">
                  <strong>Tracked Pharmacy Formulations:</strong><br/>
                  <div style="margin-top:6px;">{cold_chips}{controlled_chips}</div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

        c1, c2 = st.columns(2)
        with c1:
            ts = pd.to_datetime(scored_df["transaction_timestamp"])
            hourly = scored_df.assign(Hour=ts.dt.hour).groupby("Hour")["fraud_label"].mean().mul(100).reset_index(name="Fraud Rate (%)")
            fig_hr = px.area(hourly, x="Hour", y="Fraud Rate (%)", color_discrete_sequence=["#0f766e"])
            st.plotly_chart(_clean_fig(fig_hr, "Hourly Fraud Rate (%)"), use_container_width=True)

        with c2:
            cat_df = scored_df.groupby("medicine_category")["fraud_label"].agg(Count="count", Fraud_Pct=lambda s: round(s.mean() * 100, 2)).reset_index()
            fig_cat = px.bar(cat_df.sort_values("Fraud_Pct"), x="Fraud_Pct", y="medicine_category", orientation="h", color_discrete_sequence=["#0f2942"])
            st.plotly_chart(_clean_fig(fig_cat, "Fraud Rate (%) by Medicine Category"), use_container_width=True)

        st.subheader("Recent High-Priority Alerts (BLOCK & REVIEW)")
        alerts = scored_df[scored_df["decision"] != "APPROVE"].sort_values("fraud_probability", ascending=False).head(15)
        st.dataframe(
            alerts[["transaction_id", "customer_id", "invoice_id", "medicine_name", "total_amount", "fraud_probability", "anomaly_score", "decision", "triggered_rules", "explanation"]],
            use_container_width=True,
            hide_index=True,
        )

    # =========================================================================
    # PAGE 2: TRANSACTION MONITORING
    # =========================================================================
    elif page == "PAGE 2: TRANSACTION MONITORING":
        st.subheader("Search & Inspect Pharmacy Billing Transactions")
        f1, f2, f3, f4 = st.columns(4)
        search_txt = f1.text_input("Search Transaction / Invoice ID", "")
        cust_filter = f2.selectbox("Customer ID", ["All"] + sorted(scored_df["customer_id"].unique().tolist()[:80]))
        med_filter = f3.selectbox("Medicine", ["All"] + sorted(scored_df["medicine_name"].unique().tolist()))
        status_filter = f4.multiselect("Decision Status", ["APPROVE", "REVIEW", "BLOCK"], default=["REVIEW", "BLOCK", "APPROVE"])

        ts_series = pd.to_datetime(scored_df["transaction_timestamp"]).dt.date
        d_col1, d_col2 = st.columns(2)
        min_d, max_d = ts_series.min(), ts_series.max()
        date_range = d_col1.date_input("Date Range", value=(min_d, max_d), min_value=min_d, max_value=max_d)

        filtered = scored_df[scored_df["decision"].isin(status_filter)]
        if search_txt.strip():
            q = search_txt.strip().lower()
            filtered = filtered[
                filtered["transaction_id"].str.lower().str.contains(q)
                | filtered["invoice_id"].str.lower().str.contains(q)
            ]
        if cust_filter != "All":
            filtered = filtered[filtered["customer_id"] == cust_filter]
        if med_filter != "All":
            filtered = filtered[filtered["medicine_name"] == med_filter]
        if isinstance(date_range, tuple) and len(date_range) == 2:
            f_dates = pd.to_datetime(filtered["transaction_timestamp"]).dt.date
            filtered = filtered[(f_dates >= date_range[0]) & (f_dates <= date_range[1])]

        st.write(f"Showing **{min(len(filtered), 200):,}** of **{len(filtered):,}** matching transactions:")
        view_df = filtered.head(200)
        st.dataframe(
            view_df[["transaction_id", "customer_id", "invoice_id", "medicine_name", "quantity", "unit_price", "total_amount", "fraud_probability", "anomaly_score", "decision"]],
            use_container_width=True,
            hide_index=True,
        )

        if not view_df.empty:
            chosen_txn = st.selectbox("Inspect Transaction Details", view_df["transaction_id"].tolist())
            rec = view_df[view_df["transaction_id"] == chosen_txn].iloc[0]
            st.markdown(
                _html(
                    f"""
                    <div class="{'callout-warn' if rec['decision'] != 'APPROVE' else 'callout-green'}">
                      <strong>{rec['transaction_id']}</strong> | Customer: <code>{rec['customer_id']}</code> |
                      Invoice: <code>{rec['invoice_id']}</code> | Medicine: <strong>{rec['medicine_name']}</strong><br/>
                      Decision: <strong>{rec['decision']}</strong> | Fraud Probability: <strong>{rec['fraud_probability']*100:.2f}%</strong> |
                      Anomaly Score: <strong>{rec['anomaly_score']:.3f}</strong> | Rules: <code>{rec['triggered_rules']}</code><br/>
                      Explanation: {rec['explanation']}
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )

    # =========================================================================
    # PAGE 3: FRAUD DETECTION (3 COMPULSORY PATTERNS)
    # =========================================================================
    elif page == "PAGE 3: FRAUD DETECTION":
        st.subheader("Pharmacy Fraud Pattern Breakdown")
        dup_mask = scored_df["duplicate_invoice_flag"].astype(bool) | (scored_df["invoice_dup_count"] >= 2)
        price_mask = scored_df["price_to_market_ratio"] >= price_review
        burst_mask = scored_df["high_risk_item"].astype(bool) & (scored_df["customer_high_risk_count_7d"] >= hr_burst_thr)

        _metric_row([
            ("Duplicate Claims Flagged", f"{int(dup_mask.sum()):,}", "danger"),
            ("Unusual Medicine Prices", f"{int(price_mask.sum()):,}", "warn"),
            ("High-Risk Purchase Bursts", f"{int(burst_mask.sum()):,}", "danger"),
            ("Total Actual Frauds", f"{int(scored_df['fraud_label'].sum()):,}", "navy"),
        ])
        st.markdown("<br>", unsafe_allow_html=True)

        pattern_summary = pd.DataFrame([
            {"Pattern": "Duplicate Invoice Claims", "Flagged Count": int(dup_mask.sum()), "Actual Frauds Inside": int(scored_df.loc[dup_mask, "fraud_label"].sum())},
            {"Pattern": "Unusual Medicine Pricing", "Flagged Count": int(price_mask.sum()), "Actual Frauds Inside": int(scored_df.loc[price_mask, "fraud_label"].sum())},
            {"Pattern": "High-Risk Purchase Bursts", "Flagged Count": int(burst_mask.sum()), "Actual Frauds Inside": int(scored_df.loc[burst_mask, "fraud_label"].sum())},
        ])
        fig_pat = px.bar(
            pattern_summary.melt(id_vars="Pattern", var_name="Metric", value_name="Transactions"),
            x="Pattern", y="Transactions", color="Metric", barmode="group",
            color_discrete_sequence=["#0f2942", "#0f766e"],
        )
        st.plotly_chart(_clean_fig(fig_pat, "Compulsory Fraud Patterns: Flagged vs. Confirmed Fraud"), use_container_width=True)

        t1, t2, t3 = st.tabs(["Duplicate Claims", "Unusual Medicine Prices", "High-Risk Bursts"])
        cols_show = ["transaction_id", "customer_id", "invoice_id", "medicine_name", "quantity", "unit_price", "price_to_market_ratio", "fraud_probability", "decision", "fraud_label"]
        with t1:
            st.dataframe(scored_df[dup_mask][cols_show].head(100), use_container_width=True, hide_index=True)
        with t2:
            st.dataframe(scored_df[price_mask].sort_values("price_to_market_ratio", ascending=False)[cols_show].head(100), use_container_width=True, hide_index=True)
        with t3:
            st.dataframe(scored_df[burst_mask][cols_show + ["customer_high_risk_count_7d"]].head(100), use_container_width=True, hide_index=True)

    # =========================================================================
    # PAGE 4: MACHINE LEARNING & PUBLIC BENCHMARK
    # =========================================================================
    elif page == "PAGE 4: MACHINE LEARNING":
        st.subheader("Synthetic Pharmacy Experiment — Held-Out Evaluation")
        metrics_df = pd.read_csv(MODELS_DIR / "evaluation_metrics.csv")
        imp_df = pd.read_csv(MODELS_DIR / "feature_importance.csv")
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)

        m_melt = metrics_df.melt(id_vars="Model", value_vars=["Precision", "Recall", "F1-Score", "PR-AUC"], var_name="Metric", value_name="Score")
        fig_m = px.bar(m_melt, x="Model", y="Score", color="Metric", barmode="group", color_discrete_sequence=["#0f2942", "#0f766e", "#0284c7", "#059669"])
        st.plotly_chart(_clean_fig(fig_m, "Model Comparison: Precision, Recall, F1 & PR-AUC"), use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            top_imp = imp_df.head(12).sort_values("Importance", ascending=True)
            fig_imp = px.bar(top_imp, x="Importance", y="Feature", orientation="h", color_discrete_sequence=["#0f766e"])
            st.plotly_chart(_clean_fig(fig_imp, "Random Forest Top Feature Importances"), use_container_width=True)

        with c2:
            cm_model = st.selectbox("Confusion Matrix Model", metrics_df["Model"].tolist(), index=3)
            r_cm = metrics_df[metrics_df["Model"] == cm_model].iloc[0]
            cm_arr = np.array([[int(r_cm["TN"]), int(r_cm["FP"])], [int(r_cm["FN"]), int(r_cm["TP"])]])
            fig_cm = px.imshow(cm_arr, text_auto=True, x=["Pred Legit", "Pred Fraud"], y=["True Legit", "True Fraud"], color_continuous_scale="Teal")
            st.plotly_chart(_clean_fig(fig_cm, f"Confusion Matrix — {cm_model}"), use_container_width=True)

        st.subheader("Cost-Based Threshold Analysis (Held-Out Test Set)")
        raw_df = load_pharmacy_data()
        _, X_test, _, y_test = prepare_stratified_split(raw_df, test_size=0.20, random_state=42)
        rf_pipe = joblib.load(MODELS_DIR / "random_forest.joblib")
        test_probs = rf_pipe.predict_proba(X_test)[:, 1]
        cost_df = sweep_threshold_costs(y_test.to_numpy(), test_probs)
        fig_cost = px.line(cost_df, x="Threshold", y=["Total Cost", "Missed Fraud Cost", "Review Cost"], markers=True)
        st.plotly_chart(_clean_fig(fig_cost, "Expected Cost vs. Probability Threshold"), use_container_width=True)

        st.markdown("---")
        st.subheader("Separate Public Benchmark Experiment")
        st.caption(f"Dataset: {BENCHMARK_INFO['dataset_name']} | Licence: {BENCHMARK_INFO['license']} | Citation: {BENCHMARK_INFO['citation']}")
        bench_df = pd.read_csv(MODELS_DIR / "benchmark_evaluation_metrics.csv")
        st.dataframe(bench_df, use_container_width=True, hide_index=True)

    # =========================================================================
    # PAGE 5: ASSOCIATION ANALYSIS (APRIORI)
    # =========================================================================
    elif page == "PAGE 5: ASSOCIATION ANALYSIS":
        st.subheader("Apriori Market Basket & Association Rule Mining")
        st.info("Purchasing-pattern analytics mined from actual pharmacy invoices (`invoice_id`) — not medical advice.")

        a1, a2, a3, a4 = st.columns(4)
        ap_sup = a1.slider("Min Support", 0.005, 0.15, 0.015, 0.005)
        ap_conf = a2.slider("Min Confidence", 0.10, 0.90, 0.35, 0.05)
        ap_lift = a3.slider("Min Lift", 1.0, 6.0, 1.0, 0.2)
        ap_never_min = a4.slider("Min Invoices (Never Together)", 5, 100, 20, 5)

        bm = load_encoded_baskets()
        freq_df, pairs_df, rules_df = run_apriori_mining(bm, min_support=ap_sup, min_confidence=ap_conf, min_lift=ap_lift)
        cold_combos, cold_rules = mine_cold_and_flu_patterns(freq_df, rules_df)
        never_df, co_mat = find_never_bought_together(bm, min_invoice_count=ap_never_min)

        st.markdown("### Special Pattern A: Cold & Flu Combinations")
        st.write(f"Cold & Flu items analyzed: `{', '.join(sorted(COLD_FLU_MEDICINES))}`")
        if not cold_rules.empty:
            best_cf = cold_rules.iloc[0]
            st.markdown(
                f'<div class="callout-green"><strong>Strongest Cold &amp; Flu Rule:</strong> <code>{best_cf["Rule"]}</code> | '
                f'Support: <strong>{best_cf["Support (%)"]:.2f}%</strong> | Confidence: <strong>{best_cf["Confidence (%)"]:.2f}%</strong> | '
                f'Lift: <strong>{best_cf["Lift"]:.3f}</strong></div>',
                unsafe_allow_html=True,
            )

        ca1, ca2 = st.columns(2)
        with ca1:
            if not cold_combos.empty:
                fig_cf = px.bar(cold_combos.head(10).sort_values("Support (%)"), x="Support (%)", y="Combination", orientation="h", color_discrete_sequence=["#059669"])
                st.plotly_chart(_clean_fig(fig_cf, "Top Cold & Flu Medicine Combinations"), use_container_width=True)
        with ca2:
            if not rules_df.empty:
                fig_ar = px.scatter(rules_df.head(60), x="Support (%)", y="Confidence (%)", size="Lift", color="Lift", hover_name="Rule", color_continuous_scale=["#0284c7", "#0f766e"])
                st.plotly_chart(_clean_fig(fig_ar, "Association Rules: Support vs Confidence (Size = Lift)"), use_container_width=True)

        st.dataframe(cold_rules, use_container_width=True, hide_index=True)

        st.markdown("### Special Pattern B: Never Bought Together (Co-occurrence = 0)")
        st.markdown(
            f'<div class="callout-warn"><strong>{len(never_df)} pairs</strong> of medicines (each with >= {ap_never_min} invoices) have <strong>0</strong> shared invoices in the dataset.</div>',
            unsafe_allow_html=True,
        )
        if not co_mat.empty:
            sub_cols = co_mat.sum().sort_values(ascending=False).head(14).index.tolist()
            fig_co = px.imshow(co_mat.loc[sub_cols, sub_cols], text_auto=True, color_continuous_scale=[[0.0, "#fee2e2"], [0.05, "#e0f2fe"], [1.0, "#0f766e"]])
            st.plotly_chart(_clean_fig(fig_co, "Invoice Co-occurrence Heatmap (0 = Never Bought Together)", height=440), use_container_width=True)
        st.dataframe(never_df, use_container_width=True, hide_index=True)

    # =========================================================================
    # PAGE 6: DECISION CENTER (LIVE CSV + SINGLE FORM + COST)
    # =========================================================================
    elif page == "PAGE 6: DECISION CENTER":
        st.subheader("Approve / Review / Block Decision Center & Rules")
        cost_summary = compute_decision_cost(scored_df["fraud_label"].to_numpy(), scored_df["decision"], d_cfg)
        _metric_row([
            ("Fraud Capture Rate", f"{cost_summary['fraud_capture_rate']*100:.2f}%", ""),
            ("Approved", f"{cost_summary['approved']:,}", "navy"),
            ("Review", f"{cost_summary['reviewed']:,}", "warn"),
            ("Blocked", f"{cost_summary['blocked']:,}", "danger"),
            ("Total Decision Cost", f"{cost_summary['total_cost']:,.0f}", ""),
            ("No-Detection Loss", f"{cost_summary['no_detection_cost']:,.0f}", "danger"),
        ])

        with st.expander("Configured Business Rules Reference (6 Rules)"):
            st.dataframe(get_rules_metadata(r_cfg), use_container_width=True, hide_index=True)

        tab_single, tab_csv = st.tabs(["Individual Transaction Input", "Upload CSV & Live Batch Prediction"])
        with tab_single:
            with st.form("individual_txn"):
                s1, s2, s3 = st.columns(3)
                med_name = s1.selectbox("Medicine Name", [m.name for m in MEDICINE_CATALOG])
                spec = CATALOG_BY_NAME[med_name]
                qty = s1.number_input("Quantity", min_value=1, max_value=50, value=2)
                unit_price = s1.number_input("Unit Price", min_value=1.0, max_value=50000.0, value=float(spec.market_price))
                pay_method = s2.selectbox("Payment Method", PAYMENT_METHODS)
                pharmacist = s2.selectbox("Pharmacist ID", PHARMACISTS)
                hour = s2.slider("Hour of Day", 0, 23, 14)
                dup_flag = s3.checkbox("Duplicate Invoice Flag", value=False)
                hr_7d = s3.number_input("Customer High-Risk Txns (7d)", min_value=0, max_value=20, value=0)
                txn_24h = s3.number_input("Customer Txns (24h)", min_value=1, max_value=30, value=1)
                amt_ratio = s3.number_input("Amount vs Customer Avg Ratio", min_value=0.1, max_value=20.0, value=1.0, step=0.2)
                submit_btn = st.form_submit_button("Evaluate Transaction")

            if submit_btn:
                ts_str = datetime(2025, 11, 15, int(hour), 20, 0).strftime("%Y-%m-%d %H:%M:%S")
                single_df = pd.DataFrame([{
                    "transaction_id": "TXN_LIVE_0001",
                    "customer_id": "CUST_LIVE",
                    "invoice_id": "INV_LIVE_0001",
                    "medicine_id": spec.medicine_id,
                    "medicine_name": spec.name,
                    "medicine_category": spec.category,
                    "quantity": int(qty),
                    "unit_price": float(unit_price),
                    "total_amount": round(float(qty) * float(unit_price), 2),
                    "payment_method": pay_method,
                    "transaction_timestamp": ts_str,
                    "pharmacist_id": pharmacist,
                    "prescription_required": spec.prescription_required,
                    "high_risk_item": spec.high_risk_item,
                    "duplicate_invoice_flag": bool(dup_flag),
                    "customer_txn_count_24h": int(txn_24h),
                    "customer_high_risk_count_7d": int(hr_7d),
                    "amount_vs_customer_avg": float(amt_ratio),
                    "invoice_dup_count": 2 if dup_flag else 1,
                }])
                res = predict_transactions(single_df, decision_cfg=d_cfg, rule_cfg=r_cfg).iloc[0]
                m1, m2, m3 = st.columns(3)
                m1.metric("Fraud Probability", f"{res['fraud_probability']*100:.2f}%")
                m2.metric("Anomaly Score", f"{res['anomaly_score']:.3f}")
                m3.metric("Final Decision", res["decision"])
                st.write(f"**Triggered Rules:** `{res['triggered_rules']}`")
                if res["decision"] == "BLOCK":
                    st.error(res["explanation"])
                elif res["decision"] == "REVIEW":
                    st.warning(res["explanation"])
                else:
                    st.success(res["explanation"])

        with tab_csv:
            sample_upload = load_pharmacy_data().drop(columns=["fraud_label"]).head(100)
            st.download_button(
                "Download 100-Row Sample Input CSV",
                data=sample_upload.to_csv(index=False).encode("utf-8"),
                file_name="sample_pharmacy_input.csv",
                mime="text/csv",
            )
            uploaded_csv = st.file_uploader("Upload Pharmacy Transactions CSV", type=["csv"])
            if uploaded_csv is not None:
                try:
                    up_df = pd.read_csv(uploaded_csv)
                    sales_cols = {"Date", "Product", "Sales Person", "Boxes Shipped", "Amount ($)", "Country"}
                    if sales_cols.issubset(up_df.columns):
                        sales_pipe = joblib.load(MODELS_DIR / "sales_isolation_forest.joblib")
                        raw_neg = -sales_pipe.decision_function(up_df)
                        anom_scores = np.round(1.0 / (1.0 + np.exp(-5.0 * raw_neg)), 4)
                        flags = sales_pipe.predict(up_df) == -1
                        scored_up = up_df.copy()
                        scored_up["Price_Per_Box ($)"] = np.round(scored_up["Amount ($)"] / scored_up["Boxes Shipped"], 2)
                        scored_up["Anomaly_Score"] = anom_scores
                        scored_up["Status"] = np.where(flags, "REVIEW (ANOMALY)", "NORMAL")
                        st.info("Detected Clean Sales Shipment schema — scored via trained Isolation Forest (`sales_isolation_forest.joblib`).")
                    else:
                        scored_up = predict_transactions(up_df, decision_cfg=d_cfg, rule_cfg=r_cfg)
                except Exception as exc:
                    st.error(f"Prediction error: {exc}")
                else:
                    st.success(f"Scored {len(scored_up):,} uploaded transactions.")
                    st.dataframe(scored_up.head(100), use_container_width=True, hide_index=True)
                    st.download_button(
                        "Download Scored Predictions CSV",
                        data=scored_up.to_csv(index=False).encode("utf-8"),
                        file_name="pharmaguard_predictions.csv",
                        mime="text/csv",
                    )

            clean_scored_path = PROJECT_ROOT / "data" / "pharmacy_sales_clean_scored.csv"
            if clean_scored_path.exists():
                st.markdown("#### Trained Clean Sales Dataset (`pharmacy_sales_clean.csv` — 333 Rows, Isolation Forest)")
                cs_df = pd.read_csv(clean_scored_path)
                st.caption(
                    f"Flagged {int((cs_df['Status'] != 'NORMAL').sum())} / {len(cs_df)} shipments "
                    f"({(cs_df['Status'] != 'NORMAL').mean() * 100:.2f}%). Note: Unsupervised Isolation Forest only "
                    "(this 333-row CSV has no fraud_label column for supervised classifiers)."
                )
                st.dataframe(cs_df.sort_values("Anomaly_Score", ascending=False).head(30), use_container_width=True, hide_index=True)

    # =========================================================================
    # PAGE 7: REPORTS
    # =========================================================================
    elif page == "PAGE 7: REPORTS":
        st.subheader("Export Pharmacy Fraud & Evaluation Reports")
        suspicious_df = scored_df[scored_df["decision"] != "APPROVE"]
        fraud_only_df = scored_df[scored_df["fraud_label"] == 1]
        eval_df = pd.read_csv(MODELS_DIR / "evaluation_metrics.csv")
        bench_df = pd.read_csv(MODELS_DIR / "benchmark_evaluation_metrics.csv")

        r1, r2 = st.columns(2)
        with r1:
            st.download_button(
                "1. Download Full Scored Transaction Report (CSV)",
                data=scored_df.to_csv(index=False).encode("utf-8"),
                file_name="pharmaguard_full_transactions_report.csv",
                mime="text/csv",
            )
            st.download_button(
                "2. Download Suspicious & Blocked Transactions (CSV)",
                data=suspicious_df.to_csv(index=False).encode("utf-8"),
                file_name="pharmaguard_suspicious_transactions.csv",
                mime="text/csv",
            )
        with r2:
            st.download_button(
                "3. Download Fraud Detection Results (CSV)",
                data=fraud_only_df.to_csv(index=False).encode("utf-8"),
                file_name="pharmaguard_fraud_cases.csv",
                mime="text/csv",
            )
            st.download_button(
                "4. Download Model Evaluation Results (CSV)",
                data=eval_df.to_csv(index=False).encode("utf-8"),
                file_name="pharmaguard_model_evaluation.csv",
                mime="text/csv",
            )
            st.download_button(
                "5. Download Public Benchmark Results (CSV)",
                data=bench_df.to_csv(index=False).encode("utf-8"),
                file_name="pharmaguard_benchmark_evaluation.csv",
                mime="text/csv",
            )

        st.markdown("#### Preview: Model Evaluation Report")
        st.dataframe(eval_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
