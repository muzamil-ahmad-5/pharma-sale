# PHARMAGUARD AI — Intelligent Pharmacy Fraud & Suspicious Transaction Detection System

**Course:** DS-505 Data Mining  
**University:** Muhammad Nawaz Sharif University of Agriculture, Multan  
**Business Scenario:** Pharmacy / Clinic Billing  

---

## Project Structure

```text
PharmaGuard-AI/
├── app.py                              # 7-page Healthcare Analytics Streamlit Dashboard
├── requirements.txt                    # Python dependencies
├── README.md                           # Documentation, data dictionary, and run instructions
├── .streamlit/config.toml              # White, navy blue, and pharmacy green UI theme
├── data/
│   ├── pharmacy_transactions.csv       # 25,000 synthetic pharmacy transactions (2.20% fraud)
│   └── benchmark_credit_default.csv    # Public benchmark (OpenML ID 42477, CC0 License)
├── models/
│   ├── logistic_regression.joblib      # Trained Logistic Regression pipeline
│   ├── decision_tree.joblib            # Trained Decision Tree pipeline
│   ├── random_forest.joblib            # Trained Random Forest pipeline
│   ├── isolation_forest.joblib         # Trained Isolation Forest anomaly detector
│   ├── evaluation_metrics.csv          # Synthetic pharmacy held-out evaluation table
│   ├── feature_importance.csv          # Random Forest feature importances
│   └── benchmark_evaluation_metrics.csv # Isolated public benchmark evaluation table
├── notebooks/
│   └── 01_eda_and_modeling.ipynb       # Executed EDA, assertions, plots, and model results
├── src/
│   ├── data_generator.py               # Seeded synthetic pharmacy billing generator (seed=42)
│   ├── feature_engineering.py          # Causal behavioral counts, price ratio, log & time features
│   ├── preprocessing.py                # Leak-free ColumnTransformer, Pipeline & stratified split
│   ├── fraud_detection.py              # Baseline, Logistic Regression, Decision Tree & Random Forest
│   ├── anomaly_detection.py            # Unsupervised Isolation Forest scoring & evaluation
│   ├── business_rules.py               # 6 configurable pharmacy fraud rules
│   ├── decision_engine.py              # Hybrid APPROVE/REVIEW/BLOCK engine & cost sweep
│   ├── association_analysis.py         # Apriori Cold & Flu + Never-Bought-Together analysis
│   ├── benchmark_experiment.py         # Separate OpenML 42477 benchmark validation
│   └── predict.py                      # CLI & module batch transaction scorer
└── tests/
    ├── test_generator.py
    ├── test_preprocessing.py
    ├── test_business_rules.py
    ├── test_decision_engine.py
    └── test_predictions.py
```

---

## Complete Data Dictionary (`data/pharmacy_transactions.csv`)

| # | Column | Type | Description | Example | Role |
|---|---|---|---|---|---|
| 1 | `transaction_id` | String | Unique billing line identifier | `TXN_000001` | Identifier (dropped) |
| 2 | `customer_id` | String | Patient/customer identifier (`CUST_0001`–`CUST_0450`) | `CUST_0142` | Identifier (for history) |
| 3 | `invoice_id` | String | Pharmacy invoice identifier | `INV_000310` | Grouping / Dup Check |
| 4 | `medicine_id` | String | Catalog medicine identifier | `MED_001` | Catalog Reference |
| 5 | `medicine_name` | Categorical | Medicine name (25 pharmacy products) | `Paracetamol` | Basket / Price Lookup |
| 6 | `medicine_category` | Categorical | Therapeutic category (7 categories) | `Cold & Flu` | Categorical Feature |
| 7 | `quantity` | Integer | Dispensed unit quantity | `3` | Numeric Feature |
| 8 | `unit_price` | Float | Billed price per unit | `124.80` | Numeric Feature |
| 9 | `total_amount` | Float | Line total (`quantity * unit_price`) | `374.40` | Numeric Feature |
| 10 | `payment_method` | Categorical | `Cash`, `Debit Card`, `Credit Card`, `Insurance`, `Mobile Wallet` | `Insurance` | Categorical Feature |
| 11 | `transaction_timestamp` | Timestamp | Billing date & time (`YYYY-MM-DD HH:MM:SS`) | `2025-10-14 11:22:00` | Timestamp |
| 12 | `pharmacist_id` | String | Dispensing pharmacist ID (`PHARM_01`–`PHARM_15`) | `PHARM_04` | Audit Metadata |
| 13 | `prescription_required` | Boolean | True if medicine requires a prescription | `False` | Boolean Feature |
| 14 | `high_risk_item` | Boolean | True for controlled medicines (`Tramadol`, `Alprazolam`, `Codeine Syrup`, `Oxycodone`) | `False` | Boolean Feature |
| 15 | `duplicate_invoice_flag` | Boolean | Explicit duplicate billing submission flag | `False` | Boolean Feature |
| 16 | `fraud_label` | Integer | Target class (`0` = Legitimate, `1` = Fraud) | `0` | Label |

---

## Easy Launch (1-Click)

Double-click **`START_PHARMAGUARD.bat`** inside `PharmaGuard-AI/` to start the dashboard and open **http://localhost:8501** automatically.

## Manual Installation & Execution

```bash
cd PharmaGuard-AI
pip install -r requirements.txt

# Launch the 7-page Streamlit dashboard
streamlit run app.py

# Run pytest verification suite
pytest -v

# Re-generate dataset or score a CSV from CLI (optional)
python src/data_generator.py
python src/predict.py --input data/sample_input.csv --output data/sample_predictions.csv
```

---

## Public Benchmark Citation
* **Dataset:** Default of Credit Card Clients (OpenML ID `42477`, **CC0 Public Domain**).
* **Citation:** Yeh, I. C., & Lien, C. H. (2009). *The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients.* Expert Systems with Applications, 36(2), 2473–2480.
