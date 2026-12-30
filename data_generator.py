"""Seeded synthetic pharmacy billing transaction generator for PharmaGuard AI.

Generates >= 20,000 pharmacy billing rows across >= 100 customers with a 1%-3%
fraud rate, three compulsory pharmacy fraud patterns (duplicate claims, unusual
medicine pricing, high-risk purchase bursts), difficult boundary cases, and
multi-item invoices suitable for Apriori association rule mining.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MedicineSpec:
    """Catalog specification for a pharmacy medicine."""

    medicine_id: str
    name: str
    category: str
    market_price: float
    prescription_required: bool
    high_risk_item: bool


MEDICINE_CATALOG: List[MedicineSpec] = [
    # Cold & Flu cluster (never mixed directly with chronic/topical segments on same invoice)
    MedicineSpec("MED_001", "Paracetamol", "Cold & Flu", 120.0, False, False),
    MedicineSpec("MED_002", "Cetirizine", "Cold & Flu", 180.0, False, False),
    MedicineSpec("MED_003", "Panadol", "Cold & Flu", 140.0, False, False),
    MedicineSpec("MED_004", "Cough Syrup", "Cold & Flu", 340.0, False, False),
    MedicineSpec("MED_005", "Vitamin C", "Cold & Flu", 260.0, False, False),
    MedicineSpec("MED_006", "Loratadine", "Cold & Flu", 210.0, False, False),
    MedicineSpec("MED_007", "Decongestant", "Cold & Flu", 290.0, False, False),
    MedicineSpec("MED_008", "Throat Lozenges", "Cold & Flu", 190.0, False, False),
    # Chronic Metabolic / Cardiac cluster
    MedicineSpec("MED_009", "Metformin", "Chronic Care", 420.0, True, False),
    MedicineSpec("MED_010", "Atorvastatin", "Chronic Care", 680.0, True, False),
    MedicineSpec("MED_011", "Amlodipine", "Chronic Care", 390.0, True, False),
    MedicineSpec("MED_012", "Aspirin", "Chronic Care", 150.0, False, False),
    # Antibiotics & Gastro cluster
    MedicineSpec("MED_013", "Amoxicillin", "Antibiotics", 520.0, True, False),
    MedicineSpec("MED_014", "Azithromycin", "Antibiotics", 740.0, True, False),
    MedicineSpec("MED_015", "Omeprazole", "Gastrointestinal", 310.0, False, False),
    MedicineSpec("MED_016", "Probiotic", "Gastrointestinal", 460.0, False, False),
    MedicineSpec("MED_017", "ORS Sachets", "Gastrointestinal", 110.0, False, False),
    # First Aid & Topical cluster
    MedicineSpec("MED_018", "Bandages", "First Aid", 160.0, False, False),
    MedicineSpec("MED_019", "Antiseptic Cream", "Topical", 280.0, False, False),
    MedicineSpec("MED_020", "Hydrocortisone", "Topical", 360.0, True, False),
    MedicineSpec("MED_021", "Eye Drops", "Ophthalmic", 410.0, False, False),
    # Controlled / High-Risk items
    MedicineSpec("MED_022", "Tramadol", "Controlled Analgesic", 850.0, True, True),
    MedicineSpec("MED_023", "Alprazolam", "Controlled Sedative", 620.0, True, True),
    MedicineSpec("MED_024", "Codeine Syrup", "Controlled Cough", 780.0, True, True),
    MedicineSpec("MED_025", "Oxycodone", "Controlled Analgesic", 1450.0, True, True),
]

CATALOG_BY_NAME: Dict[str, MedicineSpec] = {m.name: m for m in MEDICINE_CATALOG}
MARKET_PRICE_BY_NAME: Dict[str, float] = {m.name: m.market_price for m in MEDICINE_CATALOG}
PAYMENT_METHODS = ["Cash", "Debit Card", "Credit Card", "Insurance", "Mobile Wallet"]
PHARMACISTS = [f"PHARM_{i:02d}" for i in range(1, 16)]


def _sample_legitimate_invoice_items(segment: str, rng: np.random.Generator) -> List[str]:
    """Sample coherent medicine baskets per visit segment for Apriori mining."""
    if segment == "cold_flu":
        sub = rng.choice(["fever_cough", "allergy_sinus", "mild_cold"], p=[0.42, 0.34, 0.24])
        items: List[str] = []
        if sub == "fever_cough":
            items.extend(["Paracetamol", "Cough Syrup"])
            if rng.random() < 0.78:
                items.append("Vitamin C")
            if rng.random() < 0.62:
                items.append("Decongestant")
            if rng.random() < 0.40:
                items.append("Throat Lozenges")
        elif sub == "allergy_sinus":
            items.extend(["Panadol", "Cetirizine"])
            if rng.random() < 0.75:
                items.append("Decongestant")
            if rng.random() < 0.52:
                items.append("Vitamin C")
            if rng.random() < 0.32:
                items.append("Cough Syrup")
        else:
            items.extend(["Loratadine", "Vitamin C"])
            if rng.random() < 0.72:
                items.append("Paracetamol")
            if rng.random() < 0.42:
                items.append("Throat Lozenges")
        return sorted(set(items))

    if segment == "chronic":
        pool = ["Metformin", "Atorvastatin", "Amlodipine", "Aspirin"]
        chosen = [m for m, p in zip(pool, [0.68, 0.62, 0.58, 0.50]) if rng.random() < p]
        if len(chosen) < 2:
            chosen = list(rng.choice(pool, size=2, replace=False))
        return sorted(set(chosen))

    if segment == "gastro_abx":
        sub = rng.choice(["abx", "gastro"], p=[0.52, 0.48])
        if sub == "abx":
            items = ["Amoxicillin", "Probiotic"]
            if rng.random() < 0.68:
                items.append("Omeprazole")
            if rng.random() < 0.30:
                items.append("Azithromycin")
            return sorted(set(items))
        items = ["Omeprazole", "ORS Sachets"]
        if rng.random() < 0.60:
            items.append("Probiotic")
        return sorted(set(items))

    if segment == "first_aid":
        sub = rng.choice(["wound", "skin"], p=[0.52, 0.48])
        if sub == "wound":
            items = ["Bandages", "Antiseptic Cream"]
        else:
            items = ["Hydrocortisone", "Eye Drops"]
            if rng.random() < 0.45:
                items.append("Antiseptic Cream")
        return sorted(set(items))

    # Controlled single-item legitimate prescription
    med = str(rng.choice(["Tramadol", "Alprazolam", "Codeine Syrup"]))
    return [med]


def _make_row(
    customer_id: str,
    invoice_id: str,
    med: MedicineSpec,
    quantity: int,
    unit_price: float,
    payment_method: str,
    ts: pd.Timestamp,
    pharmacist_id: str,
    duplicate_flag: bool,
    fraud_label: int,
) -> Dict[str, object]:
    return {
        "customer_id": customer_id,
        "invoice_id": invoice_id,
        "medicine_id": med.medicine_id,
        "medicine_name": med.name,
        "medicine_category": med.category,
        "quantity": int(quantity),
        "unit_price": round(float(unit_price), 2),
        "total_amount": round(float(quantity) * float(unit_price), 2),
        "payment_method": payment_method,
        "transaction_timestamp": ts,
        "pharmacist_id": pharmacist_id,
        "prescription_required": bool(med.prescription_required),
        "high_risk_item": bool(med.high_risk_item),
        "duplicate_invoice_flag": bool(duplicate_flag),
        "fraud_label": int(fraud_label),
    }


def generate_pharmacy_dataset(
    n_transactions: int = 25000,
    n_customers: int = 450,
    fraud_rate: float = 0.022,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a reproducible synthetic pharmacy billing dataset."""
    if n_transactions < 20000:
        raise ValueError("n_transactions must be at least 20,000.")
    if n_customers < 100:
        raise ValueError("n_customers must be at least 100.")
    if not (0.01 <= fraud_rate <= 0.03):
        raise ValueError("fraud_rate must be between 0.01 and 0.03.")

    rng = np.random.default_rng(seed)
    customers = [f"CUST_{i:04d}" for i in range(1, n_customers + 1)]
    cust_home_pharm = {c: str(rng.choice(PHARMACISTS)) for c in customers}
    start_ts = pd.Timestamp("2025-10-01 08:00:00")

    target_fraud = int(round(n_transactions * fraud_rate))
    fraud_rows: List[Dict[str, object]] = []
    inv_counter = 1

    # Pattern A: Duplicate Claim Detection (~34% of fraud)
    n_dup_target = int(round(target_fraud * 0.34))
    while len(fraud_rows) < n_dup_target:
        cust = str(rng.choice(customers))
        inv_id = f"INV_{inv_counter:06d}"
        inv_counter += 1
        med = CATALOG_BY_NAME[str(rng.choice(["Amoxicillin", "Atorvastatin", "Tramadol", "Omeprazole", "Paracetamol"]))]
        qty = int(rng.integers(2, 6))
        price = med.market_price * float(rng.uniform(0.98, 1.08))
        pay = str(rng.choice(["Insurance", "Credit Card", "Debit Card"], p=[0.60, 0.25, 0.15]))
        pharm = cust_home_pharm[cust]
        base_ts = start_ts + pd.Timedelta(
            days=int(rng.integers(0, 88)),
            hours=int(rng.integers(0, 14)),
            minutes=int(rng.integers(0, 60)),
        )
        # Original submission (legit) + 1 or 2 duplicate submissions (fraud)
        n_dups = min(int(rng.choice([1, 2], p=[0.65, 0.35])), max(1, n_dup_target - len(fraud_rows)))
        for d in range(1, n_dups + 1):
            dup_ts = base_ts + pd.Timedelta(minutes=int(d * rng.integers(3, 45)))
            fraud_rows.append(
                _make_row(cust, inv_id, med, qty, price, pay, dup_ts, pharm, True, 1)
            )

    # Pattern B: Unusual Medicine Pricing (~28% of fraud)
    n_price_target = int(round(target_fraud * 0.28))
    for _ in range(n_price_target):
        cust = str(rng.choice(customers))
        inv_id = f"INV_{inv_counter:06d}"
        inv_counter += 1
        med = CATALOG_BY_NAME[str(rng.choice(["Amoxicillin", "Azithromycin", "Metformin", "Atorvastatin", "Cough Syrup", "Tramadol"]))]
        qty = int(rng.integers(3, 12))
        inflated_price = med.market_price * float(rng.uniform(1.95, 3.80))
        pay = str(rng.choice(["Insurance", "Credit Card", "Cash"], p=[0.50, 0.30, 0.20]))
        ts = start_ts + pd.Timedelta(days=int(rng.integers(0, 88)), hours=int(rng.integers(0, 22)), minutes=int(rng.integers(0, 60)))
        fraud_rows.append(
            _make_row(cust, inv_id, med, qty, inflated_price, pay, ts, str(rng.choice(PHARMACISTS)), False, 1)
        )

    # Pattern C: High-Risk Purchase Bursts (~26% of fraud)
    n_burst_target = int(round(target_fraud * 0.26))
    burst_added = 0
    while burst_added < n_burst_target:
        cust = str(rng.choice(customers))
        burst_len = min(int(rng.integers(3, 6)), max(2, n_burst_target - burst_added))
        base_ts = start_ts + pd.Timedelta(days=int(rng.integers(0, 88)), hours=int(rng.integers(0, 20)))
        for k in range(burst_len):
            inv_id = f"INV_{inv_counter:06d}"
            inv_counter += 1
            med = CATALOG_BY_NAME[str(rng.choice(["Tramadol", "Alprazolam", "Codeine Syrup", "Oxycodone"]))]
            qty = int(rng.integers(2, 7))
            price = med.market_price * float(rng.uniform(1.0, 1.35))
            ts = base_ts + pd.Timedelta(minutes=int(k * rng.integers(12, 95)))
            fraud_rows.append(
                _make_row(cust, inv_id, med, qty, price, str(rng.choice(["Cash", "Mobile Wallet"])), ts, str(rng.choice(PHARMACISTS)), False, 1)
            )
            burst_added += 1

    # Pattern D: Difficult stealth fraud looking close to normal (~remaining)
    n_stealth = max(0, target_fraud - len(fraud_rows))
    for _ in range(n_stealth):
        cust = str(rng.choice(customers))
        inv_id = f"INV_{inv_counter:06d}"
        inv_counter += 1
        med = CATALOG_BY_NAME[str(rng.choice(["Omeprazole", "Paracetamol", "Atorvastatin", "Amoxicillin"]))]
        qty = int(rng.integers(2, 5))
        price = med.market_price * float(rng.uniform(1.30, 1.60))
        ts = start_ts + pd.Timedelta(days=int(rng.integers(0, 88)), hours=int(rng.integers(1, 14)), minutes=int(rng.integers(0, 60)))
        fraud_rows.append(
            _make_row(cust, inv_id, med, qty, price, str(rng.choice(PAYMENT_METHODS)), ts, cust_home_pharm[cust], False, 1)
        )

    # Legitimate baseline invoices + difficult suspicious-looking legitimate examples
    legit_rows: List[Dict[str, object]] = []
    n_legit_needed = n_transactions - len(fraud_rows)

    # Include ~100 suspicious-looking legitimate transactions (large chronic refills, rare 2x valid follow-ups)
    for _ in range(45):
        cust = str(rng.choice(customers))
        inv_id = f"INV_{inv_counter:06d}"
        inv_counter += 1
        med = CATALOG_BY_NAME[str(rng.choice(["Metformin", "Atorvastatin", "Amlodipine", "Vitamin C"]))]
        qty = int(rng.integers(8, 13))  # bulk 3-month refill
        price = med.market_price * float(rng.uniform(0.95, 1.18))
        ts = start_ts + pd.Timedelta(days=int(rng.integers(0, 88)), hours=int(rng.integers(0, 12)))
        legit_rows.append(
            _make_row(cust, inv_id, med, qty, price, "Insurance", ts, cust_home_pharm[cust], False, 0)
        )

    for _ in range(30):
        cust = str(rng.choice(customers))
        med = CATALOG_BY_NAME[str(rng.choice(["Tramadol", "Alprazolam"]))]
        base_ts = start_ts + pd.Timedelta(days=int(rng.integers(0, 80)), hours=int(rng.integers(1, 10)))
        for d in range(2):
            inv_id = f"INV_{inv_counter:06d}"
            inv_counter += 1
            legit_rows.append(
                _make_row(cust, inv_id, med, 1, med.market_price, "Insurance", base_ts + pd.Timedelta(days=d * 3), cust_home_pharm[cust], False, 0)
            )

    while len(legit_rows) < n_legit_needed:
        cust = str(rng.choice(customers))
        inv_id = f"INV_{inv_counter:06d}"
        inv_counter += 1
        seg = str(rng.choice(["cold_flu", "chronic", "gastro_abx", "first_aid", "controlled"], p=[0.36, 0.22, 0.20, 0.17, 0.05]))
        med_names = _sample_legitimate_invoice_items(seg, rng)
        pay = str(rng.choice(PAYMENT_METHODS, p=[0.34, 0.24, 0.16, 0.16, 0.10]))
        pharm = cust_home_pharm[cust] if rng.random() < 0.78 else str(rng.choice(PHARMACISTS))
        hour_offset = int(rng.choice(np.arange(0, 15), p=[0.04, 0.07, 0.09, 0.10, 0.10, 0.09, 0.08, 0.08, 0.08, 0.08, 0.07, 0.05, 0.03, 0.02, 0.02]))
        ts = start_ts + pd.Timedelta(days=int(rng.integers(0, 90)), hours=hour_offset, minutes=int(rng.integers(0, 60)))

        for name in med_names:
            if len(legit_rows) >= n_legit_needed:
                break
            med = CATALOG_BY_NAME[name]
            qty = int(rng.choice([1, 2, 3, 4], p=[0.52, 0.28, 0.14, 0.06]))
            price = med.market_price * float(rng.uniform(0.95, 1.12))
            legit_rows.append(
                _make_row(cust, inv_id, med, qty, price, pay, ts, pharm, False, 0)
            )

    df = pd.DataFrame(legit_rows + fraud_rows)
    df = df.sort_values(["transaction_timestamp", "invoice_id"]).reset_index(drop=True)
    df.insert(0, "transaction_id", [f"TXN_{i:06d}" for i in range(1, len(df) + 1)])

    ordered_cols = [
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
        "fraud_label",
    ]
    df = df[ordered_cols]

    actual_rate = float(df["fraud_label"].mean())
    assert len(df) >= 20000, f"Expected >= 20000 rows, got {len(df)}"
    assert df["customer_id"].nunique() >= 100, "Expected >= 100 unique customers"
    assert 0.01 <= actual_rate <= 0.03, f"Fraud rate {actual_rate:.4f} outside [0.01, 0.03]"
    return df


def main() -> None:
    """CLI entry point to generate data/pharmacy_transactions.csv."""
    project_root = Path(__file__).resolve().parent.parent
    out_path = project_root / "data" / "pharmacy_transactions.csv"

    parser = argparse.ArgumentParser(description="Generate synthetic PharmaGuard AI dataset.")
    parser.add_argument("--rows", type=int, default=25000, help="Number of transactions (>= 20000)")
    parser.add_argument("--customers", type=int, default=450, help="Number of unique customers (>= 100)")
    parser.add_argument("--fraud-rate", type=float, default=0.022, help="Fraud rate in [0.01, 0.03]")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output", type=Path, default=out_path, help="Output CSV path")
    args = parser.parse_args()

    df = generate_pharmacy_dataset(
        n_transactions=args.rows,
        n_customers=args.customers,
        fraud_rate=args.fraud_rate,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    fraud_cnt = int(df["fraud_label"].sum())
    print(
        f"Saved {len(df):,} transactions x {df.shape[1]} cols -> {args.output} "
        f"({df['customer_id'].nunique()} customers, {fraud_cnt} fraud = {fraud_cnt / len(df) * 100:.2f}%)"
    )


if __name__ == "__main__":
    main()
