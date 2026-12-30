"""Train an unsupervised Isolation Forest anomaly detector on pharmacy_sales_clean.csv."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


NUMERIC_COLS = ["Boxes Shipped", "Amount ($)", "price_per_box", "month", "day_of_week"]
CATEGORICAL_COLS = ["Product", "Sales Person", "Country"]


def engineer_sales_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract clean numeric and temporal features from pharmacy sales shipments."""
    out = df.copy()
    ts = pd.to_datetime(out["Date"])
    boxes = pd.to_numeric(out["Boxes Shipped"], errors="coerce").clip(lower=1.0)
    amount = pd.to_numeric(out["Amount ($)"], errors="coerce").clip(lower=0.0)

    out["price_per_box"] = np.round(amount / boxes, 4)
    out["month"] = ts.dt.month.astype(int)
    out["day_of_week"] = ts.dt.dayofweek.astype(int)
    return out[NUMERIC_COLS + CATEGORICAL_COLS]


def train_clean_sales_anomaly_model(
    csv_path: Path,
    model_out: Path,
    scored_out: Path,
    contamination: float = 0.05,
    seed: int = 42,
) -> Tuple[Pipeline, pd.DataFrame]:
    """Fit IsolationForest on unlabeled clean pharmacy sales data and score rows."""
    df = pd.read_csv(csv_path)

    preprocessor = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUMERIC_COLS),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CATEGORICAL_COLS),
    ])

    pipe = Pipeline([
        ("features", FunctionTransformer(engineer_sales_features, validate=False)),
        ("prep", preprocessor),
        ("model", IsolationForest(n_estimators=200, contamination=contamination, random_state=seed, n_jobs=-1)),
    ])
    pipe.fit(df)

    raw_neg = -pipe.decision_function(df)
    anomaly_score = np.round(1.0 / (1.0 + np.exp(-5.0 * raw_neg)), 4)
    is_anomaly = (pipe.predict(df) == -1)

    scored = df.copy()
    scored["Price_Per_Box ($)"] = np.round(scored["Amount ($)"] / scored["Boxes Shipped"], 2)
    scored["Anomaly_Score"] = anomaly_score
    scored["Status"] = np.where(is_anomaly, "REVIEW (ANOMALY)", "NORMAL")

    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, model_out)
    scored.to_csv(scored_out, index=False)
    return pipe, scored


def main() -> None:
    """Train and score pharmacy_sales_clean.csv."""
    import sys
    src_dir = str(Path(__file__).resolve().parent)
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from train_clean_sales import train_clean_sales_anomaly_model as _train

    root = Path(__file__).resolve().parent.parent
    _, scored = _train(
        root / "data" / "pharmacy_sales_clean.csv",
        root / "models" / "sales_isolation_forest.joblib",
        root / "data" / "pharmacy_sales_clean_scored.csv",
    )
    flagged = scored[scored["Status"] != "NORMAL"].sort_values("Anomaly_Score", ascending=False)
    print(f"Trained IsolationForest on {len(scored)} clean rows -> Flagged {len(flagged)} anomalous shipments ({len(flagged)/len(scored)*100:.2f}%)")
    print(flagged.head(8).to_string(index=False))


if __name__ == "__main__":
    main()
