"""
FastAPI Backend for TabTransformer Bank Transaction Fraud Detection Dashboard.
Serves the interactive web UI, real-time TabTransformer inference (with attention weights),
baseline model comparisons, threshold tuning, and alert prioritisation queue.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ml.dataset import CATEGORICAL_COLS, NUMERICAL_COLS, RAW_CATEGORIES, engineer_features
from ml.train import compute_metrics, run_training

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="TabTransformer Fraud Detection Dashboard",
    description="BAI503 Machine Learning Case Study - BMSIT&M",
    version="1.0.0",
)

# Auto-train if model artifacts are missing (e.g. fresh clone)
required_artifacts = [
    ARTIFACTS_DIR / "preprocessor.pkl",
    ARTIFACTS_DIR / "tabtransformer.pkl",
    ARTIFACTS_DIR / "baselines.pkl",
    ARTIFACTS_DIR / "test_transactions.csv",
    ARTIFACTS_DIR / "metrics_report.json",
]
if not all(p.exists() for p in required_artifacts):
    run_training()

# Load trained artifacts at startup
preprocessor = joblib.load(ARTIFACTS_DIR / "preprocessor.pkl")
tab_model = joblib.load(ARTIFACTS_DIR / "tabtransformer.pkl")
baselines = joblib.load(ARTIFACTS_DIR / "baselines.pkl")
test_df = pd.read_csv(ARTIFACTS_DIR / "test_transactions.csv")
with open(ARTIFACTS_DIR / "metrics_report.json", "r", encoding="utf-8") as f:
    metrics_report = json.load(f)

# In-memory investigator review state for Alert Prioritisation Queue
review_actions: dict[str, str] = {}


class TransactionInput(BaseModel):
    merchant_category: str = Field(default="Crypto_Exchange")
    transaction_channel: str = Field(default="Online")
    device_type: str = Field(default="Unknown_Device")
    country: str = Field(default="NG")
    amount: float = Field(default=65000.0, gt=0)
    balance_before: float = Field(default=70000.0, ge=0)
    account_age_days: int = Field(default=25, ge=1)
    hour_of_day: int = Field(default=2, ge=0, le=23)
    day_of_week: int = Field(default=5, ge=0, le=6)
    threshold: float = Field(default=0.5, ge=0.05, le=0.95)


class AlertActionInput(BaseModel):
    action: Literal["CONFIRMED_FRAUD", "FALSE_ALARM", "OTP_SENT"]


def _extract_risk_factors(tx: TransactionInput, prob: float) -> list[str]:
    factors: list[str] = []
    if tx.device_type == "Unknown_Device":
        factors.append("Unrecognized device type (Unknown_Device)")
    if tx.merchant_category in ("Crypto_Exchange", "Luxury", "Gaming"):
        factors.append(f"High-risk merchant category ({tx.merchant_category})")
    if tx.country in ("NG", "RU", "BR"):
        factors.append(f"Elevated geographic risk ({tx.country})")
    if tx.country in ("US", "UK", "AE") and tx.transaction_channel == "UPI":
        factors.append(f"Cross-border channel anomaly (UPI from {tx.country})")
    if tx.amount > 35000:
        factors.append(f"High transaction amount (₹{tx.amount:,.0f})")
    if tx.account_age_days < 60:
        factors.append(f"Newly opened account ({tx.account_age_days} days)")
    if tx.hour_of_day <= 4 or tx.hour_of_day >= 23:
        factors.append(f"Unusual late-night hour ({tx.hour_of_day:02d}:00)")
    balance_after = max(0.0, tx.balance_before - tx.amount)
    if tx.balance_before > 0 and (balance_after / tx.balance_before) < 0.08:
        factors.append("Near-complete account balance drain (>92%)")
    if not factors:
        factors.append(
            "Consistent with normal customer spending & channel profile"
            if prob < 0.5
            else "Subtle multi-column contextual anomaly detected by self-attention"
        )
    return factors


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/report")
def get_report() -> dict:
    return {
        **metrics_report,
        "categories": RAW_CATEGORIES,
    }


@app.get("/api/alerts")
def get_alerts(
    threshold: float = 0.5,
    channel: str = "ALL",
    limit: int = 50,
) -> dict:
    y_true = test_df["is_fraud"].values
    y_prob = test_df["tabtransformer_prob"].values
    live_metrics = compute_metrics(y_true, y_prob, threshold)

    filtered = test_df.copy()
    if channel != "ALL":
        filtered = filtered[filtered["transaction_channel"] == channel]

    flagged = filtered[filtered["tabtransformer_prob"] >= threshold].sort_values(
        "tabtransformer_prob", ascending=False
    )

    records = []
    for _, row in flagged.head(limit).iterrows():
        txn_id = str(row["transaction_id"])
        records.append(
            {
                "transaction_id": txn_id,
                "merchant_category": row["merchant_category"],
                "transaction_channel": row["transaction_channel"],
                "device_type": row["device_type"],
                "country": row["country"],
                "amount": float(row["amount"]),
                "balance_before": float(row["balance_before"]),
                "balance_after": float(row["balance_after"]),
                "account_age_days": int(row["account_age_days"]),
                "hour_of_day": int(row["hour_of_day"]),
                "fraud_probability": round(float(row["tabtransformer_prob"]), 4),
                "true_label": int(row["is_fraud"]),
                "review_status": review_actions.get(txn_id, "PENDING"),
            }
        )

    return {
        "threshold": threshold,
        "live_metrics": live_metrics,
        "total_flagged": int(len(flagged)),
        "alerts": records,
    }


@app.post("/api/alerts/{transaction_id}/action")
def set_alert_action(transaction_id: str, payload: AlertActionInput) -> dict:
    if transaction_id not in set(test_df["transaction_id"].astype(str)):
        raise HTTPException(status_code=404, detail="Transaction ID not found")
    review_actions[transaction_id] = payload.action
    return {"transaction_id": transaction_id, "review_status": payload.action}


@app.post("/api/predict")
def predict_transaction(tx: TransactionInput) -> dict:
    balance_after = max(0.0, tx.balance_before - tx.amount)
    row_df = pd.DataFrame(
        [
            {
                "transaction_id": "LIVE-REQ",
                "merchant_category": tx.merchant_category,
                "transaction_channel": tx.transaction_channel,
                "device_type": tx.device_type,
                "country": tx.country,
                "amount": tx.amount,
                "balance_before": tx.balance_before,
                "balance_after": balance_after,
                "account_age_days": tx.account_age_days,
                "hour_of_day": tx.hour_of_day,
                "day_of_week": tx.day_of_week,
            }
        ]
    )

    # TabTransformer inference + attention weights
    x_cat, x_num = preprocessor.transform(row_df)
    probs, mean_attn = tab_model.predict_with_attention(x_cat, x_num)
    tab_prob = float(probs[0])
    attn_matrix = np.round(mean_attn[0], 4).tolist()

    # Baseline inference
    row_fe = engineer_features(row_df)
    feature_cols = CATEGORICAL_COLS + NUMERICAL_COLS
    baseline_probs = {}
    for name, pipe in baselines.items():
        baseline_probs[name] = round(float(pipe.predict_proba(row_fe[feature_cols])[0, 1]), 4)

    # Decision tiers (Application 1 & 3 from report)
    if tab_prob >= max(tx.threshold + 0.18, 0.75):
        decision = "BLOCKED"
    elif tab_prob >= tx.threshold:
        decision = "OTP_VERIFICATION"
    else:
        decision = "APPROVED"

    return {
        "tabtransformer_probability": round(tab_prob, 4),
        "decision": decision,
        "threshold": tx.threshold,
        "balance_after": round(balance_after, 2),
        "attention_labels": CATEGORICAL_COLS,
        "attention_matrix": attn_matrix,
        "baseline_probabilities": baseline_probs,
        "risk_factors": _extract_risk_factors(tx, tab_prob),
    }


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
