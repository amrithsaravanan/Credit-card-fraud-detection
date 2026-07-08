"""Prediction and rules engine for the fraud detection application."""

from __future__ import annotations

import math
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from one import CITY_COORDINATES, MODEL_PATH, PREDICTIVE_COLUMNS


ROOT_DIR = Path(__file__).resolve().parents[1]
PIPELINE_PATH = ROOT_DIR / MODEL_PATH


@lru_cache(maxsize=1)
def load_pipeline():
    """Load the trained sklearn pipeline once per process."""

    if not PIPELINE_PATH.exists():
        raise FileNotFoundError(
            f"Missing trained pipeline at {PIPELINE_PATH}. Train the notebook first."
        )
    return joblib.load(PIPELINE_PATH)


def build_model_features(transaction_payload: dict[str, Any]) -> pd.DataFrame:
    """Create a single-row feature frame with training-time column names."""

    row = {column: transaction_payload[column] for column in PREDICTIVE_COLUMNS}
    return pd.DataFrame([row], columns=PREDICTIVE_COLUMNS)


def predict_ml_probability(transaction_payload: dict[str, Any]) -> dict[str, float]:
    """Score a transaction using the trained fraud pipeline."""

    pipeline = load_pipeline()
    features = build_model_features(transaction_payload)
    probability = float(pipeline.predict_proba(features)[0][1])
    prediction = int(probability >= 0.5)
    return {
        "ml_probability": round(probability * 100, 2),
        "ml_prediction": prediction,
    }


def haversine_distance_km(origin_city: str, destination_city: str) -> float:
    """Approximate the distance between two supported cities in kilometers."""

    origin = CITY_COORDINATES.get(origin_city)
    destination = CITY_COORDINATES.get(destination_city)
    if origin is None or destination is None:
        return 0.0

    lat1, lon1 = origin
    lat2, lon2 = destination
    radius_km = 6371.0

    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(delta_phi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2) ** 2
    )
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return round(radius_km * c, 2)


def evaluate_business_rules(transaction_payload: dict[str, Any]) -> dict[str, Any]:
    """Apply banking rules and return reasons plus cumulative rule score."""

    rule_score = 0
    reasons: list[str] = []

    amount = float(transaction_payload["amount"])
    average_spending = max(float(transaction_payload["customer_average_spending"]), 1.0)
    transaction_hour = int(transaction_payload["transaction_hour"])
    previous_24hr_count = int(transaction_payload["previous_24hr_transaction_count"])
    previous_fraud_history = int(transaction_payload["previous_fraud_history"])
    merchant_category = str(transaction_payload["merchant_category"])
    customer_city = str(transaction_payload["customer_city"])
    merchant_city = str(transaction_payload["merchant_city"])

    if amount > average_spending * 3:
        rule_score += 30
        reasons.append("Amount is more than 3x the customer's average spending.")

    if 1 <= transaction_hour <= 5:
        rule_score += 20
        reasons.append("Transaction happened during the high-risk 1 AM to 5 AM window.")

    if transaction_payload["device_status"] == "New Device":
        rule_score += 15
        reasons.append("Transaction originated from a new device.")

    if merchant_city != customer_city:
        rule_score += 15
        reasons.append("Merchant city differs from the customer's home city.")

    if previous_24hr_count > 8:
        rule_score += 10
        reasons.append("Customer made more than 8 transactions in the last 24 hours.")

    if previous_fraud_history:
        rule_score += 10
        reasons.append("Customer has previous fraud history.")

    distance_km = haversine_distance_km(customer_city, merchant_city)
    if distance_km > 300:
        rule_score += 10
        reasons.append("Merchant is over 300 km away from the customer.")

    if merchant_category in {"Jewellery", "Electronics"} and amount > 50000:
        rule_score += 10
        reasons.append("High-value jewellery or electronics purchase detected.")

    if amount < 200 and previous_24hr_count >= 5:
        rule_score += 20
        reasons.append("Possible card testing pattern: small amount with high frequency.")

    if amount > float(transaction_payload["balance_before"]):
        rule_score = 100
        reasons.append("Transaction amount exceeds the available account balance.")

    if not reasons:
        reasons.append("No high-risk rules triggered.")

    return {
        "rule_risk": float(min(rule_score, 100)),
        "reasons": reasons,
        "distance_km": distance_km,
    }


def combine_risk_signals(
    ml_probability: float,
    rule_risk: float,
) -> float:
    """Blend model probability with rules into one production-friendly score."""

    blended = (ml_probability * 0.65) + (rule_risk * 0.35)
    return round(min(blended, 100.0), 2)


def decision_from_risk(final_risk_score: float) -> str:
    if final_risk_score <= 29:
        return "Approved"
    if final_risk_score <= 69:
        return "OTP Verification"
    return "Blocked"


def assess_transaction(transaction_payload: dict[str, Any]) -> dict[str, Any]:
    """Run ML scoring plus business rules and return the final decision payload."""

    ml_result = predict_ml_probability(transaction_payload)
    rules_result = evaluate_business_rules(transaction_payload)
    final_risk_score = combine_risk_signals(
        ml_probability=ml_result["ml_probability"],
        rule_risk=rules_result["rule_risk"],
    )
    if float(transaction_payload["amount"]) > float(transaction_payload["balance_before"]):
        final_risk_score = 100.0
    decision = decision_from_risk(final_risk_score)

    return {
        **ml_result,
        **rules_result,
        "final_risk_score": final_risk_score,
        "decision": decision,
        "fraud_flag": int(decision == "Blocked"),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
