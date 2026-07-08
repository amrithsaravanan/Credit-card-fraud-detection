"""Shared configuration for the fraud detection application."""

from __future__ import annotations

from typing import Final

APP_TITLE: Final[str] = "TrustBank Fraud Control Center"
MODEL_PATH: Final[str] = "saved_models/fraud_pipeline.pkl"
DB_PATH: Final[str] = "database/transactions.db"

MERCHANT_CATEGORIES: Final[list[str]] = [
    "Electronics",
    "Entertainment",
    "Fuel",
    "Grocery",
    "Healthcare",
    "Jewellery",
    "Restaurant",
    "Shopping",
    "Travel",
]

MERCHANT_CITIES: Final[list[str]] = [
    "Bangalore",
    "Chennai",
    "Coimbatore",
    "Delhi",
    "Hyderabad",
    "Kochi",
    "Mumbai",
    "Pune",
]

PAYMENT_METHODS: Final[list[str]] = [
    "Credit Card",
    "Debit Card",
    "Net Banking",
    "UPI",
]

TRANSACTION_TYPES: Final[list[str]] = [
    "ATM Withdrawal",
    "Online",
    "POS",
]

CITY_COORDINATES: Final[dict[str, tuple[float, float]]] = {
    "Bangalore": (12.9716, 77.5946),
    "Chennai": (13.0827, 80.2707),
    "Coimbatore": (11.0168, 76.9558),
    "Delhi": (28.6139, 77.2090),
    "Hyderabad": (17.3850, 78.4867),
    "Kochi": (9.9312, 76.2673),
    "Mumbai": (19.0760, 72.8777),
    "Pune": (18.5204, 73.8567),
}

PREDICTIVE_COLUMNS: Final[list[str]] = [
    "amount",
    "merchant_category",
    "merchant_city",
    "payment_method",
    "transaction_type",
    "transaction_hour",
    "device_type",
    "device_status",
    "balance_before",
    "customer_average_spending",
    "previous_24hr_transaction_count",
    "previous_fraud_history",
]
