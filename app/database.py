"""Database access layer for the banking fraud detection application."""

from __future__ import annotations

import sqlite3
import hashlib
import hmac
import os
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from one import DB_PATH, MERCHANT_CITIES


ROOT_DIR = Path(__file__).resolve().parents[1]
DATABASE_FILE = ROOT_DIR / DB_PATH
DEFAULT_STARTING_BALANCE = 5000.0
PASSWORD_ITERATIONS = 120_000
DEMO_CUSTOMERS: list[dict[str, Any]] = [
    {
        "customer_id": 1001,
        "name": "Amrith",
        "username": "amrith",
        "password": "1234",
        "balance": 250000.0,
        "city": "Chennai",
        "device_type": "Mobile",
        "registered_device_id": "DEV-CHN-1001",
        "account_status": "Active",
        "role": "admin",
    },
    {
        "customer_id": 1002,
        "name": "Kavin",
        "username": "kavin",
        "password": "1234",
        "balance": 125000.0,
        "city": "Bangalore",
        "device_type": "Laptop",
        "registered_device_id": "DEV-BLR-1002",
        "account_status": "Active",
        "role": "customer",
    },
    {
        "customer_id": 1003,
        "name": "Meera",
        "username": "meera",
        "password": "1234",
        "balance": 300000.0,
        "city": "Mumbai",
        "device_type": "Tablet",
        "registered_device_id": "DEV-MUM-1003",
        "account_status": "Active",
        "role": "customer",
    },
]


@dataclass(frozen=True)
class TransactionContext:
    """All transaction values persisted after a decision is made."""

    customer_id: int
    amount: float
    merchant_category: str
    merchant_city: str
    payment_method: str
    transaction_type: str
    transaction_hour: int
    device_type: str
    device_status: str
    current_device_id: str
    balance_before: float
    balance_after: float
    customer_average_spending: float
    previous_24hr_transaction_count: int
    previous_fraud_history: int
    ml_probability: float
    rule_risk: float
    final_risk_score: float
    decision: str
    fraud_flag: int
    reasons: str
    created_at: str


def _dict_factory(cursor: sqlite3.Cursor, row: tuple[Any, ...]) -> dict[str, Any]:
    return {column[0]: row[index] for index, column in enumerate(cursor.description)}


def hash_password(password: str) -> str:
    """Hash a password using PBKDF2 for safer demo authentication."""

    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        PASSWORD_ITERATIONS,
    )
    return (
        f"pbkdf2_sha256${PASSWORD_ITERATIONS}$"
        f"{salt.hex()}${digest.hex()}"
    )


def verify_password(stored_password: str, supplied_password: str) -> bool:
    """Verify either hashed demo passwords or legacy plaintext entries."""

    if stored_password.startswith("pbkdf2_sha256$"):
        _, iterations_text, salt_hex, digest_hex = stored_password.split("$", maxsplit=3)
        expected = bytes.fromhex(digest_hex)
        actual = hashlib.pbkdf2_hmac(
            "sha256",
            supplied_password.encode("utf-8"),
            bytes.fromhex(salt_hex),
            int(iterations_text),
        )
        return hmac.compare_digest(actual, expected)
    return hmac.compare_digest(stored_password, supplied_password)


@contextmanager
def get_connection(*, dict_rows: bool = True) -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection with dict-like row access."""

    DATABASE_FILE.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_FILE)
    if dict_rows:
        connection.row_factory = _dict_factory
    try:
        yield connection
    finally:
        connection.close()


def reset_database() -> None:
    """Create the database schema and seed demo customers."""

    with get_connection(dict_rows=False) as connection:
        cursor = connection.cursor()
        cursor.executescript(
            """
            DROP TABLE IF EXISTS transactions;
            DROP TABLE IF EXISTS customers;

            CREATE TABLE customers (
                customer_id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                username TEXT NOT NULL UNIQUE,
                password TEXT NOT NULL,
                balance REAL NOT NULL,
                city TEXT NOT NULL,
                device_type TEXT NOT NULL,
                registered_device_id TEXT NOT NULL,
                account_status TEXT NOT NULL,
                role TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE transactions (
                transaction_id INTEGER PRIMARY KEY AUTOINCREMENT,
                customer_id INTEGER NOT NULL,
                amount REAL NOT NULL,
                merchant_category TEXT NOT NULL,
                merchant_city TEXT NOT NULL,
                payment_method TEXT NOT NULL,
                transaction_type TEXT NOT NULL,
                transaction_hour INTEGER NOT NULL,
                device_type TEXT NOT NULL,
                device_status TEXT NOT NULL,
                current_device_id TEXT NOT NULL,
                balance_before REAL NOT NULL,
                balance_after REAL NOT NULL,
                customer_average_spending REAL NOT NULL,
                previous_24hr_transaction_count INTEGER NOT NULL,
                previous_fraud_history INTEGER NOT NULL,
                ml_probability REAL NOT NULL,
                rule_risk REAL NOT NULL,
                final_risk_score REAL NOT NULL,
                decision TEXT NOT NULL,
                fraud_flag INTEGER NOT NULL,
                reasons TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (customer_id) REFERENCES customers (customer_id)
            );

            CREATE INDEX idx_transactions_customer_created_at
            ON transactions (customer_id, created_at);

            CREATE INDEX idx_transactions_decision
            ON transactions (decision);
            """
        )

        now = datetime.now().isoformat(timespec="seconds")
        customers = [
            (
                customer["customer_id"],
                customer["name"],
                customer["username"],
                hash_password(customer["password"]),
                customer["balance"],
                customer["city"],
                customer["device_type"],
                customer["registered_device_id"],
                customer["account_status"],
                customer["role"],
                now,
            )
            for customer in DEMO_CUSTOMERS
        ]
        cursor.executemany(
            """
            INSERT INTO customers (
                customer_id,
                name,
                username,
                password,
                balance,
                city,
                device_type,
                registered_device_id,
                account_status,
                role,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            customers,
        )
        connection.commit()


def sync_demo_customers() -> None:
    """Bring demo users in line with the current product defaults."""

    now = datetime.now().isoformat(timespec="seconds")
    with get_connection(dict_rows=False) as connection:
        cursor = connection.cursor()
        cursor.execute("PRAGMA table_info(customers)")
        customer_columns = {row[1] for row in cursor.fetchall()}
        if "role" not in customer_columns:
            cursor.execute(
                "ALTER TABLE customers ADD COLUMN role TEXT NOT NULL DEFAULT 'customer'"
            )

        for customer in DEMO_CUSTOMERS:
            cursor.execute(
                """
                UPDATE customers
                SET name = ?,
                    balance = ?,
                    city = ?,
                    device_type = ?,
                    registered_device_id = ?,
                    account_status = ?,
                    role = ?,
                    created_at = COALESCE(created_at, ?)
                WHERE username = ?
                """,
                (
                    customer["name"],
                    customer["balance"],
                    customer["city"],
                    customer["device_type"],
                    customer["registered_device_id"],
                    customer["account_status"],
                    customer["role"],
                    now,
                    customer["username"],
                ),
            )
        connection.commit()


def authenticate_user(username: str, password: str) -> dict[str, Any] | None:
    """Return an active customer when credentials match."""

    with get_connection(dict_rows=True) as connection:
        cursor = connection.cursor()
        cursor.execute(
            """
            SELECT *
            FROM customers
            WHERE username = ?
              AND account_status = 'Active'
            """,
            (username.strip(),),
        )
        user = cursor.fetchone()
        if user is None:
            return None
        if not verify_password(str(user["password"]), password):
            return None
        return user


def get_customer(customer_id: int) -> dict[str, Any] | None:
    with get_connection(dict_rows=True) as connection:
        cursor = connection.cursor()
        cursor.execute(
            "SELECT * FROM customers WHERE customer_id = ?",
            (customer_id,),
        )
        return cursor.fetchone()


def get_all_customers() -> list[dict[str, Any]]:
    """Return all customers for admin workflows."""

    with get_connection(dict_rows=True) as connection:
        cursor = connection.cursor()
        cursor.execute(
            """
            SELECT
                customer_id,
                name,
                username,
                balance,
                city,
                device_type,
                account_status,
                role
            FROM customers
            ORDER BY customer_id
            """
        )
        return cursor.fetchall()


def update_customer_balance(customer_id: int, new_balance: float) -> dict[str, Any]:
    """Update a customer's balance and return the refreshed record."""

    with get_connection(dict_rows=False) as connection:
        connection.row_factory = _dict_factory
        cursor = connection.cursor()
        cursor.execute(
            """
            UPDATE customers
            SET balance = ?
            WHERE customer_id = ?
            """,
            (round(float(new_balance), 2), customer_id),
        )
        if cursor.rowcount == 0:
            raise ValueError(f"Unknown customer_id: {customer_id}")
        connection.commit()

    updated_customer = get_customer(customer_id)
    if updated_customer is None:
        raise ValueError(f"Unknown customer_id: {customer_id}")
    return updated_customer


def get_customer_stats(customer_id: int) -> dict[str, Any]:
    """Aggregate transaction history used by both ML and rules."""

    last_24_hours = (datetime.now() - timedelta(hours=24)).isoformat(timespec="seconds")
    with get_connection(dict_rows=True) as connection:
        cursor = connection.cursor()
        cursor.execute(
            """
            SELECT
                COALESCE(AVG(amount), 0) AS average_spending,
                COALESCE(SUM(CASE WHEN created_at >= ? THEN 1 ELSE 0 END), 0)
                    AS previous_24hr_transaction_count,
                COALESCE(SUM(CASE WHEN fraud_flag = 1 THEN 1 ELSE 0 END), 0)
                    AS previous_fraud_events
            FROM transactions
            WHERE customer_id = ?
            """,
            (last_24_hours, customer_id),
        )
        row = cursor.fetchone() or {}

    average_spending = float(row.get("average_spending") or 0.0)
    if average_spending <= 0:
        customer = get_customer(customer_id)
        balance = float(customer["balance"]) if customer else DEFAULT_STARTING_BALANCE
        average_spending = max(2500.0, round(balance * 0.08, 2))

    return {
        "customer_average_spending": round(average_spending, 2),
        "previous_24hr_transaction_count": int(row.get("previous_24hr_transaction_count") or 0),
        "previous_fraud_history": int((row.get("previous_fraud_events") or 0) > 0),
    }


def get_customer_transaction_input(customer_id: int) -> dict[str, Any]:
    """Build the auto-populated fields used by the prediction pipeline."""

    customer = get_customer(customer_id)
    if customer is None:
        raise ValueError(f"Unknown customer_id: {customer_id}")

    stats = get_customer_stats(customer_id)
    return {
        "customer_id": int(customer["customer_id"]),
        "customer_name": customer["name"],
        "customer_city": customer["city"],
        "balance_before": round(float(customer["balance"]), 2),
        "device_type": customer["device_type"],
        "registered_device_id": customer["registered_device_id"],
        "account_status": customer["account_status"],
        "role": customer.get("role", "customer"),
        **stats,
    }


def save_transaction(context: TransactionContext) -> None:
    """Persist a transaction and update the customer balance when approved."""

    with get_connection(dict_rows=False) as connection:
        cursor = connection.cursor()
        cursor.execute(
            """
            INSERT INTO transactions (
                customer_id,
                amount,
                merchant_category,
                merchant_city,
                payment_method,
                transaction_type,
                transaction_hour,
                device_type,
                device_status,
                current_device_id,
                balance_before,
                balance_after,
                customer_average_spending,
                previous_24hr_transaction_count,
                previous_fraud_history,
                ml_probability,
                rule_risk,
                final_risk_score,
                decision,
                fraud_flag,
                reasons,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                context.customer_id,
                context.amount,
                context.merchant_category,
                context.merchant_city,
                context.payment_method,
                context.transaction_type,
                context.transaction_hour,
                context.device_type,
                context.device_status,
                context.current_device_id,
                context.balance_before,
                context.balance_after,
                context.customer_average_spending,
                context.previous_24hr_transaction_count,
                context.previous_fraud_history,
                context.ml_probability,
                context.rule_risk,
                context.final_risk_score,
                context.decision,
                context.fraud_flag,
                context.reasons,
                context.created_at,
            ),
        )
        cursor.execute(
            """
            UPDATE customers
            SET balance = ?
            WHERE customer_id = ?
            """,
            (context.balance_after, context.customer_id),
        )
        connection.commit()


def get_pending_otp_transaction(customer_id: int) -> dict[str, Any] | None:
    """Return the latest customer transaction waiting for OTP."""

    with get_connection(dict_rows=True) as connection:
        cursor = connection.cursor()
        cursor.execute(
            """
            SELECT *
            FROM transactions
            WHERE customer_id = ?
              AND decision = 'OTP Verification'
            ORDER BY created_at DESC
            LIMIT 1
            """,
            (customer_id,),
        )
        return cursor.fetchone()


def approve_transaction_after_otp(transaction_id: int) -> tuple[bool, str]:
    """Finalize an OTP transaction and deduct balance if funds are still available."""

    with get_connection(dict_rows=False) as connection:
        connection.row_factory = _dict_factory
        cursor = connection.cursor()
        cursor.execute(
            """
            SELECT t.*, c.balance
            FROM transactions AS t
            INNER JOIN customers AS c
                ON c.customer_id = t.customer_id
            WHERE t.transaction_id = ?
            """,
            (transaction_id,),
        )
        transaction = cursor.fetchone()
        if transaction is None:
            return False, "OTP transaction not found."
        if transaction["decision"] != "OTP Verification":
            return False, "Transaction is no longer awaiting OTP."

        current_balance = round(float(transaction["balance"]), 2)
        amount = round(float(transaction["amount"]), 2)
        if amount > current_balance:
            cursor.execute(
                """
                UPDATE transactions
                SET decision = 'Blocked',
                    fraud_flag = 1,
                    reasons = reasons || ' | Blocked after OTP because the available balance was insufficient.',
                    balance_after = ?
                WHERE transaction_id = ?
                """,
                (current_balance, transaction_id),
            )
            connection.commit()
            return False, "OTP failed because the available balance is no longer sufficient."

        updated_balance = round(current_balance - amount, 2)
        cursor.execute(
            """
            UPDATE customers
            SET balance = ?
            WHERE customer_id = ?
            """,
            (updated_balance, transaction["customer_id"]),
        )
        cursor.execute(
            """
            UPDATE transactions
            SET decision = 'Approved',
                fraud_flag = 0,
                reasons = reasons || ' | Approved after successful OTP verification.',
                balance_after = ?
            WHERE transaction_id = ?
            """,
            (updated_balance, transaction_id),
        )
        connection.commit()
        return True, f"OTP verified. Updated balance: Rs. {updated_balance:,.2f}"


def get_dashboard_dataframe() -> pd.DataFrame:
    """Return recent transactions enriched with customer names."""

    with get_connection(dict_rows=False) as connection:
        query = """
        SELECT
            t.transaction_id,
            t.customer_id,
            c.name,
            c.city AS customer_city,
            t.amount,
            t.merchant_category,
            t.merchant_city,
            t.payment_method,
            t.transaction_type,
            t.transaction_hour,
            t.device_status,
            t.ml_probability,
            t.rule_risk,
            t.final_risk_score,
            t.decision,
            t.fraud_flag,
            t.reasons,
            t.created_at
        FROM transactions AS t
        INNER JOIN customers AS c
            ON c.customer_id = t.customer_id
        ORDER BY t.created_at DESC
        """
        return pd.read_sql_query(query, connection)


def get_customer_transactions(customer_id: int) -> pd.DataFrame:
    with get_connection(dict_rows=False) as connection:
        query = """
        SELECT
            transaction_id,
            amount,
            merchant_category,
            merchant_city,
            payment_method,
            transaction_type,
            transaction_hour,
            device_status,
            ml_probability,
            rule_risk,
            final_risk_score,
            decision,
            fraud_flag,
            reasons,
            created_at
        FROM transactions
        WHERE customer_id = ?
        ORDER BY created_at DESC
        """
        return pd.read_sql_query(query, connection, params=(customer_id,))


def seed_sample_transactions() -> None:
    """Populate a few transactions so the dashboard is not empty on first run."""

    existing = get_dashboard_dataframe()
    if not existing.empty:
        return

    samples = [
        TransactionContext(
            customer_id=1001,
            amount=2800.0,
            merchant_category="Grocery",
            merchant_city="Chennai",
            payment_method="UPI",
            transaction_type="POS",
            transaction_hour=18,
            device_type="Mobile",
            device_status="Known Device",
            current_device_id="DEV-CHN-1001",
            balance_before=250000.0,
            balance_after=247200.0,
            customer_average_spending=3500.0,
            previous_24hr_transaction_count=1,
            previous_fraud_history=0,
            ml_probability=8.4,
            rule_risk=0.0,
            final_risk_score=5.0,
            decision="Approved",
            fraud_flag=0,
            reasons="No high-risk rules triggered.",
            created_at=(datetime.now() - timedelta(hours=5)).isoformat(timespec="seconds"),
        ),
        TransactionContext(
            customer_id=1002,
            amount=1250.0,
            merchant_category="Fuel",
            merchant_city="Bangalore",
            payment_method="Credit Card",
            transaction_type="POS",
            transaction_hour=9,
            device_type="Laptop",
            device_status="Known Device",
            current_device_id="DEV-BLR-1002",
            balance_before=125000.0,
            balance_after=123750.0,
            customer_average_spending=4200.0,
            previous_24hr_transaction_count=2,
            previous_fraud_history=0,
            ml_probability=11.3,
            rule_risk=0.0,
            final_risk_score=7.0,
            decision="Approved",
            fraud_flag=0,
            reasons="No high-risk rules triggered.",
            created_at=(datetime.now() - timedelta(hours=2)).isoformat(timespec="seconds"),
        ),
        TransactionContext(
            customer_id=1003,
            amount=64000.0,
            merchant_category="Jewellery",
            merchant_city="Delhi",
            payment_method="Debit Card",
            transaction_type="Online",
            transaction_hour=2,
            device_type="Tablet",
            device_status="New Device",
            current_device_id="SIM-NEW-1003",
            balance_before=300000.0,
            balance_after=300000.0,
            customer_average_spending=9000.0,
            previous_24hr_transaction_count=9,
            previous_fraud_history=1,
            ml_probability=88.0,
            rule_risk=95.0,
            final_risk_score=91.0,
            decision="Blocked",
            fraud_flag=1,
            reasons=(
                "Amount is more than 3x the customer's average spending. | "
                "Transaction happened during the high-risk 1 AM to 5 AM window. | "
                "Transaction originated from a new device. | "
                "Merchant city differs from the customer's home city. | "
                "Customer made more than 8 transactions in the last 24 hours. | "
                "Customer has previous fraud history. | "
                "Merchant is over 300 km away from the customer. | "
                "High-value jewellery or electronics purchase detected."
            ),
            created_at=(datetime.now() - timedelta(minutes=40)).isoformat(timespec="seconds"),
        ),
    ]

    for sample in samples:
        save_transaction(sample)


def ensure_database() -> None:
    """Create the database if it does not exist yet."""

    required_customer_columns = {
        "customer_id",
        "name",
        "username",
        "password",
        "balance",
        "city",
        "device_type",
        "registered_device_id",
        "account_status",
        "role",
        "created_at",
    }
    required_transaction_columns = {
        "transaction_id",
        "customer_id",
        "amount",
        "merchant_category",
        "merchant_city",
        "payment_method",
        "transaction_type",
        "transaction_hour",
        "device_type",
        "device_status",
        "current_device_id",
        "balance_before",
        "balance_after",
        "customer_average_spending",
        "previous_24hr_transaction_count",
        "previous_fraud_history",
        "ml_probability",
        "rule_risk",
        "final_risk_score",
        "decision",
        "fraud_flag",
        "reasons",
        "created_at",
    }

    if not DATABASE_FILE.exists():
        reset_database()
        seed_sample_transactions()
        return

    with get_connection(dict_rows=False) as connection:
        cursor = connection.cursor()
        cursor.execute("PRAGMA table_info(customers)")
        customer_columns = {row[1] for row in cursor.fetchall()}
        cursor.execute("PRAGMA table_info(transactions)")
        transaction_columns = {row[1] for row in cursor.fetchall()}

    if not required_customer_columns.issubset(customer_columns) or not required_transaction_columns.issubset(transaction_columns):
        raise RuntimeError(
            "The existing SQLite database schema is incompatible with this version. "
            "Back up the database and run create_database.py to rebuild it explicitly."
        )
    sync_demo_customers()


def get_supported_cities() -> list[str]:
    return MERCHANT_CITIES.copy()
