"""Initialize the SQLite database used by the fraud detection app."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent
APP_DIR = ROOT_DIR / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from database import reset_database, seed_sample_transactions  # noqa: E402


def main() -> None:
    reset_database()
    seed_sample_transactions()
    print("Database created successfully at database/transactions.db")


if __name__ == "__main__":
    main()
