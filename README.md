# TrustBank Fraud Control Center

This project refactors the original Streamlit fraud demo into a production-style banking transaction screening application. The app now uses customer login, SQLite-backed customer and transaction records, an sklearn `Pipeline`, and a rules engine layered on top of ML probability.

## What Changed

- Customer identity is fetched after login instead of typed manually.
- Users now enter only transaction details: amount, merchant category, merchant city, payment method, and transaction type.
- Behavioral features such as average spending, prior fraud history, last 24-hour volume, balance, and registered device are fetched automatically from SQLite.
- Model leakage fields were removed from training: `customer_id`, `transaction_id`, `risk_score`, `transaction_status`, `fraud_type`, and `transaction_time`.
- The model is saved as a single artifact: `saved_models/fraud_pipeline.pkl`.
- Final decisioning combines ML probability with bank rules and records reasons for every triggered rule.
- Customer dashboards are scoped to the logged-in user instead of exposing all customers' activity.
- Startup no longer silently wipes an incompatible database; rebuilds happen only when `create_database.py` is run explicitly.

## Project Structure

- `create_database.py`: rebuilds the SQLite database and seeds demo customers plus starter transactions.
- `app/database.py`: schema, authentication, transaction persistence, dashboard queries, and customer feature aggregation.
- `app/prediction.py`: pipeline loading, ML scoring, distance calculation, and risk rules engine.
- `app/app.py`: Streamlit banking UI with login, screening, dashboard, and transaction history.
- `app/one.py`: shared constants such as feature names, supported cities, and UI options.
- `notebooks/Untitled.ipynb`: end-to-end training notebook that compares models and saves the production pipeline.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python create_database.py
```

## Train the Model

Open `notebooks/Untitled.ipynb` and run all cells. The notebook:

- loads `dataset/credit_card_fraud_dataset.csv`
- removes leakage columns
- compares Random Forest, Extra Trees, Gradient Boosting, and Logistic Regression with `GridSearchCV`
- prints classification report, confusion matrix, ROC AUC, F1, recall, and accuracy
- saves the best estimator to `saved_models/fraud_pipeline.pkl`

## Run the App

```bash
streamlit run app/app.py
```

Demo logins:

- `amrith / 1234`
- `kavin / 1234`
- `meera / 1234`

## Decision Logic

- `0-29`: Approved
- `30-69`: OTP Verification
- `70-100`: Blocked

Business rules add explainable risk on top of ML scoring:

- amount greater than 3x average spending
- transaction between 1 AM and 5 AM
- new device
- merchant city different from customer city
- more than 8 transactions in the last 24 hours
- previous fraud history
- more than 300 km from customer city
- high-value jewellery or electronics purchase
- card testing behavior with a small amount and high frequency

## Notes

- Demo passwords are stored as PBKDF2 hashes, with legacy plaintext verification kept only for backward compatibility.
- Approved transactions deduct balance immediately.
- OTP transactions can be completed from the app and deduct balance only after verification.
- Blocked transactions, including insufficient-funds attempts, do not deduct balance.
- The notebook, model artifact, Streamlit app, and SQLite schema use the same predictive feature contract to avoid feature mismatch errors.
