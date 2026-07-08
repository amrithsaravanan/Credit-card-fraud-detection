"""Streamlit application for production-style banking fraud detection."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from database import (
    TransactionContext,
    approve_transaction_after_otp,
    authenticate_user,
    ensure_database,
    get_all_customers,
    get_customer,
    get_customer_transaction_input,
    get_customer_transactions,
    get_dashboard_dataframe,
    get_pending_otp_transaction,
    get_supported_cities,
    save_transaction,
    update_customer_balance,
)
from one import (
    APP_TITLE,
    MERCHANT_CATEGORIES,
    PAYMENT_METHODS,
    TRANSACTION_TYPES,
)
from prediction import assess_transaction


st.set_page_config(page_title=APP_TITLE, layout="wide", page_icon=":bank:")


def apply_global_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Manrope', sans-serif;
        }

        .stApp {
            background:
                radial-gradient(circle at top right, rgba(9, 80, 115, 0.18), transparent 25%),
                linear-gradient(180deg, #f4f8fb 0%, #edf3f7 100%);
            color: #10212f;
        }

        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #07283d 0%, #0d3b56 100%);
            border-right: 1px solid rgba(255,255,255,0.08);
        }

        [data-testid="stSidebar"] * {
            color: #f5fbff;
        }

        .hero-card, .metric-card, .decision-card {
            border-radius: 20px;
            padding: 1.2rem 1.4rem;
            background: rgba(255, 255, 255, 0.88);
            border: 1px solid rgba(9, 80, 115, 0.12);
            box-shadow: 0 18px 45px rgba(16, 33, 47, 0.08);
        }

        .hero-card {
            background: linear-gradient(135deg, #0d3b56 0%, #167d7f 100%);
            color: white;
        }

        .section-title {
            font-size: 1.1rem;
            font-weight: 800;
            color: #0d3b56;
            margin-bottom: 0.6rem;
        }

        .decision-approved {
            border-left: 6px solid #1f9d6c;
        }

        .decision-otp {
            border-left: 6px solid #d18800;
        }

        .decision-blocked {
            border-left: 6px solid #d64545;
        }

        .stDataFrame, div[data-testid="stMetric"] {
            background: rgba(255,255,255,0.92);
            border-radius: 16px;
            padding: 0.3rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def initialize_state() -> None:
    ensure_database()
    st.session_state.setdefault("authenticated_user_id", None)
    st.session_state.setdefault("last_decision", None)


def currency(value: float) -> str:
    return f"Rs. {value:,.2f}"


def login_page() -> None:
    left, center, right = st.columns([1, 1.2, 1])
    with center:
        st.markdown(
            """
            <div class="hero-card">
                <h1 style="margin-bottom:0.3rem;">TrustBank Fraud Control Center</h1>
                <p style="margin:0;opacity:0.92;">
                    Demo customer login for transaction monitoring, fraud scoring,
                    and decision orchestration.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write("")
        with st.form("login_form", clear_on_submit=False):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Login")

        if submitted:
            user = authenticate_user(username=username, password=password)
            if user is None:
                st.error("Invalid username or password.")
            else:
                st.session_state.authenticated_user_id = user["customer_id"]
                st.rerun()

        st.caption("Demo users: amrith / 1234, kavin / 1234, meera / 1234")


def logout() -> None:
    st.session_state.authenticated_user_id = None
    st.session_state.last_decision = None
    st.rerun()


def sidebar(customer: dict[str, Any]) -> str:
    dashboard_label = (
        "Admin Fraud Dashboard"
        if customer.get("role") == "admin"
        else "Fraud Dashboard"
    )
    with st.sidebar:
        st.markdown(f"## {APP_TITLE}")
        st.caption("Banking fraud decision support")
        st.markdown(
            f"""
            **Customer**: {customer['name']}

            **Role**: {str(customer.get('role', 'customer')).title()}

            **City**: {customer['city']}

            **Device**: {customer['device_type']}

            **Balance**: {currency(float(customer['balance']))}
            """
        )
        page = st.radio(
            "Navigate",
            ("Transaction Screening", dashboard_label, "My Transactions"),
        )
        if st.button("Logout", width="stretch"):
            logout()
        # Allow users to refresh their profile to pick up external changes
        if st.button("Refresh Profile", width="stretch"):
            st.experimental_rerun()
        return page


def render_customer_snapshot(profile: dict[str, Any]) -> None:
    st.markdown('<div class="section-title">Customer Snapshot</div>', unsafe_allow_html=True)
    columns = st.columns(4)
    columns[0].metric("Available Balance", currency(profile["balance_before"]))
    columns[1].metric("Avg. Spending", currency(profile["customer_average_spending"]))
    columns[2].metric(
        "Last 24h Transactions",
        int(profile["previous_24hr_transaction_count"]),
    )
    columns[3].metric("Previous Fraud", "Yes" if profile["previous_fraud_history"] else "No")


def render_last_decision() -> None:
    decision = st.session_state.last_decision
    if not decision:
        return

    decision_class = {
        "Approved": "decision-approved",
        "OTP Verification": "decision-otp",
        "Blocked": "decision-blocked",
    }[decision["decision"]]
    reason_lines = "".join(f"<li>{reason}</li>" for reason in decision["reasons"])
    st.markdown(
        f"""
        <div class="decision-card {decision_class}">
            <h3 style="margin-top:0;">Latest Decision: {decision['decision']}</h3>
            <p><strong>ML Probability:</strong> {decision['ml_probability']}%</p>
            <p><strong>Rule Risk:</strong> {decision['rule_risk']}</p>
            <p><strong>Final Risk Score:</strong> {decision['final_risk_score']}</p>
            <p><strong>Distance:</strong> {decision['distance_km']} km</p>
            <p><strong>Triggered Reasons</strong></p>
            <ul>{reason_lines}</ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_pending_otp(customer_id: int) -> None:
    pending_transaction = get_pending_otp_transaction(customer_id)
    if pending_transaction is None:
        return

    st.markdown('<div class="section-title">Pending OTP Verification</div>', unsafe_allow_html=True)
    st.info(
        "A previous transaction is awaiting verification. Complete OTP before screening "
        "another high-risk payment."
    )
    left, right = st.columns([2, 1])
    with left:
        st.write(
            {
                "transaction_id": pending_transaction["transaction_id"],
                "amount": currency(float(pending_transaction["amount"])),
                "merchant_category": pending_transaction["merchant_category"],
                "merchant_city": pending_transaction["merchant_city"],
                "created_at": pending_transaction["created_at"],
            }
        )
    with right:
        if st.button("Verify Demo OTP", width="stretch"):
            approved, message = approve_transaction_after_otp(
                int(pending_transaction["transaction_id"])
            )
            if approved:
                st.success(message)
            else:
                st.error(message)
            st.rerun()


def render_admin_balance_manager() -> None:
    """Allow the admin user to update any customer's balance."""

    customers = get_all_customers()
    customer_lookup = {
        f"{customer['name']} ({customer['username']})": customer
        for customer in customers
    }
    st.markdown('<div class="section-title">Admin Balance Controls</div>', unsafe_allow_html=True)
    st.caption("Admin-only controls for updating customer balances.")

    if st.session_state.get("admin_balance_update_message"):
        st.success(st.session_state.pop("admin_balance_update_message"))

    with st.form("admin_balance_update_form"):
        selected_label = st.selectbox(
            "Choose Customer",
            list(customer_lookup.keys()),
        )
        selected_customer = customer_lookup[selected_label]
        new_balance = st.number_input(
            "Updated Balance",
            min_value=0.0,
            value=float(selected_customer["balance"]),
            step=500.0,
        )
        submitted = st.form_submit_button("Update Balance")

    if submitted:
        updated_customer = update_customer_balance(
            int(selected_customer["customer_id"]),
            float(new_balance),
        )
        st.session_state["admin_balance_update_message"] = (
            f"Updated {updated_customer['name']}'s balance to "
            f"{currency(float(updated_customer['balance']))}."
        )
        st.experimental_rerun()

    admin_view = pd.DataFrame(customers)[
        ["customer_id", "name", "username", "balance", "role", "account_status"]
    ]
    admin_view["balance"] = admin_view["balance"].map(currency)
    st.dataframe(admin_view, width="stretch", hide_index=True)


def transaction_page(customer: dict[str, Any]) -> None:
    profile = get_customer_transaction_input(customer["customer_id"])
    st.markdown(
        f"""
        <div class="hero-card">
            <h2 style="margin-bottom:0.2rem;">Real-Time Transaction Screening</h2>
            <p style="margin:0;">
                Customer identity and behavioral features are auto-fetched from the
                banking database. Only the transaction itself is entered manually.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")
    render_customer_snapshot(profile)
    st.write("")
    if customer.get("role") == "admin":
        render_admin_balance_manager()
        st.write("")
    render_pending_otp(customer["customer_id"])
    st.write("")

    with st.form("transaction_form"):
        col1, col2 = st.columns(2)
        with col1:
            amount = st.number_input("Transaction Amount", min_value=1.0, step=100.0)
            merchant_category = st.selectbox("Merchant Category", MERCHANT_CATEGORIES)
            merchant_city = st.selectbox("Merchant City", get_supported_cities())
        with col2:
            payment_method = st.selectbox("Payment Method", PAYMENT_METHODS)
            transaction_type = st.selectbox("Transaction Type", TRANSACTION_TYPES)
            simulate_new_device = st.checkbox("Simulate New Device", value=False)
        submitted = st.form_submit_button("Screen Transaction")

    if submitted:
        current_device_id = (
            f"SIM-{customer['customer_id']}-{datetime.now().strftime('%H%M%S')}"
            if simulate_new_device
            else profile["registered_device_id"]
        )
        device_status = (
            "New Device" if current_device_id != profile["registered_device_id"] else "Known Device"
        )

        transaction_payload = {
            "amount": round(float(amount), 2),
            "merchant_category": merchant_category,
            "merchant_city": merchant_city,
            "payment_method": payment_method,
            "transaction_type": transaction_type,
            "transaction_hour": datetime.now().hour,
            "device_type": profile["device_type"],
            "device_status": device_status,
            "balance_before": profile["balance_before"],
            "customer_average_spending": profile["customer_average_spending"],
            "previous_24hr_transaction_count": profile["previous_24hr_transaction_count"],
            "previous_fraud_history": profile["previous_fraud_history"],
            "customer_city": profile["customer_city"],
        }

        result = assess_transaction(transaction_payload)
        if transaction_payload["amount"] > profile["balance_before"]:
            result["rule_risk"] = 100.0
            result["final_risk_score"] = 100.0
            result["decision"] = "Blocked"
            result["fraud_flag"] = 1

        balance_after = profile["balance_before"]
        if result["decision"] == "Approved":
            balance_after = round(profile["balance_before"] - float(amount), 2)

        save_transaction(
            TransactionContext(
                customer_id=customer["customer_id"],
                amount=transaction_payload["amount"],
                merchant_category=merchant_category,
                merchant_city=merchant_city,
                payment_method=payment_method,
                transaction_type=transaction_type,
                transaction_hour=transaction_payload["transaction_hour"],
                device_type=profile["device_type"],
                device_status=device_status,
                current_device_id=current_device_id,
                balance_before=profile["balance_before"],
                balance_after=balance_after,
                customer_average_spending=profile["customer_average_spending"],
                previous_24hr_transaction_count=profile["previous_24hr_transaction_count"],
                previous_fraud_history=profile["previous_fraud_history"],
                ml_probability=result["ml_probability"],
                rule_risk=result["rule_risk"],
                final_risk_score=result["final_risk_score"],
                decision=result["decision"],
                fraud_flag=result["fraud_flag"],
                reasons=" | ".join(result["reasons"]),
                created_at=result["created_at"],
            )
        )

        st.session_state.last_decision = result
        if result["decision"] == "Approved":
            st.success(f"Transaction approved. Updated balance: {currency(balance_after)}")
        elif result["decision"] == "OTP Verification":
            st.warning("OTP verification required. Balance has not been deducted yet.")
        else:
            st.error("Transaction blocked. Balance remains unchanged.")
        st.rerun()

    render_last_decision()


def dashboard_page(customer: dict[str, Any]) -> None:
    is_admin = customer.get("role") == "admin"
    df = (
        get_dashboard_dataframe()
        if is_admin
        else get_customer_transactions(customer["customer_id"])
    )
    st.markdown(
        """
        <div class="hero-card">
            <h2 style="margin-bottom:0.2rem;">Fraud Monitoring Dashboard</h2>
            <p style="margin:0;">
                Bank-wide transaction outcomes, fraud concentration, and recent alerts.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")

    if df.empty:
        st.info("No transactions are available yet.")
        return

    total_transactions = len(df)
    approved_count = int((df["decision"] == "Approved").sum())
    blocked_count = int((df["decision"] == "Blocked").sum())
    otp_count = int((df["decision"] == "OTP Verification").sum())
    average_risk = round(float(df["final_risk_score"].mean()), 2)

    metrics = st.columns(5)
    metrics[0].metric("Total Transactions", total_transactions)
    metrics[1].metric("Approved", approved_count)
    metrics[2].metric("Blocked", blocked_count)
    metrics[3].metric("Verification Required", otp_count)
    metrics[4].metric("Average Risk", average_risk)

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        risk_distribution = px.histogram(
            df,
            x="final_risk_score",
            nbins=12,
            title="Risk Distribution",
            color_discrete_sequence=["#167d7f"],
        )
        st.plotly_chart(risk_distribution, width="stretch")

        hourly = (
            df.groupby("transaction_hour", as_index=False)["fraud_flag"]
            .mean()
            .rename(columns={"fraud_flag": "fraud_rate"})
        )
        hourly_chart = px.line(
            hourly,
            x="transaction_hour",
            y="fraud_rate",
            markers=True,
            title="Hourly Fraud Trend",
            color_discrete_sequence=["#d64545"],
        )
        st.plotly_chart(hourly_chart, width="stretch")

    with chart_col2:
        merchant_analysis = (
            df.groupby("merchant_category", as_index=False)
            .agg(
                total_transactions=("transaction_id", "count"),
                average_risk=("final_risk_score", "mean"),
            )
            .sort_values("average_risk", ascending=False)
        )
        merchant_chart = px.bar(
            merchant_analysis,
            x="merchant_category",
            y="average_risk",
            color="total_transactions",
            title="Merchant Analysis",
            color_continuous_scale="Tealgrn",
        )
        st.plotly_chart(merchant_chart, width="stretch")

        fraud_rate = (
            df.assign(fraud_rate=df["fraud_flag"] * 100)
            .groupby("decision", as_index=False)["fraud_rate"]
            .mean()
        )
        fraud_rate_chart = px.pie(
            fraud_rate,
            names="decision",
            values="fraud_rate",
            title="Fraud Rate by Decision",
            color="decision",
            color_discrete_map={
                "Approved": "#1f9d6c",
                "OTP Verification": "#d18800",
                "Blocked": "#d64545",
            },
        )
        st.plotly_chart(fraud_rate_chart, width="stretch")

    st.markdown('<div class="section-title">Recent Transactions</div>', unsafe_allow_html=True)
    display_columns = [
        "transaction_id",
    ]
    if is_admin:
        display_columns.extend(
            [
                "name",
                "customer_city",
                "amount",
                "merchant_category",
                "merchant_city",
                "final_risk_score",
                "decision",
                "created_at",
            ]
        )
    else:
        display_columns.extend(
            [
                "amount",
                "merchant_category",
                "merchant_city",
                "final_risk_score",
                "decision",
                "created_at",
            ]
        )
    st.dataframe(df[display_columns], width="stretch", hide_index=True)


def transaction_history_page(customer_id: int) -> None:
    history = get_customer_transactions(customer_id)
    st.markdown(
        """
        <div class="hero-card">
            <h2 style="margin-bottom:0.2rem;">My Transactions</h2>
            <p style="margin:0;">
                Review your latest screening results, risk scores, and triggered rules.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")
    if history.empty:
        st.info("No transactions found for this customer yet.")
        return
    st.dataframe(history, width="stretch", hide_index=True)


def main() -> None:
    apply_global_styles()
    try:
        initialize_state()
    except RuntimeError as exc:
        st.error(str(exc))
        st.stop()

    if st.session_state.authenticated_user_id is None:
        login_page()
        return

    customer = get_customer(st.session_state.authenticated_user_id)
    if customer is None:
        st.session_state.authenticated_user_id = None
        st.error("Customer record was not found. Please log in again.")
        return

    page = sidebar(customer)
    if page == "Transaction Screening":
        transaction_page(customer)
    elif "Dashboard" in page:
        dashboard_page(customer)
    else:
        transaction_history_page(customer["customer_id"])


if __name__ == "__main__":
    main()
