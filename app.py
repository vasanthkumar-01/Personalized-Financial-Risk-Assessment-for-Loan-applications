import streamlit as st
import joblib
import pandas as pd
from tensorflow.keras.models import load_model
import numpy as np

# ==========================
# Load Models
# ==========================

tfidf = joblib.load("tfidf_vectorizer.pkl")

ml_model = joblib.load("logistic_model.pkl")

dl_model = load_model("Deep/loan_risk_deep_learning.keras")

deep_scaler = joblib.load("Deep/scaler.pkl")

# ==========================
# Page Settings
# ==========================

st.set_page_config(
    page_title="Personalized Financial Risk Assessment",
    page_icon="💰",
    layout="wide"
)

st.title("💰 Personalized Financial Risk Assessment")

st.markdown("---")

st.header("Loan Application Form")

col1, col2 = st.columns(2)

# ==========================
# Left Side Inputs
# ==========================

with col1:

    age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=30
    )

    income = st.number_input(
        "Annual Income",
        min_value=10000,
        max_value=1000000,
        value=50000
    )

    employment_years = st.number_input(
        "Employment Years",
        min_value=0,
        max_value=40,
        value=5
    )

    dependents = st.number_input(
        "Number of Dependents",
        min_value=0,
        max_value=10,
        value=1
    )

    credit_score = st.number_input(
        "Credit Score",
        min_value=300,
        max_value=900,
        value=700
    )

    credit_history = st.number_input(
        "Credit History Years",
        min_value=0,
        max_value=40,
        value=5
    )

    existing_loans = st.number_input(
        "Existing Loans",
        min_value=0,
        max_value=10,
        value=1
    )

    late_payments = st.number_input(
        "Late Payments",
        min_value=0,
        max_value=50,
        value=0
    )

# ==========================
# Right Side Inputs
# ==========================

with col2:

    dti = st.number_input(
        "DTI Ratio",
        min_value=0.0,
        max_value=1.0,
        value=0.30
    )

    savings = st.number_input(
        "Savings Balance",
        min_value=0,
        max_value=1000000,
        value=50000
    )

    loan_amount = st.number_input(
        "Loan Amount",
        min_value=10000,
        max_value=1000000,
        value=200000
    )

    loan_term = st.selectbox(
        "Loan Term (Months)",
        [12, 24, 36, 48, 60, 84]
    )

    employment = st.selectbox(
        "Employment Type",
        [
            "Permanent",
            "Contract",
            "Self Employed"
        ]
    )

    home = st.selectbox(
        "Home Ownership",
        [
            "Own",
            "Rent",
            "Mortgage"
        ]
    )

    marital = st.selectbox(
        "Marital Status",
        [
            "Single",
            "Married",
            "Divorced"
        ]
    )

    purpose = st.selectbox(
        "Loan Purpose",
        [
            "Business",
            "Education",
            "Medical",
            "Auto",
            "Debt Consolidation",
            "Home Improvement"
        ]
    )

    customer_note = st.text_area(
        "Customer Remarks",
        "I need this loan to expand my business."
    )

st.markdown("---")
if st.button("Predict Risk"):

    # -----------------------------
    # Machine Learning Input
    # -----------------------------
    input_data = pd.DataFrame({
        "age": [age],
        "annual_income": [income],
        "employment_years": [employment_years],
        "num_dependents": [dependents],
        "credit_score": [credit_score],
        "credit_history_years": [credit_history],
        "existing_loans": [existing_loans],
        "num_late_payments": [late_payments],
        "dti_ratio": [dti],
        "savings_balance": [savings],
        "loan_amount": [loan_amount],
        "loan_term_months": [loan_term],
        "employment_type": [employment],
        "home_ownership": [home],
        "marital_status": [marital],
        "loan_purpose": [purpose]
    })

    # -----------------------------
    # Feature Engineering
    # -----------------------------
    input_data["loan_to_income_ratio"] = (
        input_data["loan_amount"] /
        input_data["annual_income"]
    )

    input_data["monthly_installment_est"] = (
        input_data["loan_amount"] /
        input_data["loan_term_months"]
    )

    input_data["income_per_dependent"] = (
        input_data["annual_income"] /
        (input_data["num_dependents"] + 1)
    )

    input_data["credit_utilization_proxy"] = (
        input_data["existing_loans"] /
        (input_data["credit_history_years"] + 1)
    )

    input_data["is_young_borrower"] = (
        input_data["age"] < 25
    ).astype(int)

    input_data["savings_to_loan_ratio"] = (
        input_data["savings_balance"] /
        (input_data["loan_amount"] + 1)
    )

    # -----------------------------
    # Machine Learning Prediction
    # -----------------------------
    prediction = ml_model.predict(input_data)
    prob = ml_model.predict_proba(input_data)[0][1]

    # -----------------------------
    # Deep Learning Input
    # -----------------------------
    dl_input = pd.DataFrame({
        "age": [age],
        "annual_income": [income],
        "employment_type": [0],
        "employment_years": [employment_years],
        "home_ownership": [0],
        "marital_status": [0],
        "num_dependents": [dependents],
        "credit_score": [credit_score],
        "credit_history_years": [credit_history],
        "existing_loans": [existing_loans],
        "num_late_payments": [late_payments],
        "dti_ratio": [dti],
        "savings_balance": [savings],
        "loan_amount": [loan_amount],
        "loan_term_months": [loan_term],
        "loan_purpose": [0]
    })

    dl_input = deep_scaler.transform(dl_input)

    dl_prediction = dl_model.predict(
        dl_input,
        verbose=0
    )

    if dl_prediction[0][0] > 0.5:
        dl_result = "HIGH RISK"
    else:
        dl_result = "LOW RISK"
    if dl_prediction[0][0] > 0.5:
        dl_result = "HIGH RISK"
    else:
        dl_result = "LOW RISK"

    # ------------------------------
    # Prediction Result
    # ------------------------------

    st.subheader("Prediction Result")

    st.metric(
        "Risk Probability",
        f"{prob*100:.2f}%"
    )

    st.progress(float(prob))

    st.write("### Machine Learning Model")

    if prediction[0] == 1:
        st.error("🔴 HIGH RISK")
    else:
        st.success("🟢 LOW RISK")

    st.write("### Deep Learning Model")

    if dl_result == "HIGH RISK":
        st.error("🔴 HIGH RISK")
    else:
        st.success("🟢 LOW RISK")

    # ------------------------------
    # Overall Decision
    # ------------------------------

    if prediction[0] == 1 or dl_result == "HIGH RISK":
        st.error("🔴 Overall Risk : HIGH RISK")
        st.warning("Recommendation : Manual Verification Required")
    else:
        st.success("🟢 Overall Risk : LOW RISK")
        st.info("Recommendation : Loan Can Be Approved")

    # ------------------------------
    # Applicant Summary
    # ------------------------------

    st.markdown("---")

    st.subheader("Applicant Summary")

    st.write(f"👤 Age : {age}")
    st.write(f"💰 Annual Income : ₹{income:,}")
    st.write(f"🏦 Loan Amount : ₹{loan_amount:,}")
    st.write(f"📌 Loan Purpose : {purpose}")
    st.write(f"💼 Employment : {employment}")
    st.write(f"🏠 Home Ownership : {home}")

    # ------------------------------
    # Customer Remarks
    # ------------------------------

    st.markdown("---")

    st.subheader("Customer Remarks")

    st.write(customer_note)

    text_vector = tfidf.transform([customer_note])

    st.success("✅ NLP Analysis Completed Successfully")

    # ------------------------------
    # Download Report
    # ------------------------------

    st.markdown("---")

    report = f"""
FINANCIAL RISK ASSESSMENT REPORT

Age : {age}
Income : {income}
Loan Amount : {loan_amount}

Risk Probability : {prob*100:.2f}%

Machine Learning Prediction :
{"HIGH RISK" if prediction[0] == 1 else "LOW RISK"}

Deep Learning Prediction :
{dl_result}

Customer Remarks :
{customer_note}
"""

    st.download_button(
        "📄 Download Report",
        report,
        file_name="Financial_Risk_Report.txt"
    )