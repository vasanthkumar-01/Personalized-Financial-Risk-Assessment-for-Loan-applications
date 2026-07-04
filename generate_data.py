"""
Generate a realistic synthetic dataset for Personalized Financial Risk Assessment
for Loan Applications (Level: ML)
"""
import numpy as np
import pandas as pd

np.random.seed(42)
N = 8000

age = np.random.randint(21, 65, N)
income = np.random.lognormal(mean=10.8, sigma=0.5, size=N).astype(int)  # annual income
employment_years = np.clip(np.random.exponential(scale=5, size=N), 0, 40).round(1)
loan_amount = np.random.lognormal(mean=9.5, sigma=0.6, size=N).astype(int)
loan_term_months = np.random.choice([12, 24, 36, 48, 60, 84, 120], N)
credit_score = np.clip(np.random.normal(650, 90, N), 300, 850).astype(int)
existing_loans = np.random.poisson(1.2, N)
credit_history_years = np.clip(np.random.exponential(scale=7, size=N), 0, 35).round(1)
dti_ratio = np.clip(np.random.normal(0.35, 0.15, N), 0.01, 1.2).round(3)  # debt-to-income
num_late_payments = np.random.poisson(1.0, N)
home_ownership = np.random.choice(["RENT", "MORTGAGE", "OWN"], N, p=[0.45, 0.40, 0.15])
employment_type = np.random.choice(
    ["Salaried", "Self-Employed", "Business", "Unemployed"], N, p=[0.55, 0.20, 0.18, 0.07]
)
purpose = np.random.choice(
    ["Debt Consolidation", "Home Improvement", "Education", "Medical", "Business", "Auto", "Other"],
    N, p=[0.30, 0.15, 0.12, 0.10, 0.13, 0.12, 0.08]
)
marital_status = np.random.choice(["Single", "Married", "Divorced"], N, p=[0.42, 0.45, 0.13])
num_dependents = np.random.poisson(0.9, N)
savings_balance = np.clip(np.random.lognormal(mean=8.5, sigma=1.2, size=N), 0, None).astype(int)

# ---- Construct a latent "risk score" that drives default probability ----
risk_logit = (
    -2.6
    -0.015 * (credit_score - 650)
    + 3.2 * dti_ratio
    + 0.35 * num_late_payments
    + 0.18 * existing_loans
    - 0.06 * employment_years
    - 0.000004 * income
    + 0.000007 * loan_amount
    - 0.04 * credit_history_years
    + (employment_type == "Unemployed") * 1.4
    + (employment_type == "Self-Employed") * 0.25
    + (home_ownership == "RENT") * 0.25
    - (home_ownership == "OWN") * 0.30
    + 0.10 * num_dependents
    - 0.000002 * savings_balance
    + np.random.normal(0, 0.6, N)  # noise
)

prob_default = 1 / (1 + np.exp(-risk_logit))
default = (np.random.rand(N) < prob_default).astype(int)

df = pd.DataFrame({
    "applicant_id": [f"APP{100000+i}" for i in range(N)],
    "age": age,
    "annual_income": income,
    "employment_type": employment_type,
    "employment_years": employment_years,
    "home_ownership": home_ownership,
    "marital_status": marital_status,
    "num_dependents": num_dependents,
    "credit_score": credit_score,
    "credit_history_years": credit_history_years,
    "existing_loans": existing_loans,
    "num_late_payments": num_late_payments,
    "dti_ratio": dti_ratio,
    "savings_balance": savings_balance,
    "loan_amount": loan_amount,
    "loan_term_months": loan_term_months,
    "loan_purpose": purpose,
    "default": default
})

# Inject some realistic missing values & light noise (for preprocessing demonstration)
for col, frac in [("employment_years", 0.03), ("savings_balance", 0.02), ("credit_history_years", 0.025)]:
    idx = df.sample(frac=frac, random_state=1).index
    df.loc[idx, col] = np.nan

df.to_csv("loan_applications.csv", index=False)
print("Dataset generated:", df.shape)
print("Default rate:", df["default"].mean().round(3))
print(df.head())
