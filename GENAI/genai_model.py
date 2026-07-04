"""
Generative AI Module
Personalized Financial Risk Explanation
Author : Solai
"""

print("="*50)
print("GENERATIVE AI MODULE")
print("="*50)

# Sample outputs from previous modules
applicant = "APP100001"

ml_prediction = "Low Risk"
dl_prediction = "High Risk"
overall = "Medium Risk"
loan_purpose = "Business"

prompt = f"""
You are an AI Financial Assistant.

Applicant ID : {applicant}

Machine Learning Prediction :
{ml_prediction}

Deep Learning Prediction :
{dl_prediction}

Loan Purpose :
{loan_purpose}

Overall Risk :
{overall}

Explain:
1. Why this applicant got this prediction.
2. Mention important factors.
3. Give recommendation.
"""

print("\nGenerated Prompt\n")
print(prompt)

# Simulated AI Response
response = f"""
Applicant {applicant} has an Overall Risk level of {overall}.

Machine Learning predicts {ml_prediction},
whereas Deep Learning predicts {dl_prediction}.

Since both models disagree,
additional verification is recommended.

The applicant requested a loan for {loan_purpose}.

Recommendation:
• Verify financial documents.
• Check repayment history.
• Approve only after manual review.
"""

print("\nAI GENERATED RESPONSE\n")
print(response)

print("="*50)
print("GENAI MODULE COMPLETED")
print("="*50)