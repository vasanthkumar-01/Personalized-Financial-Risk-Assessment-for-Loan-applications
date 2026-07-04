"""
Prompt Builder
Author : Solai
"""

def build_prompt(applicant_id, ml_result, dl_result, loan_purpose):

    prompt = f"""
You are an AI Financial Assistant.

Applicant ID : {applicant_id}

Machine Learning Prediction :
{ml_result}

Deep Learning Prediction :
{dl_result}

Loan Purpose :
{loan_purpose}

Explain:
1. Risk Level
2. Reason
3. Recommendation
"""

    return prompt