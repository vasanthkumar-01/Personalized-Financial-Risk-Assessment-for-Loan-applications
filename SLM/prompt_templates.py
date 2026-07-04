"""
SLM Prompt Templates
Personalized Financial Risk Assessment
Author : Solai
"""

# ----------------------------------------
# Loan Approval Template
# ----------------------------------------

APPROVED_TEMPLATE = """
==========================================
PERSONALIZED FINANCIAL RISK REPORT
==========================================

Applicant ID : {applicant_id}

Overall Prediction :
APPROVED

Machine Learning Result :
{ml_prediction}

Deep Learning Result :
{dl_prediction}

Loan Purpose :
{loan_purpose}

Reason :
{reason}

Recommendation :
The applicant has a good financial profile.
Loan can be approved with normal verification.

==========================================
"""

# ----------------------------------------
# Loan Rejected Template
# ----------------------------------------

REJECTED_TEMPLATE = """
==========================================
PERSONALIZED FINANCIAL RISK REPORT
==========================================

Applicant ID : {applicant_id}

Overall Prediction :
HIGH RISK

Machine Learning Result :
{ml_prediction}

Deep Learning Result :
{dl_prediction}

Loan Purpose :
{loan_purpose}

Reason :
{reason}

Recommendation :
The applicant has high financial risk.
Manual verification or rejection is recommended.

==========================================
"""

# ----------------------------------------
# Medium Risk Template
# ----------------------------------------

MEDIUM_TEMPLATE = """
==========================================
PERSONALIZED FINANCIAL RISK REPORT
==========================================

Applicant ID : {applicant_id}

Overall Prediction :
MEDIUM RISK

Machine Learning Result :
{ml_prediction}

Deep Learning Result :
{dl_prediction}

Loan Purpose :
{loan_purpose}

Reason :
{reason}

Recommendation :
Additional document verification is recommended
before approving the loan.

==========================================
"""