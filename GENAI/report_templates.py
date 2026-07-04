"""
Report Templates
Author : Solai
"""

def generate_report(applicant_id, overall_risk, recommendation):

    report = f"""
==========================================
PERSONALIZED FINANCIAL REPORT
==========================================

Applicant ID : {applicant_id}

Overall Risk :
{overall_risk}

Recommendation :
{recommendation}

==========================================
"""

    return report