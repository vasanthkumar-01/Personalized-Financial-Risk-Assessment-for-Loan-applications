"""
Small Language Model (SLM)
Rule-Based Risk Assessment
Author : Solai
"""

from prompt_templates import (
    APPROVED_TEMPLATE,
    MEDIUM_TEMPLATE,
    REJECTED_TEMPLATE
)


def generate_risk_report(
        applicant_id,
        ml_prediction,
        dl_prediction,
        loan_purpose):

    # -------------------------------
    # Decision Logic
    # -------------------------------

    if ml_prediction == 0 and dl_prediction == 0:

        reason = (
            "Both Machine Learning and Deep Learning "
            "predict LOW RISK."
        )

        return APPROVED_TEMPLATE.format(
            applicant_id=applicant_id,
            ml_prediction="Low Risk",
            dl_prediction="Low Risk",
            loan_purpose=loan_purpose,
            reason=reason
        )

    elif ml_prediction == 1 and dl_prediction == 1:

        reason = (
            "Both Machine Learning and Deep Learning "
            "predict HIGH RISK."
        )

        return REJECTED_TEMPLATE.format(
            applicant_id=applicant_id,
            ml_prediction="High Risk",
            dl_prediction="High Risk",
            loan_purpose=loan_purpose,
            reason=reason
        )

    else:

        reason = (
            "Machine Learning and Deep Learning "
            "predictions are different."
        )

        return MEDIUM_TEMPLATE.format(
            applicant_id=applicant_id,
            ml_prediction=("High Risk" if ml_prediction else "Low Risk"),
            dl_prediction=("High Risk" if dl_prediction else "Low Risk"),
            loan_purpose=loan_purpose,
            reason=reason
        )


# ------------------------------------
# Test
# ------------------------------------
if __name__ == "__main__":

    report = generate_risk_report(
        applicant_id="APP100001",
        ml_prediction=0,
        dl_prediction=1,
        loan_purpose="Business"
    )

    print(report)