"""
Risk Report Generator
Author : Solai
"""

import os
from slm_model import generate_risk_report


def save_report(
    applicant_id,
    ml_prediction,
    dl_prediction,
    loan_purpose
):

    # Generate report
    report = generate_risk_report(
        applicant_id=applicant_id,
        ml_prediction=ml_prediction,
        dl_prediction=dl_prediction,
        loan_purpose=loan_purpose
    )

    # Create output folder
    output_folder = "generated_reports"

    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # Output file
    output_file = os.path.join(
        output_folder,
        f"{applicant_id}_report.txt"
    )

    # Save report
    with open(output_file, "w", encoding="utf-8") as file:
        file.write(report)

    print("\n====================================")
    print("Risk Report Generated Successfully")
    print("Saved At :", output_file)
    print("====================================")

    return report


# ----------------------------------------
# Test
# ----------------------------------------
if __name__ == "__main__":

    report = save_report(
        applicant_id="APP100001",
        ml_prediction=0,
        dl_prediction=1,
        loan_purpose="Business"
    )

    print(report)