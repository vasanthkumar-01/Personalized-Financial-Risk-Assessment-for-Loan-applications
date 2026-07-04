"""
Agent Tools
Author: Solai
"""

def calculate_overall_risk(ml_result, dl_result):

    if ml_result == dl_result:
        return ml_result

    return "Medium Risk"


def recommendation(overall):

    if overall == "Low Risk":
        return "Loan can be approved."

    elif overall == "Medium Risk":
        return "Manual verification is recommended."

    else:
        return "Reject loan or perform detailed verification."
    