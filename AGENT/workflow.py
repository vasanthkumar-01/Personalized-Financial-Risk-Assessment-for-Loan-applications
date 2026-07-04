"""
Workflow
Author: Solai
"""

from tools import calculate_overall_risk, recommendation


def run_workflow(applicant, ml, dl, nlp):

    overall = calculate_overall_risk(ml, dl)

    rec = recommendation(overall)

    print("\n===================================")
    print("AGENT WORKFLOW")
    print("===================================")

    print("Applicant :", applicant)
    print("Machine Learning :", ml)
    print("Deep Learning :", dl)
    print("NLP :", nlp)
    print("Overall Risk :", overall)
    print("Recommendation :", rec)

    print("===================================")

    return overall