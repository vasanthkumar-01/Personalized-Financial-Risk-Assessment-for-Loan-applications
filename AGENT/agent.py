"""
Main Agent
Author: Solai
"""

from workflow import run_workflow

from config import (
    APPLICANT_ID,
    ML_RESULT,
    DL_RESULT,
    NLP_RESULT
)


print("=" * 50)
print("FINANCIAL RISK ASSESSMENT AGENT")
print("=" * 50)

run_workflow(
    APPLICANT_ID,
    ML_RESULT,
    DL_RESULT,
    NLP_RESULT
)

print("\nAgent Execution Completed Successfully.")