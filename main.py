import subprocess

print("="*60)
print("PERSONALIZED FINANCIAL RISK ASSESSMENT")
print("="*60)

print("\nRunning Machine Learning...")
subprocess.run(["python","ML/ml_pipeline.py"])

print("\nRunning Deep Learning...")
subprocess.run(["python","Deep/deep_learning_model.py"])

print("\nRunning NLP...")
subprocess.run(["python","NLP/nlp_model.py"])

print("\nRunning SLM...")
subprocess.run(["python","SLM/slm_model.py"])

print("\nRunning Report Generator...")
subprocess.run(["python","SLM/risk_report_generator.py"])

print("\nRunning GENAI...")
subprocess.run(["python","GENAI/genai_model.py"])

print("\nRunning AGENT...")
subprocess.run(["python","AGENT/agent.py"])

print("\n"+"="*60)
print("PROJECT EXECUTED SUCCESSFULLY")
print("="*60)