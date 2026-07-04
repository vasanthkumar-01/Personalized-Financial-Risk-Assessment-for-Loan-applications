"""
Personalized Financial Risk Assessment for Loan Applications
LEVEL: ML - Machine Learning Baseline
======================================================================
Pipeline: Data Preprocessing -> Feature Engineering -> Model Training
          -> Evaluation -> Reporting
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import json

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, roc_curve, classification_report
)

sns.set_style("whitegrid")
RESULTS = {}

# ----------------------------------------------------------------------
# 1. LOAD DATA
# ----------------------------------------------------------------------
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "loan_applications.csv")

df = pd.read_csv(DATA_PATH)
print("Loaded:", df.shape)
print("Missing values:\n", df.isnull().sum()[df.isnull().sum() > 0])

# ----------------------------------------------------------------------
# 2. FEATURE ENGINEERING
# ----------------------------------------------------------------------
df["loan_to_income_ratio"] = (df["loan_amount"] / df["annual_income"]).round(3)
df["monthly_installment_est"] = (df["loan_amount"] / df["loan_term_months"]).round(2)
df["income_per_dependent"] = (df["annual_income"] / (df["num_dependents"] + 1)).round(2)
df["credit_utilization_proxy"] = (df["existing_loans"] / (df["credit_history_years"] + 1)).round(3)
df["is_young_borrower"] = (df["age"] < 25).astype(int)
df["savings_to_loan_ratio"] = (df["savings_balance"] / (df["loan_amount"] + 1)).round(3)

target = "default"
drop_cols = ["applicant_id", target]
X = df.drop(columns=drop_cols)
y = df[target]

numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = X.select_dtypes(include=["object"]).columns.tolist()
print("\nNumeric features:", numeric_features)
print("Categorical features:", categorical_features)

# ----------------------------------------------------------------------
# 3. TRAIN/TEST SPLIT (stratified to preserve class imbalance)
# ----------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
print(f"\nTrain: {X_train.shape}, Test: {X_test.shape}")
print(f"Train default rate: {y_train.mean():.3f}, Test default rate: {y_test.mean():.3f}")

# ----------------------------------------------------------------------
# 4. PREPROCESSING PIPELINE
# ----------------------------------------------------------------------
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])
preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# ----------------------------------------------------------------------
# 5. MODEL TRAINING - Logistic Regression (baseline, interpretable)
# ----------------------------------------------------------------------
log_reg = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))
])
log_reg.fit(X_train, y_train)
y_pred_lr = log_reg.predict(X_test)
y_proba_lr = log_reg.predict_proba(X_test)[:, 1]

# ----------------------------------------------------------------------
# 6. MODEL TRAINING - Random Forest (stronger ensemble baseline)
# ----------------------------------------------------------------------
rf = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=300, max_depth=10, min_samples_leaf=5,
        class_weight="balanced", random_state=42, n_jobs=-1
    ))
])
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
y_proba_rf = rf.predict_proba(X_test)[:, 1]

# ----------------------------------------------------------------------
# 7. EVALUATION
# ----------------------------------------------------------------------
def evaluate(name, y_true, y_pred, y_proba):
    metrics = {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred), 4),
        "recall": round(recall_score(y_true, y_pred), 4),
        "f1_score": round(f1_score(y_true, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_true, y_proba), 4),
    }
    print(f"\n--- {name} ---")
    for k, v in metrics.items():
        print(f"{k}: {v}")
    print(classification_report(y_true, y_pred, target_names=["No Default", "Default"]))
    return metrics

RESULTS["Logistic Regression"] = evaluate("Logistic Regression", y_test, y_pred_lr, y_proba_lr)
RESULTS["Random Forest"] = evaluate("Random Forest", y_test, y_pred_rf, y_proba_rf)

with open("evaluation_metrics.json", "w") as f:
    json.dump(RESULTS, f, indent=2)

# ----------------------------------------------------------------------
# 8. VISUALIZATIONS
# ----------------------------------------------------------------------
# Confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, (name, y_pred) in zip(axes, [("Logistic Regression", y_pred_lr), ("Random Forest", y_pred_rf)]):
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["No Default", "Default"], yticklabels=["No Default", "Default"])
    ax.set_title(f"Confusion Matrix - {name}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=150)
plt.close()

# ROC curves
plt.figure(figsize=(6, 5.5))
for name, y_proba in [("Logistic Regression", y_proba_lr), ("Random Forest", y_proba_rf)]:
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc = roc_auc_score(y_test, y_proba)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")
plt.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Baseline")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("roc_curve.png", dpi=150)
plt.close()

# Feature importance (Random Forest)
ohe = rf.named_steps["preprocess"].named_transformers_["cat"].named_steps["onehot"]
cat_feature_names = ohe.get_feature_names_out(categorical_features)
all_feature_names = np.concatenate([numeric_features, cat_feature_names])
importances = rf.named_steps["model"].feature_importances_
feat_imp = pd.Series(importances, index=all_feature_names).sort_values(ascending=False).head(15)

plt.figure(figsize=(8, 6))
sns.barplot(x=feat_imp.values, y=feat_imp.index, color="#4C72B0")
plt.title("Top 15 Feature Importances - Random Forest")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
plt.close()

feat_imp.to_csv("feature_importance.csv")

# Class distribution
plt.figure(figsize=(5, 4))
df["default"].value_counts().rename({0: "No Default", 1: "Default"}).plot(kind="bar", color=["#55A868", "#C44E52"])
plt.title("Target Class Distribution")
plt.ylabel("Count")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("class_distribution.png", dpi=150)
plt.close()

print("\nAll artifacts saved: evaluation_metrics.json, confusion_matrices.png, roc_curve.png, feature_importance.png, class_distribution.png")
import joblib

joblib.dump(log_reg, "logistic_model.pkl")
joblib.dump(rf, "random_forest_model.pkl")

print("Models Saved Successfully!")
import joblib

joblib.dump(log_reg, "logistic_model.pkl")
joblib.dump(rf, "random_forest_model.pkl")

print("Models Saved Successfully!")
