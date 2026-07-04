"""
Deep Learning Model for Loan Default Prediction
Author: Solai
"""

# -----------------------------
# Import Libraries
# -----------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

import os
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

# -----------------------------
# Load Dataset
# -----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "loan_applications.csv")

df = pd.read_csv(DATA_PATH)

print("Dataset Loaded Successfully!")
print("Rows and Columns :", df.shape)

print("\nFirst 5 Rows:")
print(df.head())
# -----------------------------
# Check Missing Values
# -----------------------------
print("\nMissing Values:")
print(df.isnull().sum())

# Fill missing values
df["employment_years"] = df["employment_years"].fillna(df["employment_years"].median())
df["credit_history_years"] = df["credit_history_years"].fillna(df["credit_history_years"].median())
df["savings_balance"] = df["savings_balance"].fillna(df["savings_balance"].median())

print("\nMissing values after preprocessing:")
print(df.isnull().sum())
# -----------------------------
# Encode Categorical Columns
# -----------------------------
label_encoder = LabelEncoder()

categorical_columns = [
    "employment_type",
    "home_ownership",
    "marital_status",
    "loan_purpose"
]

for column in categorical_columns:
    df[column] = label_encoder.fit_transform(df[column])

print("\nCategorical columns encoded successfully!")

# -----------------------------
# Split Features and Target
# -----------------------------
X = df.drop(["default", "applicant_id"], axis=1)
print(X.columns.tolist())
print(len(X.columns))
y = df["default"]

print("Feature Shape :", X.shape)
print("Target Shape :", y.shape)

# -----------------------------
# Feature Scaling
# -----------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Save Scaler
joblib.dump(
    scaler,
    os.path.join(os.path.dirname(__file__), "scaler.pkl")
)

print("Feature Scaling Completed!")
print("Scaler Saved Successfully!")
# -----------------------------
# Train Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Data :", X_train.shape)
print("Testing Data :", X_test.shape)
# -----------------------------
# Build Neural Network
# -----------------------------
model = Sequential()

# Input Layer + Hidden Layer 1
model.add(Dense(64, activation='relu', input_shape=(X_train.shape[1],)))

# Hidden Layer 2
model.add(Dense(32, activation='relu'))

# Hidden Layer 3
model.add(Dense(16, activation='relu'))

# Output Layer
model.add(Dense(1, activation='sigmoid'))

print("\nNeural Network Created Successfully!")

# Display Model Summary
model.summary()
# -----------------------------
# Compile Model
# -----------------------------
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("\nModel Compiled Successfully!")

# -----------------------------
# Train Model
# -----------------------------
history = model.fit(
    X_train,
    y_train,
    epochs=20,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)
# -----------------------------
# Evaluate Model
# -----------------------------
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)

print("\n====================================")
print("Deep Learning Model Evaluation")
print("====================================")
print(f"Test Loss     : {loss:.4f}")
print(f"Test Accuracy : {accuracy:.4f}")
# -----------------------------
# Predictions
# -----------------------------
y_pred = model.predict(X_test)

# Probability -> 0 or 1
y_pred = (y_pred > 0.5).astype(int)

print("\nClassification Report")
print(classification_report(y_test, y_pred))

# -----------------------------
# Confusion Matrix
# -----------------------------
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Default","Default"],
    yticklabels=["No Default","Default"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Deep Learning")

plt.savefig(os.path.join(os.path.dirname(__file__),
                         "deep_confusion_matrix.png"))
plt.show()

print("Confusion Matrix Saved Successfully!")
# -----------------------------
# Accuracy Graph
# -----------------------------
plt.figure(figsize=(8,5))

plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')

plt.title("Training vs Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.savefig(os.path.join(os.path.dirname(__file__),
                         "accuracy_graph.png"))
plt.show()

# -----------------------------
# Loss Graph
# -----------------------------
plt.figure(figsize=(8,5))

plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')

plt.title("Training vs Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.savefig(os.path.join(os.path.dirname(__file__),
                         "loss_graph.png"))
plt.show()

print("Graphs Saved Successfully!")
model.save(os.path.join(os.path.dirname(__file__),
                        "loan_risk_deep_learning.keras"))

print("Deep Learning Model Saved Successfully!")