"""
NLP Module
Personalized Financial Risk Assessment
Author : Solai
"""

import pandas as pd
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer

print("="*50)
print("NLP MODULE")
print("="*50)

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("loan_applications.csv")

print("\nDataset Loaded Successfully")
print(df.shape)

# -----------------------------
# Select Text Column
# -----------------------------
text_data = df["loan_purpose"].astype(str)

print("\nLoan Purpose Samples")
print(text_data.head())

# -----------------------------
# TF-IDF Vectorization
# -----------------------------
vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english"
)

tfidf_matrix = vectorizer.fit_transform(text_data)

print("\nTF-IDF Completed")

print("Vocabulary Size :", len(vectorizer.vocabulary_))
print("TF-IDF Shape :", tfidf_matrix.shape)

# -----------------------------
# Convert to DataFrame
# -----------------------------
feature_names = vectorizer.get_feature_names_out()

tfidf_df = pd.DataFrame(
    tfidf_matrix.toarray(),
    columns=feature_names
)

print("\nFirst 5 Rows")
print(tfidf_df.head())

# -----------------------------
# Save CSV
# -----------------------------
tfidf_df.to_csv(
    "loan_purpose_tfidf.csv",
    index=False
)

# -----------------------------
# Save Vectorizer
# -----------------------------
with open("tfidf_vectorizer.pkl","wb") as f:
    pickle.dump(vectorizer,f)

print("\nTF-IDF CSV Saved")
print("Vectorizer Saved")

# -----------------------------
# Top Important Words
# -----------------------------
word_scores = tfidf_df.mean().sort_values(ascending=False)

print("\nTop Loan Purpose Keywords")

print(word_scores.head(10))

print("\nNLP Module Completed Successfully")