"""
Fake News Detection System
==========================
Goal: Create an NLP-based machine learning pipeline that classifies news articles as REAL or FAKE.
This script is structured in the following order:
1. Imports
2. Load Data (with helper to generate mock data if Kaggle files are missing)
3. Preprocessing (NLTK)
4. Vectorize (TF-IDF Vectorizer)
5. Train Models (Logistic Regression & Naive Bayes comparison)
6. Evaluate Models & Plot Confusion Matrices
7. Save Model & Vectorizer
8. Predict Function
9. Example Usage
"""

# ==========================================
# 1. IMPORTS
# ==========================================
import os
import re
import string
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# NLTK imports
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer

# Scikit-learn imports
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

# Ignore warning messages for cleaner output
warnings.filterwarnings('ignore')

# Set aesthetic styling for plots
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

# Download necessary NLTK data files (if not already downloaded)
print("Initializing NLTK resources...")
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)

# ==========================================
# 2. LOAD DATA
# ==========================================
print("Loading WELFake dataset...")
# Load the dataset
df = pd.read_csv('WELFake_Dataset.csv')

# Drop rows where both title and text are NaN
df = df.dropna(subset=['title', 'text'], how='all')

# Fill NaN in title or text with an empty string
df['title'] = df['title'].fillna('')
df['text'] = df['text'].fillna('')

# Combine title and text into a single content column
df['content'] = df['title'] + " " + df['text']

# Shuffle the dataset
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Count distribution
real_count = (df['label'] == 1).sum()
fake_count = (df['label'] == 0).sum()

print(f"Dataset successfully loaded. Total samples: {df.shape[0]} ({real_count} real, {fake_count} fake)")

# ==========================================
# 3. PREPROCESSING
# ==========================================
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    """
    Cleans raw text:
    1. Lowercases the string
    2. Removes punctuation, numbers, and special characters
    3. Tokenizes the text
    4. Removes stopwords
    5. Applies Porter Stemming
    """
    if not isinstance(text, str):
        return ""
    
    # Lowercase
    text = text.lower()
    
    # Remove punctuation, numbers, and special characters using regex
    # Keeps only alphabetic characters and spaces
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Tokenize text
    tokens = word_tokenize(text)
    
    # Remove stopwords and apply stemming
    cleaned_tokens = [stemmer.stem(word) for word in tokens if word not in stop_words]
    
    # Rejoin tokens into a single string
    return " ".join(cleaned_tokens)

print("Starting text preprocessing (lowercasing, tokenizing, removing stopwords, stemming)...")
df['clean_content'] = df['content'].apply(preprocess_text)
print("Preprocessing completed.")

# ==========================================
# 4. VECTORIZE
# ==========================================
print("Splitting dataset into train/test sets...")
# Split data into train/test (80/20, stratified)
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    df['clean_content'], 
    df['label'], 
    test_size=0.2, 
    stratify=df['label'], 
    random_state=42
)

print(f"Training set size: {X_train_raw.shape[0]}")
print(f"Testing set size: {X_test_raw.shape[0]}")

print("Extracting TF-IDF features...")
# Initialize TfidfVectorizer (max_features=5000, ngram_range=(1,2))
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))

# Fit vectorizer on training data and transform train/test sets
X_train = vectorizer.fit_transform(X_train_raw)
X_test = vectorizer.transform(X_test_raw)

print(f"Feature matrix shape: {X_train.shape}")

# ==========================================
# 5. TRAIN MODELS
# ==========================================
print("\nTraining Logistic Regression classifier...")
lr_model = LogisticRegression(random_state=42)
lr_model.fit(X_train, y_train)

print("Training Naive Bayes comparison model...")
nb_model = MultinomialNB()
nb_model.fit(X_train, y_train)

# ==========================================
# 6. EVALUATE MODELS
# ==========================================
def evaluate_model(model, name, X_test, y_test):
    """Predicts, prints evaluation metrics, and returns predicted labels."""
    preds = model.predict(X_test)
    
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds)
    rec = recall_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    
    print(f"\n==========================================")
    print(f"EVALUATION REPORT: {name}")
    print(f"==========================================")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-Score : {f1:.4f}")
    print(f"\nClassification Report:")
    print(classification_report(y_test, preds, target_names=['FAKE', 'REAL']))
    
    return preds

# Evaluate both models
y_pred_lr = evaluate_model(lr_model, "Logistic Regression", X_test, y_test)
y_pred_nb = evaluate_model(nb_model, "Naive Bayes Classifier", X_test, y_test)

# Plot Confusion Matrices
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Logistic Regression Heatmap
cm_lr = confusion_matrix(y_test, y_pred_lr)
sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=['FAKE', 'REAL'], yticklabels=['FAKE', 'REAL'])
axes[0].set_title('Logistic Regression Confusion Matrix')
axes[0].set_ylabel('True Label')
axes[0].set_xlabel('Predicted Label')

# Naive Bayes Heatmap
cm_nb = confusion_matrix(y_test, y_pred_nb)
sns.heatmap(cm_nb, annot=True, fmt='d', cmap='Oranges', ax=axes[1],
            xticklabels=['FAKE', 'REAL'], yticklabels=['FAKE', 'REAL'])
axes[1].set_title('Naive Bayes Confusion Matrix')
axes[1].set_ylabel('True Label')
axes[1].set_xlabel('Predicted Label')

plt.tight_layout()
plot_path = 'confusion_matrices.png'
plt.savefig(plot_path)
print(f"\nConfusion matrices plot saved as '{plot_path}'")

# ==========================================
# 7. SAVE MODEL & VECTORIZER
# ==========================================
# Save the primary/best model (Logistic Regression) and the fitted vectorizer
model_filename = 'logistic_regression_model.joblib'
vectorizer_filename = 'tfidf_vectorizer.joblib'

print(f"\nSaving model and vectorizer...")
joblib.dump(lr_model, model_filename)
joblib.dump(vectorizer, vectorizer_filename)
print(f"Model saved to '{model_filename}'")
print(f"Vectorizer saved to '{vectorizer_filename}'")

# ==========================================
# 8. PREDICT FUNCTION
# ==========================================
def predict_news(text):
    """
    Takes a raw news article string, preprocesses it, 
    vectorizes it using the saved TF-IDF vectorizer, 
    and predicts whether it is REAL or FAKE.
    """
    # Load model and vectorizer (ensuring the function is self-contained)
    loaded_model = joblib.load(model_filename)
    loaded_vectorizer = joblib.load(vectorizer_filename)
    
    # Preprocess
    cleaned = preprocess_text(text)
    
    # Transform to TF-IDF features
    features = loaded_vectorizer.transform([cleaned])
    
    # Predict
    prediction = loaded_model.predict(features)[0]
    
    return "REAL" if prediction == 1 else "FAKE"

# ==========================================
# 9. EXAMPLE USAGE
# ==========================================
if __name__ == "__main__":
    print("\n==========================================")
    print("RUNNING EXAMPLE USAGE TESTS")
    print("==========================================")
    
    sample_real = (
        "Breaking: Space Agency to Launch Next-Gen Space Telescope. "
        "The administration announced final approvals for the launch of the "
        "high-tech observatory next month to examine distant exoplanets."
    )
    
    sample_fake = (
        "URGENT: Secret plants found printing physical money at night. "
        "Underground reports claim mysterious trees have been growing gold "
        "and silver coins inside a local backyard. Officials are baffled!"
    )
    
    print(f"Text 1: '{sample_real}'")
    print(f"Prediction 1: {predict_news(sample_real)}\n")
    
    print(f"Text 2: '{sample_fake}'")
    print(f"Prediction 2: {predict_news(sample_fake)}\n")
