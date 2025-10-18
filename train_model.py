'''import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib
from utils.text_preprocessing import preprocess_text

# 1️⃣ Load dataset
df = pd.read_csv("data/faq_dataset.csv")

# 2️⃣ Preprocess questions
df['cleaned'] = df['question'].apply(preprocess_text)

# 3️⃣ Train TF-IDF + Logistic Regression
tfidf = TfidfVectorizer()
X = tfidf.fit_transform(df['cleaned'])
y = df['intent']

clf = LogisticRegression(max_iter=1000)
clf.fit(X, y)

# 4️⃣ Save models
joblib.dump(tfidf, "models/tfidf_vectorizer.pkl")
joblib.dump(clf, "models/intent_classifier.pkl")

print("✅ Model training complete. Files saved in /models/")'''


import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib
from utils.text_preprocessing import preprocess_text
import os

DATA_PATH = os.path.join("data", "faq_dataset.csv")
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)
if 'cleaned' not in df.columns:
    df['cleaned'] = df['question'].astype(str).apply(preprocess_text)

# ensure intent column exists
if 'intent' not in df.columns:
    raise ValueError("Dataset must contain an 'intent' column to train intent classifier.")

tfidf = TfidfVectorizer(ngram_range=(1,2), max_features=5000)
X = tfidf.fit_transform(df['cleaned'])
y = df['intent']

clf = LogisticRegression(max_iter=2000)
clf.fit(X, y)

# save
joblib.dump(tfidf, os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))
joblib.dump(clf, os.path.join(MODEL_DIR, "intent_classifier.pkl"))

print("✅ Trained and saved TF-IDF + intent classifier to /models")

