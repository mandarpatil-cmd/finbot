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
import argparse

DEFAULT_DATA_PATH = os.path.join("data", "faq_dataset.csv")
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)


def load_dataset(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # normalize column names to lowercase
    df.columns = [c.strip().lower() for c in df.columns]
    # map alternate column names if needed
    if "question" not in df.columns:
        if "query" in df.columns:
            df["question"] = df["query"]
        elif "questions" in df.columns:
            df["question"] = df["questions"]
        elif "Question" in df.columns:
            # just in case mixed case sneaks in, though we lowercased above
            df["question"] = df["Question"]
    if "answer" not in df.columns and "answers" in df.columns:
        df["answer"] = df["answers"]

    if "intent" not in df.columns:
        raise ValueError("Dataset must contain an 'intent' column to train intent classifier.")

    if "cleaned" not in df.columns:
        if "question" not in df.columns:
            raise ValueError("Dataset must contain a 'question' (or 'query') column.")
        df["cleaned"] = df["question"].astype(str).apply(preprocess_text)
    return df


def main():
    parser = argparse.ArgumentParser(description="Train TF-IDF + intent classifier for FinBot")
    parser.add_argument("--data", dest="data_path", default=os.environ.get("FINBOT_DATASET", DEFAULT_DATA_PATH),
                        help="Path to CSV dataset (default: data/faq_dataset.csv or FINBOT_DATASET env)")
    parser.add_argument("--max_features", type=int, default=5000, help="Max TF-IDF features")
    parser.add_argument("--ngrams", type=int, nargs=2, default=[1, 2], help="ngram range, e.g., 1 2")
    args = parser.parse_args()

    print(f"📄 Using dataset: {args.data_path}")
    df = load_dataset(args.data_path)

    tfidf = TfidfVectorizer(ngram_range=tuple(args.ngrams), max_features=args.max_features)
    X = tfidf.fit_transform(df['cleaned'])
    y = df['intent']

    clf = LogisticRegression(max_iter=2000)
    clf.fit(X, y)

    # save
    joblib.dump(tfidf, os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))
    joblib.dump(clf, os.path.join(MODEL_DIR, "intent_classifier.pkl"))

    print("✅ Trained and saved TF-IDF + intent classifier to /models")


if __name__ == "__main__":
    main()

