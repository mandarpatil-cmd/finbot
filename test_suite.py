"""Comprehensive test suite for FinBot TF-IDF intent + similarity pipeline.

Runs a collection of tricky, paraphrased, short, typo, multi-word, and out-of-domain
queries against the trained models and prints a compact report:
 - Query
 - Predicted intent & confidence
 - Retrieval similarity (within intent subset or global)
 - Whether fallback triggered (low similarity / low confidence)
 - Answer snippet (truncated)

Usage (PowerShell):
  Set-Location D:\AIcp\AIcp
  $env:FINBOT_DATASET='D:\AIcp\AIcp\data\mutual_fund_faqs_preprocessed.csv'
  D:\AIcp\.venv\Scripts\python.exe test_suite.py

If FINBOT_DATASET is set it will prefer that dataset; otherwise uses faq_dataset.csv.
"""

from __future__ import annotations
import os
import textwrap
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from utils.text_preprocessing import preprocess_text

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
DEFAULT_DATA = os.path.join(PROJECT_ROOT, 'data', 'faq_dataset.csv')
DATA_PATH = os.environ.get('FINBOT_DATASET', DEFAULT_DATA)
MODEL_DIR = os.path.join(PROJECT_ROOT, 'models')

TFIDF_PATH = os.path.join(MODEL_DIR, 'tfidf_vectorizer.pkl')
INTENT_PATH = os.path.join(MODEL_DIR, 'intent_classifier.pkl')

INTENT_CONF_THRESHOLD = 0.60
GLOBAL_THRESHOLD = 0.65
RELAXED_THRESHOLD = 0.55
KEYWORD_THRESHOLD = 0.40
KEYWORDS = ["nav", "sip", "kyc", "mutual fund", "elss", "equity", "debt"]


def load_dataset(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    if 'question' not in df.columns:
        # take first column as fallback
        first_col = df.columns[0]
        df['question'] = df[first_col]
    if 'cleaned' not in df.columns:
        df['cleaned'] = df['question'].astype(str).apply(preprocess_text)
    if 'intent' not in df.columns:
        raise ValueError("Dataset must include an 'intent' column.")
    return df


def load_models():
    tfidf = joblib.load(TFIDF_PATH)
    intent_clf = joblib.load(INTENT_PATH)
    return tfidf, intent_clf


def predict_intent(tfidf, clf, cleaned_text: str):
    vec = tfidf.transform([cleaned_text])
    probs = clf.predict_proba(vec)[0]
    idx = int(np.argmax(probs))
    return clf.classes_[idx], float(probs[idx]), vec


def similarity_within_intent(tfidf, cleaned_query_vec, subset_cleaned: list[str]):
    subset_vecs = tfidf.transform(subset_cleaned)
    sims = cosine_similarity(cleaned_query_vec, subset_vecs)[0]
    best = int(np.argmax(sims))
    return float(sims[best]), best


def global_similarity(tfidf, cleaned_query_vec, all_vecs):
    sims = cosine_similarity(cleaned_query_vec, all_vecs)[0]
    best = int(np.argmax(sims))
    return float(sims[best]), best


def classify_query(query: str, df: pd.DataFrame, tfidf, clf, all_vecs):
    raw = query.strip()
    cleaned = preprocess_text(raw)
    intent, intent_conf, vec = predict_intent(tfidf, clf, cleaned)
    used_path = ""
    answer = None
    similarity = 0.0
    fallback = False

    # Keyword fast path subset search
    q_lower = raw.lower()
    for kw in KEYWORDS:
        if kw in q_lower:
            mask = df['question'].astype(str).str.lower().str.contains(kw, na=False)
            subset_df = df[mask]
            if not subset_df.empty:
                sim_kw, idx_kw = similarity_within_intent(tfidf, vec, subset_df['cleaned'].tolist())
                similarity = sim_kw
                answer = subset_df.iloc[idx_kw]['answer']
                used_path = f"keyword:{kw}"
                if similarity < KEYWORD_THRESHOLD:
                    fallback = True
                return {
                    'query': raw,
                    'intent': intent,
                    'intent_conf': intent_conf,
                    'similarity': similarity,
                    'answer': answer,
                    'path': used_path,
                    'fallback': fallback,
                }

    # Intent-constrained if confident
    if intent_conf >= INTENT_CONF_THRESHOLD and intent in df['intent'].unique():
        subset = df[df['intent'] == intent]
        if not subset.empty:
            sim_local, idx_local = similarity_within_intent(tfidf, vec, subset['cleaned'].tolist())
            similarity = sim_local
            answer = subset.iloc[idx_local]['answer']
            used_path = 'intent'
            if similarity < GLOBAL_THRESHOLD:
                # consider fallback if similarity is poor even though intent is confident
                fallback = similarity < RELAXED_THRESHOLD
            return {
                'query': raw,
                'intent': intent,
                'intent_conf': intent_conf,
                'similarity': similarity,
                'answer': answer,
                'path': used_path,
                'fallback': fallback,
            }

    # Global similarity
    sim_global, idx_global = global_similarity(tfidf, vec, all_vecs)
    similarity = sim_global
    answer = df.iloc[idx_global]['answer']
    used_path = 'global'
    if similarity < RELAXED_THRESHOLD:
        fallback = True

    return {
        'query': raw,
        'intent': intent,
        'intent_conf': intent_conf,
        'similarity': similarity,
        'answer': answer,
        'path': used_path,
        'fallback': fallback,
    }


def truncate_answer(ans: str, width: int = 120) -> str:
    ans = ans.replace('\n', ' ')
    if len(ans) <= width:
        return ans
    return ans[: width - 3] + '...'


def main():
    print(f"📄 Dataset: {DATA_PATH}")
    print(f"🔧 Models: {TFIDF_PATH}, {INTENT_PATH}")
    df = load_dataset(DATA_PATH)
    tfidf, clf = load_models()
    all_vecs = tfidf.transform(df['cleaned'])

    test_queries = [
        # Direct basics
        "what is nav?",
        "define net asset value",
        "nav meaning",
        "how is nav computed",
        "how often is nav published",
        # SIP variations
        "sip returns calculation method",
        "how do i start a sip",
        "is sip risky",
        "increase sip amount mid way",
        # KYC
        "kyc documents",
        "what documents needed for kyc",
        # Redemption / exit
        "how redeem mutual fund units",
        "exit a mutual fund early",
        # Pricing / subscription
        "subscription price meaning",
        "what is redemption price",
        # Performance & ratios
        "holding period return formula",
        "beta calculation requirements",
        # Typos & noise
        "mutul fund defination",
        "retun on sip",
        # Out of domain
        "weather today",
        "tell me a joke",
        # Ambiguous short
        "nav",
        "sip",
        "kyc",
    ]

    results = []
    for q in test_queries:
        r = classify_query(q, df, tfidf, clf, all_vecs)
        results.append(r)

    # Reporting
    print("\n=== Test Results ===")
    fallback_count = 0
    for r in results:
        fallback_mark = "⚠" if r['fallback'] else "✅"
        if r['fallback']:
            fallback_count += 1
        print(textwrap.dedent(f"""
        Query: {r['query']}
          Path: {r['path']} | Intent: {r['intent']} (conf={r['intent_conf']:.2f}) | Similarity={r['similarity']:.3f} {fallback_mark}
          Answer: {truncate_answer(r['answer'])}
        """).strip())

    intent_counts = pd.Series([r['intent'] for r in results]).value_counts()
    print("\nIntent Distribution:")
    for intent, cnt in intent_counts.items():
        print(f"  {intent}: {cnt}")

    print(f"\nFallback responses: {fallback_count} / {len(results)}")
    if fallback_count:
        print("Suggestions:")
        print(" - Consider lowering RELAXED_THRESHOLD slightly or refining keyword list for ultra-short queries.")
        print(" - Add paraphrase variants for questions that fell back into the dataset.")
        print(" - Install SBERT model locally for improved semantic similarity on paraphrased inputs.")

    print("\nNext Steps:")
    print("  1. Review any ⚠ entries to decide if data augmentation is needed.")
    print("  2. Optionally add those queries to dataset with refined intents.")
    print("  3. (Optional) Integrate SBERT to reduce paraphrase fallbacks.")


if __name__ == '__main__':
    main()
