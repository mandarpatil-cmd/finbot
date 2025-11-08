"""SBERT-enhanced test suite for FinBot.

Evaluates the same set of tricky queries using SBERT embeddings (if available)
and compares with TF-IDF similarity. Falls back gracefully if local SBERT model
is missing. Designed to run offline with FINBOT_OFFLINE=1 when models/sbert exists.

Usage (PowerShell):
  Set-Location D:\AIcp\AIcp
  $env:FINBOT_DATASET='D:\AIcp\AIcp\data\mutual_fund_faqs_preprocessed.csv'
  D:\AIcp\.venv\Scripts\python.exe test_suite_sbert.py

Outputs per query:
  - Path taken (keyword / intent / global)
  - Intent & confidence
  - SBERT similarity (if SBERT available)
  - TF-IDF similarity (for comparison)
  - Fallback marker

Thresholds here are tuned for SBERT cosine space.
"""

from __future__ import annotations
import os
import textwrap
import numpy as np
import pandas as pd
import joblib
from typing import Dict, Any
from sklearn.metrics.pairwise import cosine_similarity

from utils.text_preprocessing import preprocess_text

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
DEFAULT_DATA = os.path.join(PROJECT_ROOT, 'data', 'faq_dataset.csv')
DATA_PATH = os.environ.get('FINBOT_DATASET', DEFAULT_DATA)
MODEL_DIR = os.path.join(PROJECT_ROOT, 'models')
TFIDF_PATH = os.path.join(MODEL_DIR, 'tfidf_vectorizer.pkl')
INTENT_PATH = os.path.join(MODEL_DIR, 'intent_classifier.pkl')
SBERT_DIR = os.path.join(MODEL_DIR, 'sbert')

# SBERT-specific thresholds (cosine similarity)
GLOBAL_THRESHOLD = 0.55
RELAXED_THRESHOLD = 0.45
KEYWORD_THRESHOLD = 0.35
INTENT_CONF_THRESHOLD = 0.60

KEYWORDS = [
    "nav", "sip", "kyc", "mutual fund", "elss", "equity", "debt",
    "redemption", "repurchase", "subscription", "expense ratio", "beta",
    "holding period return", "hpr", "cagr"
]

TEST_QUERIES = [
    # NAV paraphrases
    "what is nav?", "define net asset value", "nav meaning", "how is nav computed", "how often is nav published",
    # SIP variations
    "sip returns calculation method", "how do i start a sip", "is sip risky", "increase sip amount mid way",
    # KYC
    "kyc documents", "what documents needed for kyc",
    # Redemption / exit
    "how redeem mutual fund units", "exit a mutual fund early",
    # Pricing / subscription
    "subscription price meaning", "what is redemption price",
    # Performance & ratios
    "holding period return formula", "beta calculation requirements",
    # Typos & noise
    "mutul fund defination", "retun on sip",
    # Out of domain
    "weather today", "tell me a joke",
    # Ambiguous short
    "nav", "sip", "kyc",
]


def load_dataset(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    if 'question' not in df.columns:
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


def sbert_encode(model, texts):
    return model.encode(texts, convert_to_tensor=True).cpu().numpy()


def semantic_top(user_emb: np.ndarray, emb_matrix: np.ndarray):
    sims = cosine_similarity(user_emb.reshape(1, -1), emb_matrix)[0]
    best = int(np.argmax(sims))
    return best, float(sims[best])


def classify_query(query: str, df: pd.DataFrame, tfidf, intent_clf, sbert_model, sbert_embeddings, intent_emb_index: Dict[str, Any]):
    raw = query.strip()
    cleaned = preprocess_text(raw)
    intent, intent_conf, tfidf_vec = predict_intent(tfidf, intent_clf, cleaned)
    user_sbert = sbert_encode(sbert_model, [cleaned])[0]

    path = ''
    answer = None
    sim_sbert = 0.0
    sim_tfidf = 0.0
    fallback = False

    # TF-IDF global similarity (for comparison only)
    tfidf_all = tfidf.transform(df['cleaned'])
    sims_tf = cosine_similarity(tfidf_vec, tfidf_all)[0]
    sim_tfidf = float(np.max(sims_tf))

    q_lower = raw.lower()
    for kw in KEYWORDS:
        if kw in q_lower:
            mask = df['question'].astype(str).str.lower().str.contains(kw, na=False)
            subset = df[mask]
            if not subset.empty:
                emb_subset = sbert_encode(sbert_model, subset['cleaned'].tolist())
                best_idx_local, best_sim_local = semantic_top(user_sbert, emb_subset)
                sim_sbert = best_sim_local
                answer = subset.iloc[best_idx_local]['answer']
                path = f'keyword:{kw}'
                fallback = sim_sbert < KEYWORD_THRESHOLD
                return build_result(raw, intent, intent_conf, sim_sbert, sim_tfidf, answer, path, fallback)

    if intent_conf >= INTENT_CONF_THRESHOLD and intent in intent_emb_index:
        emb_group = intent_emb_index[intent]['embeddings']
        best_local, sim_local = semantic_top(user_sbert, emb_group)
        df_idx = intent_emb_index[intent]['df_idx'][best_local]
        sim_sbert = sim_local
        answer = df.loc[df_idx, 'answer']
        path = 'intent'
        # decide fallback based on thresholds
        if sim_sbert < GLOBAL_THRESHOLD:
            fallback = sim_sbert < RELAXED_THRESHOLD
        return build_result(raw, intent, intent_conf, sim_sbert, sim_tfidf, answer, path, fallback)

    # Global search
    best_global, sim_global = semantic_top(user_sbert, sbert_embeddings)
    sim_sbert = sim_global
    answer = df.iloc[best_global]['answer']
    path = 'global'
    if sim_sbert < RELAXED_THRESHOLD:
        fallback = True
    return build_result(raw, intent, intent_conf, sim_sbert, sim_tfidf, answer, path, fallback)


def build_result(query, intent, intent_conf, sim_sbert, sim_tfidf, answer, path, fallback):
    return {
        'query': query,
        'intent': intent,
        'intent_conf': intent_conf,
        'similarity_sbert': sim_sbert,
        'similarity_tfidf': sim_tfidf,
        'answer': answer,
        'path': path,
        'fallback': fallback,
    }


def truncate(ans: str, width: int = 120) -> str:
    ans = ans.replace('\n', ' ')
    return ans if len(ans) <= width else ans[: width - 3] + '...'


def main():
    print(f"📄 Dataset: {DATA_PATH}")
    df = load_dataset(DATA_PATH)
    tfidf, intent_clf = load_models()

    # Load SBERT
    from sentence_transformers import SentenceTransformer
    if not os.path.isdir(SBERT_DIR):
        raise SystemExit("SBERT directory not found at models/sbert. Run model download step first.")
    sbert_model = SentenceTransformer(SBERT_DIR)
    sbert_embeddings = sbert_encode(sbert_model, df['cleaned'].tolist())

    # Build intent embedding index
    intent_emb_index = {}
    for intent_name, group in df.groupby('intent'):
        emb = sbert_encode(sbert_model, group['cleaned'].tolist())
        intent_emb_index[intent_name] = {'df_idx': group.index.to_list(), 'embeddings': emb}

    results = []
    for q in TEST_QUERIES:
        r = classify_query(q, df, tfidf, intent_clf, sbert_model, sbert_embeddings, intent_emb_index)
        results.append(r)

    print("\n=== SBERT Test Results ===")
    fallback_count = 0
    for r in results:
        fallback_mark = "⚠" if r['fallback'] else "✅"
        if r['fallback']:
            fallback_count += 1
        print(textwrap.dedent(f"""
        Query: {r['query']}
          Path: {r['path']} | Intent: {r['intent']} (conf={r['intent_conf']:.2f}) | SBERT={r['similarity_sbert']:.3f} | TFIDF={r['similarity_tfidf']:.3f} {fallback_mark}
          Answer: {truncate(r['answer'])}
        """).strip())

    intent_counts = pd.Series([r['intent'] for r in results]).value_counts()
    print("\nIntent Distribution:")
    for intent, cnt in intent_counts.items():
        print(f"  {intent}: {cnt}")

    print(f"\nFallback responses (SBERT): {fallback_count} / {len(results)}")
    print("\nComparison Notes:")
    print(" - SBERT similarities are generally higher for paraphrases; low values suggest data gaps.")
    print(" - Review queries still marked ⚠ for potential dataset augmentation (add paraphrase rows).")
    print(" - If many TF-IDF similarities are near zero while SBERT picks an answer, semantic layer is helping.")

    print("\nNext Steps:")
    print("  1. Augment dataset with failing paraphrases (fallbacks).")
    print("  2. Consider dynamic thresholds based on query length.")
    print("  3. Optional: add evaluation metrics export (CSV) for tracking improvements over time.")


if __name__ == '__main__':
    main()
