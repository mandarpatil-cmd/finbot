import os
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from utils.text_preprocessing import preprocess_text

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '.'))
DATA_PATH = os.path.join(PROJECT_ROOT, 'data', 'faq_dataset.csv')
MODEL_DIR = os.path.join(PROJECT_ROOT, 'models')

# Load dataset
df = pd.read_csv(DATA_PATH)
if 'cleaned' not in df.columns:
    df['cleaned'] = df['question'].astype(str).apply(preprocess_text)

# Load models
tfidf = joblib.load(os.path.join(MODEL_DIR, 'tfidf_vectorizer.pkl'))
clf = joblib.load(os.path.join(MODEL_DIR, 'intent_classifier.pkl'))

INTENT_CONF_THRESHOLD = 0.6


def get_response(query: str):
    cleaned = preprocess_text(query)
    vec = tfidf.transform([cleaned])
    probs = clf.predict_proba(vec)[0]
    idx = int(np.argmax(probs))
    intent = clf.classes_[idx]
    conf = float(probs[idx])

    if conf >= INTENT_CONF_THRESHOLD:
        subset = df[df['intent'] == intent]
        if not subset.empty:
            subset_vecs = tfidf.transform(subset['cleaned'])
            sims = cosine_similarity(vec, subset_vecs)[0]
            best = int(np.argmax(sims))
            answer = subset.iloc[best]['answer']
            return answer, intent, conf

    # global fallback
    faq_vecs = tfidf.transform(df['cleaned'])
    sims = cosine_similarity(vec, faq_vecs)[0]
    best = int(np.argmax(sims))
    return df.iloc[best]['answer'], df.iloc[best]['intent'], float(np.max(sims))


if __name__ == '__main__':
    samples = [
        'What is SIP?',
        'How to complete KYC for mutual funds?',
        'Tell me about NAV',
        'How much return can I expect?'
    ]
    for q in samples:
        ans, intent, score = get_response(q)
        print('Q:', q)
        print('-> Intent:', intent, 'Score:', f'{score:.3f}')
        print('-> Answer:', ans)
        print('-' * 60)
