'''import streamlit as st
import pandas as pd
import joblib
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import sys
import os
st.set_page_config(page_title="FinBot 💬", page_icon="🤖", layout="wide")
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.text_preprocessing import preprocess_text
# -----------------------------
# Load models and data
# -----------------------------
@st.cache_resource
def load_models():
    tfidf = joblib.load("models/tfidf_vectorizer.pkl")
    model = joblib.load("models/intent_classifier.pkl")
    df = pd.read_csv("data/faq_dataset.csv")
    df['cleaned'] = df['question'].apply(preprocess_text)
    faq_vectors = tfidf.transform(df['cleaned'])
    return tfidf, model, df, faq_vectors

tfidf, model, df, faq_vectors = load_models()

# -----------------------------
# Bot Logic
# -----------------------------
def get_bot_response(user_query, threshold=0.6):
    cleaned = preprocess_text(user_query)
    user_vec = tfidf.transform([cleaned])
    
    # Intent prediction
    probs = model.predict_proba(user_vec)[0]
    pred_idx = np.argmax(probs)
    pred_intent = model.classes_[pred_idx]
    confidence = probs[pred_idx]
    
    if confidence >= threshold:
        # Filter by predicted intent and use cosine similarity
        subset = df[df['intent'] == pred_intent]
        subset_vecs = tfidf.transform(subset['cleaned'])
        sims = cosine_similarity(user_vec, subset_vecs)[0]
        best_idx = np.argmax(sims)
        answer = subset.iloc[best_idx]['answer']
        return answer, pred_intent, confidence
    else:
        # Fallback: global similarity search
        sims = cosine_similarity(user_vec, faq_vectors)[0]
        best_idx = np.argmax(sims)
        if sims[best_idx] > 0.4:
            answer = df.iloc[best_idx]['answer']
            intent = df.iloc[best_idx]['intent']
            return answer + " (approximate match)", intent, confidence
        else:
            return "Sorry, I don't know that yet. Please ask about SIP, NAV, KYC, or mutual funds.", None, confidence

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("💬 FinBot – Mutual Fund & Banking Chatbot")

st.write("Ask me about SIPs, mutual funds, NAV, KYC, or account opening!")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

user_input = st.text_input("Type your question here:", key="input")
send = st.button("Send")

if send and user_input:
    st.session_state.chat_history.append(("user", user_input))
    answer, intent, conf = get_bot_response(user_input)
    response = f"{answer}  \n\n*(Intent: {intent}, Confidence: {conf:.2f})*"
    st.session_state.chat_history.append(("bot", response))

for sender, msg in st.session_state.chat_history:
    if sender == "user":
        st.markdown(f"**🧑 You:** {msg}")
    else:
        st.markdown(f"**🤖 FinBot:** {msg}")
        '''
        
        
import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
import joblib
import os
import sys
import random
from datetime import datetime
from sklearn.metrics.pairwise import cosine_similarity
import huggingface_hub as _hf_hub  # compatibility shim for older/newer hf_hub API

# Provide compatibility aliases for APIs expected by some sentence-transformers / transformers
# releases. This avoids import errors when hf_hub surface changed between versions.
if not hasattr(_hf_hub, "cached_download"):
    if hasattr(_hf_hub, "hf_hub_download"):
        _hf_hub.cached_download = _hf_hub.hf_hub_download

if not hasattr(_hf_hub, "list_repo_tree"):
    # newer hf_hub exposes list_repo_files/snapshot functionality; map if available
    if hasattr(_hf_hub, "list_repo_files"):
        _hf_hub.list_repo_tree = _hf_hub.list_repo_files
    elif hasattr(_hf_hub, "ls_repo"):
        _hf_hub.list_repo_tree = _hf_hub.ls_repo

from sentence_transformers import SentenceTransformer
from typing import Optional

# Ensure utils import
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
try:
    from utils.text_preprocessing import preprocess_text
except Exception:
    from text_preprocessing import preprocess_text

# -----------------------------
# Offline / local model support
# -----------------------------
# If FINBOT_OFFLINE=1 is set in the environment we will refuse to download
# models from the internet. Instead, the app will look for a local SBERT
# model under `models/sbert`. This helps run the app fully locally (no
# external downloads) when the required files are available.
FINBOT_OFFLINE = os.environ.get("FINBOT_OFFLINE") == "1"
if FINBOT_OFFLINE:
    # Prevent huggingface/transformers from attempting downloads
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

# -----------------------------
# Configs
# -----------------------------
SBERT_MODEL_NAME = "all-MiniLM-L6-v2"
GLOBAL_THRESHOLD = 0.65
RELAXED_THRESHOLD = 0.50
# Extra relaxed acceptance when a strong domain keyword is present (short queries)
KEYWORD_THRESHOLD = 0.30
INTENT_CONF_THRESHOLD = 0.6
DB_PATH = os.path.join(os.path.dirname(__file__), "..", "chat_history.db")

# -----------------------------
# Init DB with Sessions
# -----------------------------
def init_db(db_path: str = DB_PATH):
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    
    # Chat sessions table
    c.execute('''
        CREATE TABLE IF NOT EXISTS chat_sessions (
            session_id TEXT PRIMARY KEY,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            last_updated DATETIME DEFAULT CURRENT_TIMESTAMP,
            title TEXT
        )
    ''')
    
    # Chat messages table
    c.execute('''
        CREATE TABLE IF NOT EXISTS chat_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            user_query TEXT,
            bot_response TEXT,
            similarity REAL,
            intent TEXT,
            intent_conf REAL,
            FOREIGN KEY (session_id) REFERENCES chat_sessions(session_id)
        )
    ''')
    
    c.execute('''
        CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            user_query TEXT,
            bot_response TEXT,
            feedback TEXT
        )
    ''')
    conn.commit()
    conn.close()

init_db()

# -----------------------------
# Session Management Functions
# -----------------------------
def create_new_session():
    """Create a new chat session and return session_id"""
    session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "INSERT INTO chat_sessions (session_id, title) VALUES (?, ?)",
        (session_id, "New Chat")
    )
    conn.commit()
    conn.close()
    return session_id

def update_session_title(session_id: str, first_query: str):
    """Update session title based on first query"""
    title = first_query[:50] + "..." if len(first_query) > 50 else first_query
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "UPDATE chat_sessions SET title = ?, last_updated = CURRENT_TIMESTAMP WHERE session_id = ?",
        (title, session_id)
    )
    conn.commit()
    conn.close()

def get_all_sessions():
    """Retrieve all chat sessions ordered by last updated"""
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        "SELECT * FROM chat_sessions ORDER BY last_updated DESC",
        conn
    )
    conn.close()
    return df

def get_session_messages(session_id: str):
    """Retrieve all messages for a specific session"""
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        "SELECT * FROM chat_messages WHERE session_id = ? ORDER BY timestamp ASC",
        conn,
        params=(session_id,)
    )
    conn.close()
    return df

def record_message(session_id: str, user_query: str, bot_response: str, 
                   similarity: float, intent: str, intent_conf: float):
    """Record a message in the database"""
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute(
            """INSERT INTO chat_messages 
               (session_id, user_query, bot_response, similarity, intent, intent_conf) 
               VALUES (?, ?, ?, ?, ?, ?)""",
            (session_id, user_query, bot_response, float(similarity), intent, float(intent_conf))
        )
        c.execute(
            "UPDATE chat_sessions SET last_updated = CURRENT_TIMESTAMP WHERE session_id = ?",
            (session_id,)
        )
        conn.commit()
        conn.close()
    except Exception as e:
        st.warning(f"DB logging failed: {e}")

def delete_session(session_id: str):
    """Delete a chat session and all its messages"""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("DELETE FROM chat_messages WHERE session_id = ?", (session_id,))
    c.execute("DELETE FROM chat_sessions WHERE session_id = ?", (session_id,))
    conn.commit()
    conn.close()

# -----------------------------
# Load models & data
# -----------------------------
@st.cache_resource
def load_resources():
    # Resolve project root (one directory above this app folder) and use absolute paths
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    # Allow dataset override via env; otherwise prefer mutual_fund_faqs_preprocessed.csv when present
    env_dataset = os.environ.get("FINBOT_DATASET")
    preferred = os.path.join(project_root, "data", "mutual_fund_faqs_preprocessed.csv")
    fallback = os.path.join(project_root, "data", "faq_dataset.csv")
    data_path = env_dataset if env_dataset else (preferred if os.path.exists(preferred) else fallback)
    df = pd.read_csv(data_path)
    # normalize columns to lowercase for consistency
    df.columns = [c.strip().lower() for c in df.columns]
    if "cleaned" not in df.columns:
        # support alt naming ('query' -> 'question')
        if "question" not in df.columns and "query" in df.columns:
            df["question"] = df["query"]
        df["cleaned"] = df.get("question", df.iloc[:, 0]).astype(str).apply(preprocess_text)

    # Load optional TF-IDF + intent models (if previously trained)
    tfidf = None
    intent_model = None
    # Resolve model paths and report existence for easier debugging when Streamlit's
    # working directory differs from the project root.
    tfidf_path = os.path.join(project_root, "models", "tfidf_vectorizer.pkl")
    intent_path = os.path.join(project_root, "models", "intent_classifier.pkl")
    print(f"DEBUG: TFIDF path={tfidf_path}, exists={os.path.exists(tfidf_path)}")
    print(f"DEBUG: Intent path={intent_path}, exists={os.path.exists(intent_path)}")
    try:
        tfidf = joblib.load(tfidf_path)
        intent_model = joblib.load(intent_path)
    except Exception as e:
        # Print exception to Streamlit logs for diagnosis and continue with None
        print(f"DEBUG: Failed to load TF-IDF/intent models: {e}")
        tfidf = None
        intent_model = None

    # Try to load SBERT: prefer local copy in models/sbert when available.
    local_sbert_path = os.path.join(project_root, "models", "sbert")
    sbert = None
    USE_SBERT = False
    if os.path.isdir(local_sbert_path):
        try:
            sbert = SentenceTransformer(local_sbert_path)
            USE_SBERT = True
        except Exception as e:
            if FINBOT_OFFLINE:
                raise RuntimeError(
                    f"FINBOT_OFFLINE=1 and local SBERT model load failed: {e}\n"
                    "Place a valid SentenceTransformer model in models/sbert to run offline."
                )
    if sbert is None:
        if FINBOT_OFFLINE:
            # If offline and we couldn't load local SBERT, ensure TF-IDF exists
            if tfidf is None:
                raise RuntimeError(
                    "FINBOT_OFFLINE=1 but no local SBERT model found at models/sbert and no TF-IDF model available.\n"
                    "Place models in the `models/` folder or unset FINBOT_OFFLINE."
                )
        else:
            try:
                sbert = SentenceTransformer(SBERT_MODEL_NAME)
                USE_SBERT = True
            except Exception:
                sbert = None
                USE_SBERT = False

    # Prepare FAQ index: either SBERT embeddings (numpy) or TF-IDF vectors (sparse matrix)
    if USE_SBERT and sbert is not None:
        faq_emb = sbert.encode(df["cleaned"].tolist(), convert_to_tensor=True).cpu().numpy()
    else:
        if tfidf is not None:
            faq_emb = tfidf.transform(df["cleaned"].tolist())
        else:
            faq_emb = None

    # Build per-intent index (prefer SBERT embeddings if available, otherwise store TF-IDF text lists)
    intent_index = {}
    if "intent" in df.columns:
        for intent_name, group in df.groupby("intent"):
            texts = group["cleaned"].tolist()
            if USE_SBERT and sbert is not None:
                emb = sbert.encode(texts, convert_to_tensor=True).cpu().numpy()
                intent_index[intent_name] = {"df_idx": group.index.to_list(), "embeddings": emb}
            else:
                intent_index[intent_name] = {"df_idx": group.index.to_list(), "texts": texts}

    return sbert, df, faq_emb, intent_index, tfidf, intent_model, USE_SBERT

sbert_model, df, faq_embeddings, intent_index, tfidf_model, intent_clf, USE_SBERT = load_resources()

# -----------------------------
# Helper Keywords
# -----------------------------
FINANCE_KEYWORDS = {
    "sip", "mutual fund", "nav", "kyc", "investment", "return",
    "returns", "elss", "equity", "debt", "portfolio", "fund",
    "installment", "scheme"
}
CONTINUE_WORDS = ["yes", "yeah", "sure", "ok", "okay", "go on", "continue", "tell me more", "please"]
STOP_WORDS = ["stop", "no", "thanks", "thank you", "that's enough", "enough"]

def is_finance_query(text: str) -> bool:
    txt = text.lower()
    return any(kw in txt for kw in FINANCE_KEYWORDS)

# -----------------------------
# Intent Prediction
# -----------------------------
def predict_intent_tfidf(user_text: str):
    if tfidf_model is None or intent_clf is None:
        return None, 0.0
    cleaned = preprocess_text(user_text)
    vec = tfidf_model.transform([cleaned])
    probs = intent_clf.predict_proba(vec)[0]
    idx = np.argmax(probs)
    return intent_clf.classes_[idx], float(probs[idx])

# -----------------------------
# Semantic Search
# -----------------------------
def semantic_search_top(user_emb: np.ndarray, embeddings: np.ndarray, topk: int = 1):
    sims = cosine_similarity(user_emb.reshape(1, -1), embeddings)[0]
    order = np.argsort(sims)[::-1]
    return order[:topk], sims[order[:topk]]

# -----------------------------
# Conversational Loop Detection
# -----------------------------
def detect_loop_intent(user_text: str):
    t = user_text.lower().strip()
    if any(w in t for w in STOP_WORDS):
        return "stop"
    if any(w in t for w in CONTINUE_WORDS):
        return "continue"
    return None

# -----------------------------
# Bot Core Logic
# -----------------------------
def get_bot_response(user_query: str, context: Optional[list] = None):
    loop_intent = detect_loop_intent(user_query)

    if loop_intent == "stop":
        return "Got it! Glad I could help. Let me know if you'd like to talk about something else.", 0, None, 0.0

    if loop_intent == "continue" and context and len(context) > 0:
        last_intent = context[-1].get("intent")
        if last_intent and last_intent in intent_index:
            related_idx = random.choice(intent_index[last_intent]["df_idx"])
            answer = df.loc[related_idx, "answer"]
            return "Sure! " + answer, 1.0, last_intent, 1.0

    cleaned_query = preprocess_text(user_query)

    # Keyword-focused fast path for very short queries (e.g., "what is nav")
    # This narrows search to FAQs containing the keyword and uses a lower threshold.
    keyword_list = [
        "nav", "sip", "kyc", "mutual fund", "elss", "equity", "debt",
        "redemption", "repurchase", "subscription", "expense ratio", "beta",
        "holding period return", "hpr", "cagr"
    ]
    q_lower = user_query.lower()
    for kw in keyword_list:
        if kw in q_lower:
            mask = df.get("question", df.iloc[:, 0]).astype(str).str.lower().str.contains(kw, na=False)
            subset_df = df[mask]
            if not subset_df.empty:
                if USE_SBERT and sbert_model is not None:
                    user_emb_kw = sbert_model.encode([cleaned_query], convert_to_tensor=True).cpu().numpy().reshape(-1)
                    emb_kw = sbert_model.encode(subset_df["cleaned"].tolist(), convert_to_tensor=True).cpu().numpy()
                    idxs_kw, sims_kw = semantic_search_top(user_emb_kw, emb_kw, topk=1)
                    best_sim_kw = float(sims_kw[0])
                    best_idx_kw = subset_df.index[int(idxs_kw[0])]
                else:
                    if tfidf_model is not None:
                        user_vec_kw = tfidf_model.transform([cleaned_query])
                        subset_vecs_kw = tfidf_model.transform(subset_df["cleaned"].tolist())
                        sims_kw = cosine_similarity(user_vec_kw, subset_vecs_kw)[0]
                        best_local_kw = int(np.argmax(sims_kw))
                        best_sim_kw = float(sims_kw[best_local_kw])
                        best_idx_kw = subset_df.index[best_local_kw]
                    else:
                        best_sim_kw, best_idx_kw = 0.0, None
                if best_idx_kw is not None and best_sim_kw >= KEYWORD_THRESHOLD:
                    ans_kw = df.loc[best_idx_kw, "answer"]
                    intent_kw = df.loc[best_idx_kw, "intent"] if "intent" in df.columns else None
                    return make_conversational(ans_kw, intent_kw), best_sim_kw, intent_kw, 1.0
    intent_name, intent_conf = predict_intent_tfidf(user_query)
    threshold = GLOBAL_THRESHOLD - 0.05 if context else GLOBAL_THRESHOLD

    # First try intent-constrained search
    if intent_name and intent_conf >= INTENT_CONF_THRESHOLD and intent_name in intent_index:
        group = intent_index[intent_name]
        # If SBERT available, use SBERT embeddings for high-quality semantic search
        if USE_SBERT and sbert_model is not None and "embeddings" in group:
            user_emb = sbert_model.encode([cleaned_query], convert_to_tensor=True).cpu().numpy().reshape(-1)
            idxs, sims = semantic_search_top(user_emb, group["embeddings"], topk=1)
            best_sim = float(sims[0])
            best_idx = group["df_idx"][int(idxs[0])]
            if best_sim >= threshold:
                ans = df.loc[best_idx, "answer"]
                return make_conversational(ans, intent_name), best_sim, intent_name, intent_conf
        else:
            # Fall back to TF-IDF similarity within the intent group if TF-IDF model exists
            if tfidf_model is not None and "texts" in group:
                user_vec = tfidf_model.transform([cleaned_query])
                subset_texts = group["texts"]
                subset_vecs = tfidf_model.transform(subset_texts)
                sims = cosine_similarity(user_vec, subset_vecs)[0]
                best_local = int(np.argmax(sims))
                best_sim = float(sims[best_local])
                best_idx = group["df_idx"][best_local]
                if best_sim >= threshold:
                    ans = df.loc[best_idx, "answer"]
                    return make_conversational(ans, intent_name), best_sim, intent_name, intent_conf

    # Global (intent-agnostic) search: try SBERT first, otherwise TF-IDF
    best_sim = 0.0
    best_idx = None
    if USE_SBERT and sbert_model is not None and faq_embeddings is not None:
        user_emb_g = sbert_model.encode([cleaned_query], convert_to_tensor=True).cpu().numpy().reshape(-1)
        idxs_g, sims_g = semantic_search_top(user_emb_g, faq_embeddings, topk=1)
        best_sim = float(sims_g[0])
        best_idx = int(idxs_g[0])
    else:
        if tfidf_model is not None and faq_embeddings is not None:
            user_vec_g = tfidf_model.transform([cleaned_query])
            sims_all = cosine_similarity(user_vec_g, faq_embeddings)[0]
            best_local = int(np.argmax(sims_all))
            best_sim = float(sims_all[best_local])
            best_idx = int(best_local)

    if best_idx is not None and best_sim >= threshold:
        ans = df.loc[best_idx, "answer"]
        intent_name = df.loc[best_idx, "intent"]
        return make_conversational(ans, intent_name), best_sim, intent_name, intent_conf

    if is_finance_query(user_query) and best_idx is not None and best_sim >= RELAXED_THRESHOLD:
        ans = df.loc[best_idx, "answer"]
        intent_name = df.loc[best_idx, "intent"]
        return make_conversational(ans, intent_name), best_sim, intent_name, intent_conf

    fallback = (
        "Hmm, I'm not entirely sure about that. "
        "You can ask me about SIPs, NAV, KYC, mutual funds, or account opening."
    )
    return fallback, best_sim, intent_name, intent_conf

# -----------------------------
# Conversational Style Wrapper
# -----------------------------
def make_conversational(answer: str, intent: Optional[str] = None) -> str:
    openings = [
        "Here's what I found: ",
        "Good question! ",
        "Sure! Let me explain: ",
        "That's a great query — ",
        "Absolutely! ",
    ]
    follow_ups = {
        "sip_query": "Would you like me to explain how SIP returns are calculated?",
        "sip_basic": "Would you like to know how to start a SIP?",
        "fund_basic": "Would you like to know how mutual funds are managed?",
        "nav_query": "Do you want me to explain how NAV affects your investment?",
        "risk_query": "Should I tell you how to manage mutual fund risks?",
        "kyc_query": "Would you like to know what documents are required for KYC?",
        "kyc_basic": "Should I explain the KYC verification process?",
        "account_query": "Would you like to know the steps to open an account?",
        "investment_query": "Should I explain different investment options available?",
        "return_query": "Would you like to understand how returns are calculated?",
    }
    reply = random.choice(openings) + answer
    if intent and intent in follow_ups:
        reply += "\n\n💡 " + follow_ups[intent]
    return reply

# -----------------------------
# Streamlit UI
# -----------------------------

# Initialize session state
if "current_session_id" not in st.session_state:
    st.session_state.current_session_id = create_new_session()
if "messages" not in st.session_state:
    st.session_state.messages = []
if "context" not in st.session_state:
    st.session_state.context = []

# Sidebar
with st.sidebar:
    st.title("💬 FinBot Chat History")
    
    # New Chat Button
    if st.button("➕ New Chat", use_container_width=True):
        st.session_state.current_session_id = create_new_session()
        st.session_state.messages = []
        st.session_state.context = []
        st.rerun()
    
    st.markdown("---")
    
    # Display all sessions
    sessions_df = get_all_sessions()
    
    if not sessions_df.empty:
        st.subheader("Recent Conversations")
        for idx, row in sessions_df.iterrows():
            session_id = row['session_id']
            title = row['title']
            is_current = session_id == st.session_state.current_session_id
            
            col1, col2 = st.columns([4, 1])
            
            with col1:
                if st.button(
                    f"{'🟢 ' if is_current else ''}{title}",
                    key=f"session_{session_id}",
                    use_container_width=True,
                    type="primary" if is_current else "secondary"
                ):
                    # Load this session
                    st.session_state.current_session_id = session_id
                    messages_df = get_session_messages(session_id)
                    st.session_state.messages = []
                    st.session_state.context = []
                    
                    for _, msg in messages_df.iterrows():
                        st.session_state.messages.append({
                            "user": msg['user_query'],
                            "bot": msg['bot_response']
                        })
                        st.session_state.context.append({
                            "user": msg['user_query'],
                            "bot": msg['bot_response'],
                            "intent": msg['intent']
                        })
                    st.rerun()
            
            with col2:
                if not is_current:
                    if st.button("🗑️", key=f"del_{session_id}"):
                        delete_session(session_id)
                        st.rerun()
    else:
        st.info("No previous chats yet. Start chatting!")
    
    st.markdown("---")
    st.caption("FinBot 🤖 | Smart Financial Assistant")

# Main Chat Area
st.title("💬 FinBot – Mutual Fund & Banking Chatbot")
st.write("Ask me about SIPs, mutual funds, NAV, KYC, or account opening!")
backend_label = "SBERT" if USE_SBERT else ("TF-IDF" if tfidf_model is not None else "Simple")
st.caption(f"Embedding backend: {backend_label} | Offline mode: {'ON' if os.environ.get('FINBOT_OFFLINE')=='1' else 'OFF'}")

# Display chat history
chat_container = st.container()
with chat_container:
    if st.session_state.messages:
        for msg in st.session_state.messages:
            st.markdown(f"**🧑 You:** {msg['user']}")
            st.markdown(f"**🤖 FinBot:** {msg['bot']}")
            st.markdown("---")
    else:
        st.info("👋 Hello! I'm FinBot — ask me anything about finance, mutual funds, or banking.")

# Input area
if "last_processed_input" not in st.session_state:
    st.session_state.last_processed_input = ""

user_input = st.text_input("Type your question here:", placeholder="e.g. What is a SIP?", key="user_input")

if st.button("Send"):
    if user_input and user_input.strip() and user_input != st.session_state.last_processed_input:
        # Get bot response
        answer, sim, intent, conf = get_bot_response(user_input, st.session_state.context)
        
        # Update session title if this is the first message
        if len(st.session_state.messages) == 0:
            update_session_title(st.session_state.current_session_id, user_input)
        
        # Add to messages
        st.session_state.messages.append({"user": user_input, "bot": answer})
        st.session_state.context.append({"user": user_input, "bot": answer, "intent": intent})
        
        # Record in database
        record_message(st.session_state.current_session_id, user_input, answer, sim, intent, conf)
        
        # Mark this input as processed
        st.session_state.last_processed_input = user_input
        
        # Rerun to clear input and show new message
        st.rerun()

st.markdown("---")
st.caption("© 2025 FinBot | Built with ❤️ using Streamlit")