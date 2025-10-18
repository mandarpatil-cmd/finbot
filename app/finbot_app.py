'''import streamlit as st
import pandas as pd
import joblib
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import sys
import os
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
st.set_page_config(page_title="FinBot", page_icon="💬")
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
from sentence_transformers import SentenceTransformer
from typing import Optional

# Ensure utils import
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
try:
    from utils.text_preprocessing import preprocess_text
except Exception:
    from text_preprocessing import preprocess_text

# -----------------------------
# Configs
# -----------------------------
SBERT_MODEL_NAME = "all-MiniLM-L6-v2"
GLOBAL_THRESHOLD = 0.65
RELAXED_THRESHOLD = 0.55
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
    df = pd.read_csv(os.path.join("data", "faq_dataset.csv"))
    df.columns = [c.strip() for c in df.columns]
    if "cleaned" not in df.columns:
        df["cleaned"] = df["question"].astype(str).apply(preprocess_text)

    sbert = SentenceTransformer(SBERT_MODEL_NAME)
    faq_emb = sbert.encode(df["cleaned"].tolist(), convert_to_tensor=True).cpu().numpy()

    intent_index = {}
    if "intent" in df.columns:
        for intent_name, group in df.groupby("intent"):
            texts = group["cleaned"].tolist()
            emb = sbert.encode(texts, convert_to_tensor=True).cpu().numpy()
            intent_index[intent_name] = {"df_idx": group.index.to_list(), "embeddings": emb}

    tfidf = None
    intent_model = None
    try:
        tfidf = joblib.load(os.path.join("models", "tfidf_vectorizer.pkl"))
        intent_model = joblib.load(os.path.join("models", "intent_classifier.pkl"))
    except Exception:
        pass

    return sbert, df, faq_emb, intent_index, tfidf, intent_model

sbert_model, df, faq_embeddings, intent_index, tfidf_model, intent_clf = load_resources()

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
    intent_name, intent_conf = predict_intent_tfidf(user_query)
    threshold = GLOBAL_THRESHOLD - 0.05 if context else GLOBAL_THRESHOLD

    if intent_name and intent_conf >= INTENT_CONF_THRESHOLD and intent_name in intent_index:
        group = intent_index[intent_name]
        user_emb = sbert_model.encode([cleaned_query], convert_to_tensor=True).cpu().numpy().reshape(-1)
        idxs, sims = semantic_search_top(user_emb, group["embeddings"], topk=1)
        best_sim = float(sims[0])
        best_idx = group["df_idx"][int(idxs[0])]
        if best_sim >= threshold:
            ans = df.loc[best_idx, "answer"]
            return make_conversational(ans, intent_name), best_sim, intent_name, intent_conf

    user_emb_g = sbert_model.encode([cleaned_query], convert_to_tensor=True).cpu().numpy().reshape(-1)
    idxs_g, sims_g = semantic_search_top(user_emb_g, faq_embeddings, topk=1)
    best_sim = float(sims_g[0])
    best_idx = int(idxs_g[0])

    if best_sim >= threshold:
        ans = df.loc[best_idx, "answer"]
        intent_name = df.loc[best_idx, "intent"]
        return make_conversational(ans, intent_name), best_sim, intent_name, intent_conf

    if is_finance_query(user_query) and best_sim >= RELAXED_THRESHOLD:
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
st.set_page_config(page_title="FinBot 💬", page_icon="🤖", layout="wide")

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