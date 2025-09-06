import streamlit as st
import sqlite3
import faiss
from sentence_transformers import SentenceTransformer
import numpy as np
import pandas as pd

# ----------------------
# 1. Setup Embedding Model
# ----------------------
model = SentenceTransformer('all-MiniLM-L6-v2')

# ----------------------
# 2. Create SQLite DB (FAQs)
# ----------------------
def init_db():
    conn = sqlite3.connect("faq.db")
    c = conn.cursor()
    c.execute("CREATE TABLE IF NOT EXISTS faq (id INTEGER PRIMARY KEY, question TEXT, answer TEXT)")
    conn.commit()
    return conn

# ----------------------
# 3. Load Data from CSV
# ----------------------
def load_csv_data(conn, csv_file="faq_dataset.csv"):
    df = pd.read_csv(csv_file)
    data = list(zip(df['question'], df['answer']))
    c = conn.cursor()
    c.execute("SELECT COUNT(*) FROM faq")
    if c.fetchone()[0] == 0:  # Only insert once
        c.executemany("INSERT INTO faq (question, answer) VALUES (?, ?)", data)
        conn.commit()

# ----------------------
# 4. Build Vector Index
# ----------------------
def build_index(conn):
    c = conn.cursor()
    c.execute("SELECT id, question FROM faq")
    rows = c.fetchall()

    ids, questions = zip(*rows)
    embeddings = model.encode(list(questions))

    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings).astype('float32'))
    return index, ids

# ----------------------
# 5. Search Function
# ----------------------
def search(query, conn, index, ids):
    q_emb = model.encode([query])
    D, I = index.search(np.array(q_emb).astype('float32'), k=1)
    best_id = ids[I[0][0]]
    c = conn.cursor()
    c.execute("SELECT answer FROM faq WHERE id=?", (best_id,))
    return c.fetchone()[0]

# ----------------------
# 6. Streamlit UI
# ----------------------
conn = init_db()
load_csv_data(conn, "faq_dataset.csv")  # Load from CSV automatically
index, ids = build_index(conn)

st.title("🤖 AI-Powered FAQ Chatbot")
st.write("Ask me anything from my FAQ knowledge base!")

user_query = st.text_input("Enter your question:")

if user_query:
    answer = search(user_query, conn, index, ids)
    st.success(answer)
