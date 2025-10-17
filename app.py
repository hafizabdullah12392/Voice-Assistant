import streamlit as st
from core.knowledge import build_index, query_knowledge
from core.brain import process_query
import os
import tempfile

st.set_page_config(page_title="Local Document AI Assistant", page_icon="🧠", layout="wide")

st.title("📚 Local Document AI Assistant")
st.markdown("Upload your PDFs, DOCX, or TXT files and ask anything — all offline!")

uploaded_files = st.file_uploader("Upload documents", type=["pdf", "docx", "txt"], accept_multiple_files=True)

# Directory setup
DOCS_DIR = "data/docs"
INDEX_DIR = "data/index"
os.makedirs(DOCS_DIR, exist_ok=True)
os.makedirs(INDEX_DIR, exist_ok=True)

# --- Step 1: Upload & Save Files ---
if uploaded_files:
    for file in uploaded_files:
        with open(os.path.join(DOCS_DIR, file.name), "wb") as f:
            f.write(file.read())
    st.success(f"✅ Uploaded {len(uploaded_files)} files successfully!")

    if st.button("📘 Build Knowledge Index"):
        build_index(DOCS_DIR, INDEX_DIR)
        st.success("🧠 Documents processed and indexed successfully!")

# --- Step 2: Ask Questions ---
query = st.text_input("💬 Ask something about your documents:")

if query:
    with st.spinner("Thinking..."):
        answer = process_query(query)
    st.write("### 🤖 Assistant’s Answer:")
    st.info(answer)
