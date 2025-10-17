import os
import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from PyPDF2 import PdfReader
from docx import Document

# Paths
DOCS_DIR = "docs"
INDEX_DIR = "index"
INDEX_PATH = os.path.join(INDEX_DIR, "faiss_index.bin")
CHUNKS_PATH = os.path.join(INDEX_DIR, "chunks.pkl")

# Create folders if not exist
os.makedirs(INDEX_DIR, exist_ok=True)
os.makedirs(DOCS_DIR, exist_ok=True)

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

def read_txt(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()

def read_pdf(file_path):
    reader = PdfReader(file_path)
    return " ".join([page.extract_text() for page in reader.pages if page.extract_text()])

def read_docx(file_path):
    doc = Document(file_path)
    return " ".join([p.text for p in doc.paragraphs])

def chunk_text(text, chunk_size=500):
    words = text.split()
    return [" ".join(words[i:i + chunk_size]) for i in range(0, len(words), chunk_size)]

def build_index():
    all_chunks = []
    all_embeddings = []

    for file in os.listdir(DOCS_DIR):
        file_path = os.path.join(DOCS_DIR, file)
        print(f"Processing: {file}")

        if file.endswith(".txt"):
            text = read_txt(file_path)
        elif file.endswith(".pdf"):
            text = read_pdf(file_path)
        elif file.endswith(".docx"):
            text = read_docx(file_path)
        else:
            print(f"Skipping unsupported file: {file}")
            continue

        chunks = chunk_text(text)
        embeddings = model.encode(chunks, show_progress_bar=True)
        all_chunks.extend(chunks)
        all_embeddings.extend(embeddings)

    if not all_chunks:
        print("⚠️ No documents found in 'docs/' folder.")
        return

    all_embeddings = np.array(all_embeddings).astype("float32")

    index = faiss.IndexFlatL2(all_embeddings.shape[1])
    index.add(all_embeddings)

    faiss.write_index(index, INDEX_PATH)
    with open(CHUNKS_PATH, "wb") as f:
        pickle.dump(all_chunks, f)

    print(f"✅ Indexed {len(all_chunks)} chunks from {len(os.listdir(DOCS_DIR))} documents.")
    print(f"📁 Saved FAISS index to {INDEX_PATH}")
    print(f"📁 Saved chunks to {CHUNKS_PATH}")

if __name__ == "__main__":
    build_index()
