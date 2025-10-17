import os, faiss, pickle
from sentence_transformers import SentenceTransformer
from PyPDF2 import PdfReader
import docx2txt

model = SentenceTransformer('all-MiniLM-L6-v2')

def extract_text_from_file(file_path):
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        return "".join([page.extract_text() for page in PdfReader(file_path).pages])
    elif ext == ".docx":
        return docx2txt.process(file_path)
    elif ext == ".txt":
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    return ""

def build_index(docs_dir="data/docs", index_dir="data/index"):
    texts, filenames = [], []
    for file in os.listdir(docs_dir):
        text = extract_text_from_file(os.path.join(docs_dir, file))
        if text.strip():
            texts.append(text)
            filenames.append(file)
    embeddings = model.encode(texts)
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    faiss.write_index(index, os.path.join(index_dir, "faiss_index.bin"))
    with open(os.path.join(index_dir, "texts.pkl"), "wb") as f:
        pickle.dump(texts, f)
    print(f"✅ Indexed {len(texts)} documents")

def query_knowledge(query, index_dir="data/index", top_k=3):
    index = faiss.read_index(os.path.join(index_dir, "faiss_index.bin"))
    with open(os.path.join(index_dir, "texts.pkl"), "rb") as f:
        texts = pickle.load(f)
    query_embedding = model.encode([query])
    D, I = index.search(query_embedding, top_k)
    return "\n".join([texts[i] for i in I[0] if i < len(texts)])
