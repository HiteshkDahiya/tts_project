from pathlib import Path
import json
import os
import numpy as np
import faiss
import cohere  # Changed from sentence_transformers
import pdfplumber
from dotenv import load_dotenv

# Load API Key from .env
load_dotenv()

# ===============================
# Paths & Config
# ===============================
DOCS_PATH = Path("docs")
STORE_PATH = Path("vector_store")
STORE_PATH.mkdir(exist_ok=True)

CHUNK_SIZE = 300
CHUNK_OVERLAP = 50
MIN_CHUNK_WORDS = 30

# ===============================
# Initialize Cohere
# ===============================
print("🧠 Initializing Cohere Multilingual v3...")
co = cohere.Client(os.getenv("COHERE_API_KEY"))
EMBED_MODEL = "embed-multilingual-v3.0"

chunks = []
metadata = []

# ===============================
# Extraction Functions
# ===============================
def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    words = text.split()
    step = size - overlap
    result = []
    for i in range(0, len(words), step):
        chunk_words = words[i:i + size]
        if len(chunk_words) >= MIN_CHUNK_WORDS:
            result.append(" ".join(chunk_words))
    return result

def extract_text_from_pdf(pdf_path):
    try:
        text_parts = []
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                if text: text_parts.append(text)
        return "\n\n".join(text_parts) if text_parts else None
    except Exception as e:
        print(f"  ❌ PDF Error {pdf_path.name}: {e}")
        return None

def extract_text_from_txt(txt_path):
    try:
        with open(txt_path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        print(f"  ❌ TXT Error {txt_path.name}: {e}")
        return None

def process_file(file_path, tag):
    if file_path.suffix.lower() == ".pdf":
        text = extract_text_from_pdf(file_path)
    elif file_path.suffix.lower() == ".txt":
        text = extract_text_from_txt(file_path)
    else:
        return False

    if text:
        text_chunks = chunk_text(text)
        for chunk in text_chunks:
            chunks.append(chunk)
            metadata.append({"source": file_path.name, "tag": tag})
        return True
    return False

# ===============================
# Main Processing Logic
# ===============================
print("📥 Scanning docs/ for PDFs and TXTs...")

for item in DOCS_PATH.rglob("*"):
    if item.is_file() and item.suffix.lower() in [".pdf", ".txt"]:
        tag = item.parent.name if item.parent != DOCS_PATH else "general"
        print(f"  Processing [{tag}]: {item.name}")
        process_file(item, tag)

# ===============================
# Build & Save KB (Vector Store)
# ===============================
if not chunks:
    print("❌ No text found. Check your docs folder!")
    exit()

print(f"🧠 Encoding {len(chunks)} chunks with Cohere (1024-dim)...")

# Cohere v3 recommends batching, but for medium KBs we can do it in one or two calls
# We use input_type="search_document" for indexing
response = co.embed(
    texts=chunks,
    model=EMBED_MODEL,
    input_type="search_document",
    embedding_types=['float']
)
embeddings = np.array(response.embeddings.float).astype("float32")

# FAISS Index
# embeddings.shape[1] will be 1024
index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)
faiss.write_index(index, str(STORE_PATH / "index.faiss"))

# Metadata (Includes config so knowledge_base.py knows what model was used)
with open(STORE_PATH / "metadata.json", "w", encoding="utf-8") as f:
    json.dump({
        "chunks": chunks, 
        "metadata": metadata,
        "config": {
            "embedding_model": EMBED_MODEL,
            "dimension": embeddings.shape[1]
        }
    }, f, indent=2)

print(f"✅ KB Built! Saved {len(chunks)} chunks to {STORE_PATH}")