"""
Approach 1: Vector (semantic) RAG
Pipeline: load -> chunk -> embed -> FAISS index -> retrieve -> Groq generates answer
"""
import os
import glob

import faiss
import numpy as np
from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

load_dotenv()  # reads GROQ_API_KEY from the .env file
API_KEY = os.getenv("GROQ_API_KEY")
if not API_KEY:
    raise SystemExit("GROQ_API_KEY not found. Create a .env file (see .env.example).")

client = Groq(api_key=API_KEY)
MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")  # change if Groq retires it
CHUNK_SIZE = 150   # words per chunk
OVERLAP = 30       # words shared between neighbouring chunks
TOP_K = 3          # chunks sent to the LLM


# ---------- STEP 1: Load documents ----------
def load_documents(folder="docs"):
    docs = []
    for path in sorted(glob.glob(os.path.join(folder, "*"))):
        name = os.path.basename(path)
        if path.lower().endswith(".txt"):
            text = open(path, encoding="utf-8", errors="ignore").read()
        elif path.lower().endswith(".pdf"):
            text = " ".join((p.extract_text() or "") for p in PdfReader(path).pages)
        else:
            continue
        docs.append((name, text))
    return docs


# ---------- STEP 2: Chunk ----------
def chunk_text(text, size=CHUNK_SIZE, overlap=OVERLAP):
    words = text.split()
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, len(words), step) if words[i:i + size]]


documents = load_documents()
if not documents:
    raise SystemExit("No .txt or .pdf files found in the docs/ folder.")

chunks, sources = [], []
for name, text in documents:
    for c in chunk_text(text):
        chunks.append(c)
        sources.append(name)
print(f"[1-2] Loaded {len(documents)} documents -> {len(chunks)} chunks")

# ---------- STEP 3: Embed + index ----------
embedder = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = embedder.encode(chunks, normalize_embeddings=True, show_progress_bar=False)
index = faiss.IndexFlatIP(embeddings.shape[1])  # inner product = cosine on normalized vectors
index.add(np.array(embeddings, dtype="float32"))
print(f"[3]   Embedded and indexed {index.ntotal} chunks in FAISS")


# ---------- STEP 4: Retrieve ----------
def retrieve(question, k=TOP_K):
    q_emb = embedder.encode([question], normalize_embeddings=True)
    scores, ids = index.search(np.array(q_emb, dtype="float32"), k)
    return [(chunks[i], sources[i], float(s)) for i, s in zip(ids[0], scores[0])]


# ---------- STEP 5: Generate ----------
def answer(question):
    results = retrieve(question)
    print("\n[4] Retrieved chunks:")
    for rank, (text, src, score) in enumerate(results, 1):
        print(f"   #{rank} ({src}, similarity={score:.2f}): {text[:100]}...")

    context = "\n\n".join(f"[{src}] {text}" for text, src, _ in results)
    prompt = (
        "Answer the question using ONLY the context below. "
        "If the answer is not in the context, say \"I don't know based on the documents.\"\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return resp.choices[0].message.content


if __name__ == "__main__":
    print("\nVector RAG ready. Type 'exit' to quit.")
    while True:
        q = input("\nAsk: ").strip()
        if q.lower() in ("exit", "quit"):
            break
        if q:
            print("\n[5] Answer:", answer(q))
