from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List
import faiss
from sentence_transformers import SentenceTransformer
import anthropic
import os
import uvicorn

# ===== CONFIG =====

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
if not ANTHROPIC_API_KEY:
    raise ValueError("ANTHROPIC_API_KEY environment variable must be set")

TEXT_FILE = "The Land of Little Rain, by Mary Austin.txt"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
CHUNK_SIZE = 300
CHUNK_OVERLAP = 50
TOP_K = 5

client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

# ===== FASTAPI SETUP =====

app = FastAPI(title="Mini RAG ChatGPT")

# ===== GLOBAL STATE =====

chunks: List[str] = []
model: SentenceTransformer = None
index: faiss.IndexFlatIP = None

# ===== LOAD AND CHUNK TEXT =====

def load_and_chunk_text(file_path: str, chunk_size: int, overlap: int) -> List[str]:
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Text file not found: {file_path}")
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()
    words = text.split()
    result = []
    step = chunk_size - overlap
    for i in range(0, len(words), step):
        chunk = " ".join(words[i:i + chunk_size])
        result.append(chunk)
    return result

# ===== STARTUP EVENT =====

@app.on_event("startup")
def startup():
    global chunks, model, index

    chunks = load_and_chunk_text(TEXT_FILE, CHUNK_SIZE, CHUNK_OVERLAP)
    print(f"Loaded {len(chunks)} chunks from {TEXT_FILE}")

    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    chunk_embeddings = model.encode(chunks, convert_to_numpy=True, show_progress_bar=True)

    # Normalize embeddings for cosine similarity
    faiss.normalize_L2(chunk_embeddings)

    dim = chunk_embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # Inner Product on normalized vectors = Cosine Similarity
    index.add(chunk_embeddings)
    print(f"FAISS index created with {index.ntotal} vectors")

# ===== RETRIEVAL FUNCTION =====

def retrieve_top_k(query: str, top_k: int = TOP_K) -> List[str]:
    query_embedding = model.encode([query], convert_to_numpy=True)
    # Normalize query embedding to match document embeddings
    faiss.normalize_L2(query_embedding)
    distances, indices = index.search(query_embedding, top_k)
    results = [chunks[i] for i in indices[0]]
    return results

# ===== GENERATE ANSWER =====

def generate_answer(query: str) -> str:
    try:
        retrieved_chunks = retrieve_top_k(query)
        context = "\n".join(retrieved_chunks)

        prompt = f"""Answer the question using ONLY the context below.
If the answer is not present in the context say "I don't know".

Context:
{context}

Question: {query}

Answer:"""

        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )

        return response.content[0].text.strip()

    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"generate_answer failed: {exc}") from exc

# ===== REQUEST MODEL =====

class Query(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)

# ===== API ENDPOINT =====

@app.post("/ask")
def ask_question(query: Query):
    try:
        answer = generate_answer(query.question)
        return {"question": query.question, "answer": answer}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"ask_question failed: {exc}") from exc

# ===== ENTRY POINT =====
if __name__ == "__main__":
    uvicorn.run("rag_system:app", host="0.0.0.0", port=8000, reload=True)