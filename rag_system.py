from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import anthropic
import os

# ===== CONFIG =====

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
if not ANTHROPIC_API_KEY:
    raise ValueError("ANTHROPIC_API_KEY environment variable must be set")

TEXT_FILE = "The Land of Little Rain, by Mary Austin.txt"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
CHUNK_SIZE = 300
TOP_K = 3

client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

# ===== FASTAPI SETUP =====

app = FastAPI(title="Mini RAG ChatGPT")

# ===== LOAD AND CHUNK TEXT =====

def load_and_chunk_text(file_path: str, chunk_size: int) -> List[str]:
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i+chunk_size])
        chunks.append(chunk)
    return chunks

chunks = load_and_chunk_text(TEXT_FILE, CHUNK_SIZE)
print(f"Loaded {len(chunks)} chunks from {TEXT_FILE}")

# ===== CREATE EMBEDDINGS =====

model = SentenceTransformer(EMBEDDING_MODEL_NAME)
chunk_embeddings = model.encode(chunks, convert_to_numpy=True, show_progress_bar=True)

# ===== CREATE FAISS INDEX =====

dim = chunk_embeddings.shape[1]
index = faiss.IndexFlatL2(dim)
index.add(chunk_embeddings)
print(f"FAISS index created with {index.ntotal} vectors")

# ===== RETRIEVAL FUNCTION =====

def retrieve_top_k(query: str, top_k: int = TOP_K) -> List[str]:
    query_embedding = model.encode([query], convert_to_numpy=True)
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
            max_tokens=200,
            messages=[{"role": "user", "content": prompt}],
        )

        return response.content[0].text.strip()

    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"generate_answer failed: {exc}") from exc

# ===== REQUEST MODEL =====

class Query(BaseModel):
    question: str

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