"""
rag.py — RAG orchestration: local embeddings + OpenRouter chat (via httpx).

Embeddings: local TF-IDF  |  Chat: OpenRouter API direct calls
"""

import os
import re
import math
import json
from collections import Counter

import httpx
from dotenv import load_dotenv

load_dotenv()

from utils import extract_text_from_pdf, chunk_text
from store import store

# ---------------------------------------------------------------------------
# OpenRouter config
# ---------------------------------------------------------------------------

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "").strip()
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
CHAT_MODEL = "nvidia/nemotron-3-nano-30b-a3b:free"

SYSTEM_PROMPT = (
    "You are a concise document assistant. Rules:\n"
    "1. Answer ONLY from the provided context. Keep answers short — use 2-4 bullet points max.\n"
    "2. Use **bold** for key terms. Be direct, no filler.\n"
    "3. If the question is NOT related to the document context, respond ONLY with:\n"
    '   "🚫 This question is outside the uploaded document. I can only answer questions about the document content."\n'
    "4. If the information is partially available, share what you found and note what's missing."
)

# ---------------------------------------------------------------------------
# Local Embeddings (TF-IDF)
# ---------------------------------------------------------------------------

_vocab: dict[str, int] = {}
_idf: dict[str, float] = {}


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _build_vocab(chunks: list[str]):
    global _vocab, _idf
    n = len(chunks)
    df: dict[str, int] = {}
    all_words: set[str] = set()

    for chunk in chunks:
        words = set(_tokenize(chunk))
        all_words.update(words)
        for w in words:
            df[w] = df.get(w, 0) + 1

    _vocab = {word: idx for idx, word in enumerate(sorted(all_words))}
    _idf = {w: math.log((n + 1) / (c + 1)) + 1 for w, c in df.items()}


def _embed(text: str) -> list[float]:
    if not _vocab:
        return []
    words = _tokenize(text)
    tf = Counter(words)
    total = max(len(words), 1)
    vec = [0.0] * len(_vocab)
    for word, count in tf.items():
        if word in _vocab:
            vec[_vocab[word]] = (count / total) * _idf.get(word, 1.0)
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0:
        vec = [v / norm for v in vec]
    return vec


# ---------------------------------------------------------------------------
# OpenRouter Chat (direct httpx — full control)
# ---------------------------------------------------------------------------


def _chat(context: str, question: str) -> str:
    """Call OpenRouter chat API directly with httpx."""
    if not OPENROUTER_API_KEY:
        return "⚠️ OPENROUTER_API_KEY is not set. Please add it to a .env file in the project root."

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost:8000",
        "X-OpenRouter-Title": "RAG Lite",
    }
    payload = {
        "model": CHAT_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Document context:\n\n{context}\n\n"
                    f"Question: {question}\n\n"
                    "Answer briefly using only the context. Use bullet points."
                ),
            },
        ],
        "temperature": 0.3,
        "max_tokens": 750,
    }

    print(f"\n[RAG] Asking: {question}")
    print(f"[RAG] Context length: {len(context)} chars")
    print(f"[RAG] Model: {CHAT_MODEL}")

    resp = httpx.post(OPENROUTER_URL, headers=headers, json=payload, timeout=60.0)

    print(f"[RAG] OpenRouter status: {resp.status_code}")

    if resp.status_code != 200:
        error_text = resp.text[:300]
        print(f"[RAG] ERROR: {error_text}")
        return f"Error from AI service (HTTP {resp.status_code}). Please try again."

    data = resp.json()

    if "error" in data:
        print(f"[RAG] API Error: {data['error']}")
        return f"AI service error: {data['error'].get('message', 'Unknown error')}"

    answer = data["choices"][0]["message"]["content"]
    print(f"[RAG] Answer received ({len(answer)} chars)")
    return answer


# ---------------------------------------------------------------------------
# Document Ingestion
# ---------------------------------------------------------------------------


def ingest_document(file_path: str, filename: str) -> dict:
    text = extract_text_from_pdf(file_path)
    if not text.strip():
        raise ValueError("Could not extract any text from the PDF.")

    chunks = chunk_text(text)
    if not chunks:
        raise ValueError("No chunks produced from the extracted text.")

    _build_vocab(chunks)
    embeddings = [_embed(c) for c in chunks]

    doc_id = store.add_document(filename)
    store.add_chunks(doc_id, chunks, embeddings)

    print(f"[RAG] Ingested '{filename}': {len(chunks)} chunks, vocab size: {len(_vocab)}")
    return {
        "document_id": doc_id,
        "filename": filename,
        "chunks_stored": len(chunks),
    }


# ---------------------------------------------------------------------------
# Question Answering
# ---------------------------------------------------------------------------


def ask(question: str) -> dict:
    q_embedding = _embed(question)

    if not q_embedding:
        return {
            "answer": "No documents uploaded yet. Please upload a PDF first.",
            "context": [],
        }

    results = store.search(q_embedding, top_k=5)

    if not results:
        return {
            "answer": "No matching content found. Try uploading a document first.",
            "context": [],
        }

    # Build context from top chunks
    context_parts = []
    for i, r in enumerate(results, 1):
        context_parts.append(f"--- Section {i} ---\n{r['content']}")
    context_str = "\n\n".join(context_parts)

    # Call OpenRouter
    answer = _chat(context_str, question)

    return {
        "answer": answer,
        "context": [r["content"] for r in results],
    }
