"""
store.py — In-memory vector store with cosine similarity.

Keeps everything local — no external database needed.
Documents and chunks persist only while the server is running.
"""

import math


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class InMemoryStore:
    """Simple in-memory vector store."""

    def __init__(self):
        self._doc_counter = 0
        self._chunks: list[dict] = []  # {"document_id", "content", "embedding"}
        self._documents: list[dict] = []  # {"id", "filename"}

    def add_document(self, filename: str) -> int:
        """Register a document and return its ID."""
        self._doc_counter += 1
        self._documents.append({"id": self._doc_counter, "filename": filename})
        return self._doc_counter

    def add_chunks(self, document_id: int, chunks: list[str], embeddings: list[list[float]]):
        """Store chunks with their embeddings."""
        for chunk, emb in zip(chunks, embeddings):
            self._chunks.append({
                "document_id": document_id,
                "content": chunk,
                "embedding": emb,
            })

    def search(self, query_embedding: list[float], top_k: int = 3) -> list[dict]:
        """
        Find the top-k most similar chunks by cosine similarity.
        Returns list of dicts with 'content' and 'similarity'.
        """
        if not self._chunks:
            return []

        scored = []
        for c in self._chunks:
            sim = _cosine_similarity(query_embedding, c["embedding"])
            scored.append({"content": c["content"], "similarity": sim})

        scored.sort(key=lambda x: x["similarity"], reverse=True)
        return scored[:top_k]


# Module-level singleton
store = InMemoryStore()
