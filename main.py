"""
main.py — FastAPI entry point for the RAG backend.

Endpoints:
  POST /upload  — Upload a PDF document for ingestion
  POST /ask     — Ask a question grounded in uploaded documents
"""

import os
import shutil
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from rag import ingest_document, ask

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(
    title="RAG Lite",
    description="Lightweight Retrieval-Augmented Generation backend — Supabase + OpenRouter",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------


class AskRequest(BaseModel):
    question: str


class AskResponse(BaseModel):
    answer: str
    context: list[str]


class UploadResponse(BaseModel):
    document_id: int
    filename: str
    chunks_stored: int


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """Upload a PDF document. It will be chunked, embedded, and stored in Supabase."""

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    # Save uploaded file
    file_path = UPLOAD_DIR / file.filename
    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        result = ingest_document(str(file_path), file.filename)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {e}")

    return UploadResponse(**result)


@app.post("/ask", response_model=AskResponse)
async def ask_question(req: AskRequest):
    """Ask a question. The answer is grounded in uploaded document content."""

    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        result = ask(req.question)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query failed: {e}")

    return AskResponse(**result)


@app.get("/health")
async def health():
    """Health check."""
    return {"status": "ok", "service": "RAG Lite"}


@app.get("/app")
async def chat_app():
    """Serve the chat application."""
    return FileResponse(Path("static/index.html"))


@app.get("/")
async def root():
    """Serve the homepage."""
    return FileResponse(Path("static/home.html"))

