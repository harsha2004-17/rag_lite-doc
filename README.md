# RAG Lite: Lightweight Document-Grounded AI

A streamlined Retrieval-Augmented Generation (RAG) system built with **FastAPI**, **pypdf**, and **OpenRouter**. This project enables users to upload PDF documents and ask questions that are answered strictly based on the document's content, preventing AI hallucinations.

## 🚀 How It Works

The system operates in two main phases: **Ingestion** and **Querying**.

### 1. Ingestion Phase (Document Processing)
When a PDF is uploaded:
- **Text Extraction**: The system uses `pypdf` to extract raw text from each page.
- **Chunking**: The extracted text is split into smaller, overlapping segments (500 characters each with 50-character overlap) to preserve context.
- **Vectorization**: Instead of heavy external models, it builds a local **TF-IDF Vocabulary**. Each chunk is converted into a mathematical vector based on word frequency.
- **Storage**: Chunks and their vectors are stored in an **In-memory Vector Store** for rapid similarity searching.

### 2. Querying Phase (Question Answering)
When you ask a question:
- **Question Vectorization**: Your question is converted into a vector using the same local TF-IDF vocabulary.
- **Similarity Search**: The system calculates the **Cosine Similarity** between your question's vector and every document chunk.
- **Context Retrieval**: The top 5 most relevant chunks are selected.
- **LLM Generation**: These chunks are sent to the **NVIDIA Nemotron 3 Nano** model (via OpenRouter) as "Ground Truth" context. The AI is instructed to answer *only* from this data.

---

## 📂 Project Structure & File Analysis

### 1. `main.py` (FastAPI Entry Point)
The orchestrator of the web server. It defines the API surface.
- **Key Lines**:
  ```python
  @app.post("/upload")
  async def upload_document(file: UploadFile = File(...)):
      # Saves PDF to /uploads and triggers ingestion
      result = ingest_document(str(file_path), file.filename)
  
  @app.post("/ask")
  async def ask_question(req: AskRequest):
      # Processes user question and returns grounded answer
      result = ask(req.question)
  ```
- **Lib Use Case**: `FastAPI` (routing), `python-multipart` (file uploads), `Pydantic` (data validation).

### 2. `rag.py` (RAG Orchestration)
The heart of the system. Implements local embeddings and LLM calling logic.
- **Core Logic**: Uses a custom **TF-IDF** implementation (`_build_vocab`, `_embed`) for local "AI-lite" semantics without needing GPU-heavy models.
- **LLM Integration**: Calls OpenRouter directly using `httpx` for maximum control over headers and payloads.
- **Key Lines**:
  ```python
  def _chat(context: str, question: str) -> str:
      # Direct HTTP call to OpenRouter with a strict System Prompt
      resp = httpx.post(OPENROUTER_URL, headers=headers, json=payload)
  ```

### 3. `store.py` (In-memory Vector Store)
A lightweight "database" that lives in RAM while the server is running.
- **Functionality**: Manages the list of documents and chunks. Implements **Cosine Similarity** to rank relevance.
- **Key Lines**:
  ```python
  def _cosine_similarity(a, b):
      dot = sum(x * y for x, y in zip(a, b))
      # Normalizes vector length to find the "angle" between query and content
      return dot / (norm_a * norm_b)
  ```

### 4. `utils.py` (Utilities)
Handles the "boring but essential" text processing.
- **Extraction**: `PdfReader(file_path).pages` extracts text cleanly.
- **Chunking**: A "sliding window" algorithm ensures chunks don't cut off mid-thought.
- **Lib Use Case**: `pypdf`.

### 5. `static/` (Frontend)
- `home.html`: A premium landing page using GSAP-like reveal animations (via IntersectionObserver) and a modern dark-mode aesthetic.
- `index.html`: The functional chat application. Features a dual-theme (light/dark) interface and real-time typing indicators.

---

## 🛠️ Technical Stack

| Category | Technology | Purpose |
| :--- | :--- | :--- |
| **Backend** | FastAPI / Uvicorn | High-performance API server |
| **PDF Processing** | pypdf | Text extraction from PDF files |
| **Vectorization** | Local TF-IDF | Mathematical representation of text |
| **Similarity** | Cosine Similarity | Ranking relevant document sections |
| **LLM Service** | OpenRouter (NVIDIA Nemotron 3 Nano) | Generates grounded responses |
| **Frontend** | Vanilla HTML/CSS/JS | Lightweight, ultra-fast UI |

---

## ⚡ Setup & Installation

1. **Clone the repository**:
   ```bash
   git clone <repo-url>
   cd RAG
   ```

2. **Set up Virtual Environment**:
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Environment Variables**:
   Create a `.env` file or export your OpenRouter key:
   ```bash
   export OPENROUTER_API_KEY="your_api_key_here"
   ```

5. **Run the Server**:
   ```bash
   uvicorn main:app --reload
   ```

Access the app at `http://localhost:8000`.
