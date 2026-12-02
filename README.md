# 🚀 Base Project for Advanced RAG System

A modular, production-ready **Retrieval-Augmented Generation (RAG)** foundation built with **FastAPI**, **Pinecone**, **Google Generative AI Embeddings**, and **Groq (Llama 3)**. Designed as a clean, extensible starting point for building domain-specific AI knowledge assistants over PDF document collections.

---

## ✨ Key Features

- **Document Ingestion Pipeline**: Automated PDF text extraction and recursive character chunking with configurable chunk sizes and overlap (`backend/loader.py`).
- **Vector Storage & Retrieval**: High-dimensional semantic indexing via Google `embedding-001` (768-dim) and Pinecone with over-fetched candidate deduplication (`backend/embed_store.py`).
- **Grounded LLM Generation**: Low-latency inference powered by Groq (`llama3-70b-8192`) with strict context-grounding prompts and source citations (`backend/chain.py`).
- **Production-Ready REST API**: FastAPI service with Pydantic request/response validation, lazy singleton initialization, CORS middleware, structured logging, and health checks (`backend/app.py`).
- **Environment-Driven Configuration**: Centralized configuration via environment variables with sensible defaults and `.env.example` template (`backend/config.py`).
- **One-Click Cloud Deployment**: Preconfigured `render.yaml` blueprint with health-check probing.

---

## 🛠️ Tech Stack

| Layer | Technology |
| :--- | :--- |
| **API Framework** | FastAPI + Uvicorn |
| **LLM Inference** | Groq (`llama3-70b-8192`) |
| **Embeddings** | Google Generative AI (`models/embedding-001`) |
| **Vector Database** | Pinecone |
| **Document Processing** | PyPDF2 + LangChain Text Splitters |
| **Deployment** | Render (`render.yaml`) |

---

## 📁 Project Structure

```text
base-advanced-rag-system/
├── backend/
│   ├── PDF/                    # Place source PDF documents here
│   │   └── .gitkeep
│   ├── .env.example            # Environment variable template
│   ├── app.py                  # FastAPI server & API endpoints
│   ├── chain.py                # RAG retrieval + generation pipeline
│   ├── config.py               # Centralized environment configuration
│   ├── embed_store.py          # Embedding generation & Pinecone client
│   ├── loader.py               # PDF loading & recursive text splitting
│   ├── main.py                 # CLI for ingestion & pipeline testing
│   └── requirements.txt        # Python dependencies
├── frontend/                   # Reserved for UI client integration
│   └── .gitkeep
├── .gitignore
├── render.yaml                 # Render deployment configuration
└── README.md
```

---

## ⚡ Quick Start

### 1. Clone & Install Dependencies

```bash
git clone <your-repo-url>
cd base-advanced-rag-system/backend
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Copy the example environment file and populate your API keys:

```bash
cp .env.example .env
```

Required variables in `backend/.env`:

```env
PINECONE_API_KEY=your_pinecone_api_key_here
GROQ_API_KEY=your_groq_api_key_here
GOOGLE_API_KEY=your_google_api_key_here
```

### 3. Add Your Documents

Place one or more `.pdf` files inside `backend/PDF/`.

### 4. Ingest Documents & Verify Pipeline

```bash
cd backend

# Ingest all PDFs from backend/PDF/ into Pinecone
python main.py --ingest

# Optional: ingest a specific file and run sample test queries
python main.py --ingest PDF/sample.pdf --test
```

### 5. Start the API Server

```bash
cd backend
python app.py
```

The API will be available at `http://localhost:8000` with interactive OpenAPI docs at `http://localhost:8000/docs`.

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Service metadata and status |
| `GET` | `/health` | Health check endpoint for readiness/liveness probes |
| `POST` | `/query` | Submit a question and receive a grounded answer with source citations |

### Example Request

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the main topics covered in the knowledge base?", "top_k": 3}'
```

### Example Response

```json
{
  "answer": "...",
  "sources": [
    {
      "content": "...",
      "score": 0.89,
      "source": "document.pdf",
      "chunk_id": 4
    }
  ]
}
```

---

## 🔧 Configuration

All settings can be tuned via environment variables (see `backend/.env.example`):

| Variable | Default | Description |
| :--- | :--- | :--- |
| `PINECONE_INDEX_NAME` | `advanced-rag-index` | Target Pinecone index name |
| `PINECONE_ENVIRONMENT` | `gcp-starter` | Pinecone environment region |
| `EMBEDDING_MODEL` | `models/embedding-001` | Google Generative AI embedding model |
| `EMBEDDING_DIMENSION` | `768` | Vector embedding dimension |
| `LLM_MODEL` | `llama3-70b-8192` | Groq chat completion model |
| `LLM_TEMPERATURE` | `0.3` | Sampling temperature for responses |
| `MAX_TOKENS` | `1000` | Maximum tokens generated per response |
| `CHUNK_SIZE` | `1000` | Character length per document chunk |
| `CHUNK_OVERLAP` | `200` | Overlap between consecutive chunks |
| `TOP_K` | `3` | Default number of chunks retrieved |

---

## 🚀 Deployment (Render)

This repository includes a `render.yaml` blueprint configured for Python web services:

1. Connect your repository to [Render](https://render.com/).
2. Render will automatically detect `render.yaml` (`advanced-rag-api`) and configure `/health` probing.
3. Add `PINECONE_API_KEY`, `GROQ_API_KEY`, and `GOOGLE_API_KEY` in the Render dashboard environment settings.
