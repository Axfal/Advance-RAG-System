# 🚀 NexusRAG — Context-Aware Advanced RAG System

A production-ready **Context-Aware Retrieval-Augmented Generation (RAG)** platform combining **FastAPI**, **Pinecone**, **Google Generative AI Embeddings**, **Groq / Google Gemini**, **SQLite-persisted Conversational Memory**, **Smart Query Rewriting**, and a **React + Tailwind CSS v4** studio UI.

Built to handle both **unstructured PDF knowledge bases** and **structured product catalogs** (`products.csv`) with multi-turn follow-up resolution, price/color/model entity extraction, MMR diversity reranking, optional hybrid web search, and real-time Server-Sent Events (SSE) streaming.

---

## ✨ Key Capabilities

### Backend (Senior GenAI & API Architecture)
- **Context-Aware Query Intelligence (`app/services/query_processor.py`)**:
  - Classifies query intent (`price_filter`, `color_filter`, `comparison`, `review`, `recommendation`, `specification`, `general`).
  - Extracts entities (product categories, model numbers, colors, and price ranges like `under 65k` or `between 50k and 80k`).
  - Resolves conversational follow-ups (e.g., `"under 60k"`, `"compare them"`, `"reviews?"`) using tracked session state.
  - Dynamically selects retrieval strategies (MMR diversity reranking vs. Pinecone metadata-filtered similarity search) with progressive fallbacks.
- **Persistent Memory Management (`app/services/memory_manager.py`)**:
  - Thread-safe per-session sliding-window chat history + `ConversationContext` (tracks active products, mentioned models, categories, recent intents, and price filters).
  - Backed by **SQLite** (`backend/data/memory.db`) so conversations survive server restarts.
  - Full RESTful session CRUD (`/api/v1/sessions`).
- **Multi-Source Ingestion (`app/services/document_loader.py` & `vector_store.py`)**:
  - Ingests both **PDF documents** (`backend/PDF/`) and **structured Product CSVs** (`backend/data/products.csv`) into Pinecone.
  - Supports live file uploads (`POST /api/v1/ingest/upload`) directly from the UI.
- **Multi-Provider LLM + SSE Streaming (`app/services/llm_service.py`)**:
  - Supports **Groq** (`llama-3.3-70b-versatile`) and **Google Gemini** (`gemini-2.0-flash`) with real-time token streaming via `/api/v1/query/stream`.
- **Optional Hybrid Web Search (`app/services/web_search.py`)**:
  - Automatically augments reviews, comparisons, or low-confidence local results via Serper when `SERPER_API_KEY` is configured.
- **Production Observability**:
  - Request ID correlation (`X-Request-ID`), process timing (`X-Process-Time-Ms`), `/health` & `/ready` probes, `/api/v1/stats`, and `/api/v1/diagnose`.

### Frontend (`frontend/` — React + Vite + Tailwind CSS v4)
- **Real-Time Streaming Chat** with Markdown + GFM table rendering.
- **Memory & Context Inspector** showing live tracked products, models, price filters, and query-rewrite telemetry.
- **Session Management Sidebar** to switch, create, or delete persisted conversations.
- **Knowledge Base Panel** with drag/select `.pdf`/`.csv` upload, one-click catalog sync, and a searchable **Product Catalog Explorer** modal.
- **Expandable Source Citations** with relevance scores, model badges, prices, and interactive follow-up chips.

---

## 📁 Project Structure

```text
Advanced-RAG-System/
├── backend/
│   ├── app/
│   │   ├── api/
│   │   │   ├── deps.py
│   │   │   ├── routes_chat.py       # /api/v1/query, /query/stream, /analyze
│   │   │   ├── routes_health.py     # /health, /ready, /api/v1/stats, /diagnose
│   │   │   ├── routes_ingest.py     # /api/v1/ingest, /upload, /catalog
│   │   │   └── routes_sessions.py   # /api/v1/sessions CRUD
│   │   ├── core/
│   │   │   ├── config.py            # Centralized typed settings
│   │   │   ├── exceptions.py        # Domain exceptions & handlers
│   │   │   └── logging.py           # Structured logging + request IDs
│   │   ├── models/
│   │   │   └── schemas.py           # Pydantic request/response models
│   │   └── services/
│   │       ├── document_loader.py   # PDF + Product CSV loaders & formatters
│   │       ├── llm_service.py       # Groq & Gemini with streaming
│   │       ├── memory_manager.py    # Thread-safe SQLite session memory
│   │       ├── prompts.py           # Intent-specific prompt templates
│   │       ├── query_processor.py   # Intent, entities, follow-up resolution
│   │       ├── rag_pipeline.py      # Main Context-Aware RAG orchestrator
│   │       ├── vector_store.py      # Pinecone v5+ & MMR reranking
│   │       └── web_search.py        # Optional Serper web search
│   ├── data/
│   │   └── products.csv             # Product catalog dataset
│   ├── PDF/                         # Source PDF documents
│   ├── tests/                       # Pytest unit test suite
│   ├── app.py                       # FastAPI entrypoint
│   ├── cli.py                       # CLI for ingestion & diagnostics
│   ├── .env.example
│   └── requirements.txt
├── frontend/                        # React + Vite + Tailwind CSS v4 UI
│   ├── src/
│   │   ├── components/
│   │   ├── services/api.js
│   │   └── App.jsx
│   └── package.json
├── render.yaml                      # Render deployment blueprint
└── README.md
```

---

## ⚡ Quick Start

### 1. Backend Setup

```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Populate `backend/.env` with your API keys (`PINECONE_API_KEY`, `GROQ_API_KEY`, `GOOGLE_API_KEY`, and optionally `SERPER_API_KEY`).

### 2. Ingest Knowledge Base (CSV & PDFs)

```bash
cd backend
python cli.py --ingest-csv
python cli.py --ingest-pdf
```

### 3. Start the Backend API

```bash
cd backend
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

Interactive OpenAPI docs are available at `http://localhost:8000/docs`.

### 4. Start the Frontend

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser.

---

## 🧪 Running Tests

```bash
python -m pytest backend/tests -v
```
