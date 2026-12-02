"""FastAPI application for the Base Project for Advanced RAG System."""

import logging
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from chain import RAGChain
from config import HOST, PORT, TOP_K

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Base Project for Advanced RAG System",
    description="Production-ready Retrieval-Augmented Generation (RAG) API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_rag_chain: Optional[RAGChain] = None


def get_rag_chain() -> RAGChain:
    """Lazily initialize and return the RAGChain singleton."""
    global _rag_chain
    if _rag_chain is None:
        _rag_chain = RAGChain()
    return _rag_chain


class QueryRequest(BaseModel):
    """Request payload for RAG queries."""

    question: str = Field(..., min_length=1, description="User question to answer")
    top_k: int = Field(default=TOP_K, ge=1, le=20, description="Number of chunks to retrieve")


class SourceItem(BaseModel):
    """Citation metadata for a retrieved chunk."""

    content: str
    score: float
    source: str = "unknown"
    chunk_id: Optional[int] = None


class QueryResponse(BaseModel):
    """Response payload containing the generated answer and source citations."""

    answer: str
    sources: List[SourceItem]


@app.get("/")
async def root() -> Dict[str, str]:
    """Root endpoint providing basic service metadata."""
    return {
        "message": "Base Project for Advanced RAG System API",
        "status": "running",
        "docs": "/docs",
    }


@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest) -> QueryResponse:
    """Answer a question using retrieved context from the vector store."""
    try:
        result: Dict[str, Any] = get_rag_chain().query(
            question=request.question,
            k=request.top_k,
        )
        return QueryResponse(
            answer=result["answer"],
            sources=[SourceItem(**src) for src in result["sources"]],
        )
    except Exception as exc:
        logger.exception("Failed to process query")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/health")
async def health_check() -> Dict[str, str]:
    """Health check endpoint for deployment probes."""
    return {"status": "healthy", "service": "advanced-rag-api"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=HOST, port=PORT)
