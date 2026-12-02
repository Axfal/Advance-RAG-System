"""Health, readiness, vector store stats, and retrieval diagnostics endpoints."""

from typing import Any, Dict

from fastapi import APIRouter, Depends, Query
from starlette.concurrency import run_in_threadpool

from app.api.deps import get_pipeline
from app.services.rag_pipeline import RAGPipeline

router = APIRouter(tags=["Health & Diagnostics"])


@router.get("/health")
async def health_check() -> Dict[str, str]:
    """Liveness probe for container orchestrators and Render."""
    return {"status": "healthy", "service": "context-aware-rag-api"}


@router.get("/ready")
async def readiness_check(pipeline: RAGPipeline = Depends(get_pipeline)) -> Dict[str, Any]:
    """Readiness probe reporting configuration status of LLM, Vector Store, and Web Search."""
    llm_ready = pipeline.llm_service.is_configured()
    vector_ready = pipeline.vector_store.is_configured()
    web_ready = pipeline.web_search.is_configured()
    return {
        "status": "ready" if (llm_ready and vector_ready) else "degraded",
        "components": {
            "llm": llm_ready,
            "vector_store": vector_ready,
            "web_search": web_ready,
            "memory_db": bool(pipeline.settings.memory_db_path),
        },
    }


@router.get("/api/v1/stats")
async def system_stats(pipeline: RAGPipeline = Depends(get_pipeline)) -> Dict[str, Any]:
    """Return vector index statistics, session count, and active model config."""
    vector_stats = await run_in_threadpool(pipeline.vector_store.index_stats)
    sessions = pipeline.memory_manager.list_sessions()
    return {
        "version": pipeline.settings.app_version,
        "llm_provider": pipeline.settings.llm_provider,
        "llm_model": pipeline.settings.llm_model,
        "embedding_model": pipeline.settings.embedding_model,
        "active_sessions": len(sessions),
        "vector_store": vector_stats,
        "web_search_enabled": pipeline.web_search.is_configured(),
    }


@router.get("/api/v1/diagnose")
async def diagnose_retrieval(
    query: str = Query(..., min_length=1),
    session_id: str | None = Query(default=None),
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> Dict[str, Any]:
    """Run multi-strategy retrieval diagnostics for debugging."""
    return await run_in_threadpool(pipeline.diagnose_retrieval, query, session_id)
