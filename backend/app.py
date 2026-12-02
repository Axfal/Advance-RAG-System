"""FastAPI application entrypoint for the Context-Aware Advanced RAG System."""

from contextlib import asynccontextmanager
import logging
import time
from typing import Any, AsyncIterator, Dict
import uuid

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool
import uvicorn

from app.api.deps import get_pipeline
from app.api.routes_chat import router as chat_router
from app.api.routes_health import router as health_router
from app.api.routes_ingest import router as ingest_router
from app.api.routes_sessions import router as sessions_router
from app.core.config import Settings, get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging, request_id_ctx
from app.models.schemas import ClearMemoryRequest, QueryRequest, QueryResponse
from app.services.rag_pipeline import RAGPipeline

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize and clean up application-wide RAG services."""
    settings = get_settings()
    configure_logging("DEBUG" if settings.debug else "INFO")
    logger.info("Starting %s v%s", settings.app_name, settings.app_version)
    app.state.rag_pipeline = RAGPipeline(settings=settings)
    yield
    logger.info("Shutting down %s", settings.app_name)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Application factory for creating a configured FastAPI instance."""
    cfg = settings or get_settings()
    application = FastAPI(
        title=cfg.app_name,
        description=(
            "Production-ready Context-Aware RAG System with persistent conversational memory, "
            "smart query rewriting, MMR & metadata-filtered Pinecone retrieval, and SSE streaming."
        ),
        version=cfg.app_version,
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.middleware("http")
    async def request_context_middleware(request: Request, call_next: Any) -> Any:
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        token = request_id_ctx.set(req_id)
        start = time.perf_counter()
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = req_id
            response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - start) * 1000:.1f}"
            return response
        finally:
            request_id_ctx.reset(token)

    register_exception_handlers(application)

    application.include_router(health_router)
    application.include_router(chat_router)
    application.include_router(sessions_router)
    application.include_router(ingest_router)

    @application.get("/", tags=["Health & Diagnostics"])
    async def root() -> Dict[str, Any]:
        return {
            "service": cfg.app_name,
            "version": cfg.app_version,
            "status": "running",
            "docs": "/docs",
            "endpoints": {
                "query": "/api/v1/query",
                "stream": "/api/v1/query/stream",
                "sessions": "/api/v1/sessions",
                "ingest": "/api/v1/ingest",
                "health": "/health",
                "ready": "/ready",
            },
        }

    # Backward-compatible root endpoints for legacy clients
    @application.post("/query", response_model=QueryResponse, tags=["Legacy Compatibility"])
    async def legacy_query(
        payload: QueryRequest,
        pipeline: RAGPipeline = Depends(get_pipeline),
    ) -> QueryResponse:
        result = await run_in_threadpool(
            pipeline.query,
            payload.question,
            payload.session_id,
            payload.max_sources,
            payload.enable_web_search,
            payload.top_k,
            payload.provider,
            payload.debug,
        )
        return QueryResponse(**result)

    @application.post("/clear_memory", tags=["Legacy Compatibility"])
    async def legacy_clear_memory(
        payload: ClearMemoryRequest | None = None,
        session_id: str | None = None,
        pipeline: RAGPipeline = Depends(get_pipeline),
    ) -> Dict[str, Any]:
        sid = (payload.session_id if payload else None) or session_id
        if sid:
            pipeline.memory_manager.clear_session(sid)
            return {"message": "Memory cleared successfully", "session_id": sid}
        count = pipeline.memory_manager.clear_all()
        return {"message": "All memories cleared", "cleared_count": count}

    return application


app = create_app()


if __name__ == "__main__":
    cfg = get_settings()
    uvicorn.run("app:app", host=cfg.host, port=cfg.port, reload=cfg.debug)
