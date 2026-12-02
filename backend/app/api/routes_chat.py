"""Chat, streaming SSE, and query analysis endpoints."""

import json
import logging
from typing import Iterator

from fastapi import APIRouter, Depends, Query
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from app.api.deps import get_pipeline
from app.models.schemas import AnalyzeResponse, QueryRequest, QueryResponse
from app.services.rag_pipeline import RAGPipeline

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["Chat & Query"])


@router.post("/query", response_model=QueryResponse)
async def query_rag(
    payload: QueryRequest,
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> QueryResponse:
    """Execute a context-aware RAG query and return answer, sources, and telemetry."""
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


@router.post("/query/stream")
async def stream_query_rag(
    payload: QueryRequest,
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> StreamingResponse:
    """Stream RAG answer tokens and final metadata over Server-Sent Events (SSE)."""

    def event_stream() -> Iterator[str]:
        try:
            for item in pipeline.stream_query(
                question=payload.question,
                session_id=payload.session_id,
                max_sources=payload.max_sources,
                enable_web_search=payload.enable_web_search,
                top_k=payload.top_k,
                provider=payload.provider,
            ):
                event_name = item["event"]
                data_json = json.dumps(item["data"], ensure_ascii=False)
                yield f"event: {event_name}\ndata: {data_json}\n\n"
        except Exception as exc:
            logger.exception("SSE stream failed: %s", exc)
            err_payload = json.dumps({"detail": str(exc)})
            yield f"event: error\ndata: {err_payload}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/analyze", response_model=AnalyzeResponse)
async def analyze_query(
    question: str = Query(..., min_length=1),
    session_id: str | None = Query(default=None),
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> AnalyzeResponse:
    """Dry-run query intent, entity, and retrieval strategy analysis."""
    result = await run_in_threadpool(pipeline.analyze_query, question, session_id)
    return AnalyzeResponse(**result)
