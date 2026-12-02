"""Conversation session and memory management endpoints."""

from typing import Any, Dict, List

from fastapi import APIRouter, Depends

from app.api.deps import get_pipeline
from app.core.exceptions import SessionNotFoundError
from app.models.schemas import (
    ClearMemoryRequest,
    SessionDetailResponse,
    SessionMessage,
    SessionSummary,
)
from app.services.rag_pipeline import RAGPipeline

router = APIRouter(prefix="/api/v1/sessions", tags=["Sessions & Memory"])


@router.get("", response_model=List[SessionSummary])
async def list_sessions(
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> List[SessionSummary]:
    """List all active and persisted conversation sessions."""
    summaries = pipeline.memory_manager.list_sessions()
    return [SessionSummary(**item) for item in summaries]


@router.get("/{session_id}", response_model=SessionDetailResponse)
async def get_session_detail(
    session_id: str,
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> SessionDetailResponse:
    """Get full message history and tracked context for a specific session."""
    if not pipeline.memory_manager.session_exists(session_id):
        raise SessionNotFoundError(f"Session '{session_id}' not found.")

    summary = pipeline.memory_manager.get_session_summary(session_id)
    turns = pipeline.memory_manager.get_history(session_id)
    return SessionDetailResponse(
        summary=SessionSummary(**summary),
        messages=[SessionMessage(**t.to_dict()) for t in turns],
    )


@router.delete("/{session_id}")
async def delete_session(
    session_id: str,
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> Dict[str, Any]:
    """Clear and delete a specific conversation session."""
    existed = pipeline.memory_manager.clear_session(session_id)
    return {"message": "Session cleared", "session_id": session_id, "existed": existed}


@router.post("/clear")
async def clear_memory(
    payload: ClearMemoryRequest | None = None,
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> Dict[str, Any]:
    """Clear a specific session or all sessions when session_id is omitted."""
    sid = payload.session_id if payload else None
    if sid:
        existed = pipeline.memory_manager.clear_session(sid)
        return {"message": "Session memory cleared", "session_id": sid, "existed": existed}
    cleared_count = pipeline.memory_manager.clear_all()
    return {"message": "All session memories cleared", "cleared_count": cleared_count}
