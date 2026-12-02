"""Typed request and response schemas for the Context-Aware RAG API."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """Request payload for context-aware RAG queries."""

    question: str = Field(..., min_length=1, max_length=4000, description="User question")
    session_id: Optional[str] = Field(default=None, description="Conversation session ID")
    max_sources: int = Field(default=5, ge=1, le=20, description="Max source citations to return")
    enable_web_search: bool = Field(default=True, description="Allow hybrid web search fallback")
    top_k: Optional[int] = Field(default=None, ge=1, le=30, description="Override retrieval top-k")
    provider: Optional[str] = Field(default=None, description="Optional LLM provider override (groq|gemini)")
    debug: bool = Field(default=False, description="Include detailed debug telemetry")


class SourceItem(BaseModel):
    """Citation metadata for a retrieved product or document chunk."""

    content: str = ""
    score: float = 0.0
    source: str = "unknown"
    chunk_id: Optional[int] = None
    product_info: Optional[str] = None
    model: Optional[str] = None
    price_rs: Optional[Any] = None
    category: Optional[str] = None
    status: Optional[str] = None


class EnhancementInfo(BaseModel):
    """Telemetry describing how the query was analyzed and enhanced."""

    original_query: str
    enhanced_query: str
    context_strategy: str = "standalone_query"
    context_used: Optional[str] = None
    query_intent: str = "general"
    query_entities: Dict[str, Any] = Field(default_factory=dict)
    retrieval_strategy: str = "default_mmr_search"
    search_decision_reason: str = "sufficient_local_results"
    documents_retrieved: int = 0
    has_reference: bool = False
    is_followup: bool = False
    latency_ms: Optional[float] = None


class QueryResponse(BaseModel):
    """Full response payload from the Context-Aware RAG pipeline."""

    answer: str
    sources: List[SourceItem] = Field(default_factory=list)
    search_strategy: str = "database"
    used_web_search: bool = False
    session_id: str = "default_session"
    conversation_context: Dict[str, Any] = Field(default_factory=dict)
    enhancement_info: Dict[str, Any] = Field(default_factory=dict)
    suggested_followups: List[str] = Field(default_factory=list)


class ClearMemoryRequest(BaseModel):
    """Request payload for clearing session memory."""

    session_id: Optional[str] = None


class SessionMessage(BaseModel):
    """Single message in a conversation session."""

    role: str
    content: str
    timestamp: str


class SessionSummary(BaseModel):
    """Summary metadata and context state for a conversation session."""

    session_id: str
    conversation_length: int
    current_products: List[str] = Field(default_factory=list)
    product_categories: List[str] = Field(default_factory=list)
    mentioned_models: List[str] = Field(default_factory=list)
    recent_intents: List[str] = Field(default_factory=list)
    last_query_type: Optional[str] = None
    last_price_range: Optional[Dict[str, int]] = None
    session_start: str
    updated_at: Optional[str] = None
    has_active_context: bool = False


class SessionDetailResponse(BaseModel):
    """Detailed session view including message history and context."""

    summary: SessionSummary
    messages: List[SessionMessage] = Field(default_factory=list)


class IngestRequest(BaseModel):
    """Request payload for triggering local PDF or CSV ingestion."""

    path: Optional[str] = None
    source_type: str = Field(default="auto", description="auto | pdf | csv")


class IngestResponse(BaseModel):
    """Response payload for ingestion operations."""

    status: str
    chunks_indexed: int
    source_type: str
    detail: str


class AnalyzeResponse(BaseModel):
    """Dry-run query analysis response."""

    original_query: str
    enhanced_query: str
    context_info: Dict[str, Any]
    query_analysis: Dict[str, Any]
    retrieval_strategy: Dict[str, Any]
    conversation_context: str
