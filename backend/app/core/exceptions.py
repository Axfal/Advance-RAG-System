"""Domain exceptions and FastAPI exception handlers."""

from typing import Any


class RAGException(Exception):
    """Base exception for RAG system errors."""

    status_code: int = 500
    error_code: str = "rag_error"

    def __init__(self, message: str, status_code: int | None = None, error_code: str | None = None):
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code
        if error_code is not None:
            self.error_code = error_code


class ConfigurationError(RAGException):
    status_code = 503
    error_code = "configuration_error"


class VectorStoreError(RAGException):
    status_code = 502
    error_code = "vector_store_error"


class LLMProviderError(RAGException):
    status_code = 502
    error_code = "llm_provider_error"


class DocumentIngestionError(RAGException):
    status_code = 400
    error_code = "document_ingestion_error"


class SessionNotFoundError(RAGException):
    status_code = 404
    error_code = "session_not_found"


def register_exception_handlers(app: Any) -> None:
    """Register domain exception handlers on the FastAPI app."""
    from fastapi import Request
    from fastapi.responses import JSONResponse

    @app.exception_handler(RAGException)
    async def handle_rag_exception(_request: Request, exc: RAGException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": exc.error_code,
                "detail": exc.message,
            },
        )
