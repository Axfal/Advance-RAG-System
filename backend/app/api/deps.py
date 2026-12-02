"""FastAPI dependency injection helpers."""

from fastapi import Request

from app.services.rag_pipeline import RAGPipeline


def get_pipeline(request: Request) -> RAGPipeline:
    """Retrieve the singleton RAGPipeline instance from app.state."""
    return request.app.state.rag_pipeline
