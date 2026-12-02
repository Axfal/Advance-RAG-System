"""Centralized typed configuration for the Context-Aware Advanced RAG System."""

from functools import lru_cache
import os
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent.parent
load_dotenv(BASE_DIR / ".env")


def _parse_cors_origins(raw: str) -> List[str]:
    if not raw or raw.strip() == "*":
        return ["*"]
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


class Settings(BaseModel):
    """Application settings loaded from environment variables."""

    # Application
    app_name: str = Field(default="Context-Aware Advanced RAG System")
    app_version: str = Field(default="2.0.0")
    environment: str = Field(default_factory=lambda: os.getenv("ENVIRONMENT", "development"))
    debug: bool = Field(default_factory=lambda: os.getenv("DEBUG", "false").lower() == "true")

    # API Keys
    pinecone_api_key: str = Field(default_factory=lambda: os.getenv("PINECONE_API_KEY", ""))
    groq_api_key: str = Field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    google_api_key: str = Field(default_factory=lambda: os.getenv("GOOGLE_API_KEY", ""))
    serper_api_key: str = Field(default_factory=lambda: os.getenv("SERPER_API_KEY", ""))

    # Pinecone
    pinecone_index_name: str = Field(
        default_factory=lambda: os.getenv("PINECONE_INDEX_NAME", "advanced-rag-index")
    )
    pinecone_cloud: str = Field(default_factory=lambda: os.getenv("PINECONE_CLOUD", "aws"))
    pinecone_region: str = Field(default_factory=lambda: os.getenv("PINECONE_REGION", "us-east-1"))
    pinecone_namespace: str = Field(default_factory=lambda: os.getenv("PINECONE_NAMESPACE", ""))

    # Embeddings & LLM
    embedding_model: str = Field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "models/embedding-001")
    )
    embedding_dimension: int = Field(
        default_factory=lambda: int(os.getenv("EMBEDDING_DIMENSION", "768"))
    )
    llm_provider: str = Field(default_factory=lambda: os.getenv("LLM_PROVIDER", "groq"))
    llm_model: str = Field(
        default_factory=lambda: os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
    )
    gemini_model: str = Field(
        default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    )
    llm_temperature: float = Field(
        default_factory=lambda: float(os.getenv("LLM_TEMPERATURE", "0.2"))
    )
    max_tokens: int = Field(default_factory=lambda: int(os.getenv("MAX_TOKENS", "1200")))

    # Retrieval & Chunking
    chunk_size: int = Field(default_factory=lambda: int(os.getenv("CHUNK_SIZE", "1000")))
    chunk_overlap: int = Field(default_factory=lambda: int(os.getenv("CHUNK_OVERLAP", "200")))
    top_k: int = Field(default_factory=lambda: int(os.getenv("TOP_K", "5")))
    max_sources: int = Field(default_factory=lambda: int(os.getenv("MAX_SOURCES", "10")))
    mmr_lambda: float = Field(default_factory=lambda: float(os.getenv("MMR_LAMBDA", "0.6")))

    # Memory Management
    memory_window: int = Field(default_factory=lambda: int(os.getenv("MEMORY_WINDOW", "10")))
    memory_db_path: str = Field(
        default_factory=lambda: os.getenv(
            "MEMORY_DB_PATH", str(BASE_DIR / "data" / "memory.db")
        )
    )

    # Storage & Server
    pdf_dir: str = Field(
        default_factory=lambda: os.getenv("PDF_DIR", str(BASE_DIR / "PDF"))
    )
    products_csv_path: str = Field(
        default_factory=lambda: os.getenv(
            "PRODUCTS_CSV_PATH", str(BASE_DIR / "data" / "products.csv")
        )
    )
    host: str = Field(default_factory=lambda: os.getenv("HOST", "0.0.0.0"))
    port: int = Field(default_factory=lambda: int(os.getenv("PORT", "8000")))
    cors_origins: List[str] = Field(
        default_factory=lambda: _parse_cors_origins(
            os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173,*")
        )
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
