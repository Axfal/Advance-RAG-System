"""Vector embedding generation and Pinecone storage/retrieval."""

import logging
import time
from typing import Any, Dict, List, Optional

import google.generativeai as genai
import pinecone

from config import (
    EMBEDDING_DIMENSION,
    EMBEDDING_MODEL,
    GOOGLE_API_KEY,
    PINECONE_API_KEY,
    PINECONE_ENVIRONMENT,
    PINECONE_INDEX_NAME,
    TOP_K,
)
from loader import PDFLoader

logger = logging.getLogger(__name__)


class EmbeddingStore:
    """Manages document embeddings and Pinecone vector search."""

    def __init__(self) -> None:
        if not PINECONE_API_KEY:
            raise ValueError("PINECONE_API_KEY is not set.")
        if not GOOGLE_API_KEY:
            raise ValueError("GOOGLE_API_KEY is not set.")

        pinecone.init(
            api_key=PINECONE_API_KEY,
            environment=PINECONE_ENVIRONMENT,
        )
        genai.configure(api_key=GOOGLE_API_KEY)

    def create_embeddings(
        self, text: str, task_type: str = "retrieval_document"
    ) -> Optional[List[float]]:
        """Create an embedding vector using Google's embedding model."""
        try:
            result = genai.embed_content(
                model=EMBEDDING_MODEL,
                content=text,
                task_type=task_type,
            )
            return result["embedding"]
        except Exception as exc:
            logger.error("Error creating embedding: %s", exc)
            return None

    def _ensure_index(self) -> Any:
        """Create the Pinecone index if it does not exist and return its handle."""
        if PINECONE_INDEX_NAME not in pinecone.list_indexes():
            logger.info("Creating Pinecone index: %s", PINECONE_INDEX_NAME)
            pinecone.create_index(
                name=PINECONE_INDEX_NAME,
                dimension=EMBEDDING_DIMENSION,
                metric="cosine",
            )
        return pinecone.Index(PINECONE_INDEX_NAME)

    def store_documents(self, path: str) -> int:
        """Process a PDF file or directory of PDFs and upsert chunks to Pinecone."""
        import os

        if os.path.isdir(path):
            documents = PDFLoader.load_directory(path)
        else:
            documents = PDFLoader(path).load_and_split()

        if not documents:
            logger.warning("No documents to store from %s", path)
            return 0

        index = self._ensure_index()
        stored_count = 0

        for i, doc in enumerate(documents):
            embedding = self.create_embeddings(
                doc.page_content, task_type="retrieval_document"
            )
            if embedding:
                doc_name = doc.metadata.get("document_name", "doc")
                vector_id = f"{doc_name}_chunk_{i}"
                index.upsert(
                    [
                        (
                            vector_id,
                            embedding,
                            {
                                "text": doc.page_content,
                                "source": doc.metadata.get("source", "unknown"),
                                "chunk_id": doc.metadata.get("chunk_id", i),
                            },
                        )
                    ]
                )
                stored_count += 1
                time.sleep(0.1)  # Rate limiting

        logger.info("Stored %d document chunks in Pinecone", stored_count)
        return stored_count

    def similarity_search(self, query: str, k: int = TOP_K) -> List[Dict[str, Any]]:
        """Search similar documents using MMR-style candidate over-fetching."""
        query_embedding = self.create_embeddings(
            query, task_type="retrieval_query"
        )
        if not query_embedding:
            return []

        index = pinecone.Index(PINECONE_INDEX_NAME)
        results = index.query(
            vector=query_embedding,
            top_k=k * 2,
            include_metadata=True,
        )

        selected_docs: List[Dict[str, Any]] = []
        seen_contents = set()
        for match in results.matches:
            metadata = match.metadata or {}
            text = metadata.get("text", "")
            if not text or text in seen_contents:
                continue
            seen_contents.add(text)
            selected_docs.append(
                {
                    "content": text,
                    "score": float(match.score),
                    "source": metadata.get("source", "unknown"),
                    "chunk_id": metadata.get("chunk_id"),
                }
            )
            if len(selected_docs) >= k:
                break

        return selected_docs
