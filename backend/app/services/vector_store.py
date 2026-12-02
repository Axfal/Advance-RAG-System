"""Vector embedding generation and Pinecone storage/retrieval with MMR & fallbacks."""

import logging
import math
import time
from typing import Any, Dict, List, Optional

import google.generativeai as genai
from pinecone import Pinecone, ServerlessSpec

from app.core.config import Settings, get_settings
from app.core.exceptions import ConfigurationError, VectorStoreError
from app.services.document_loader import DocumentChunk, DocumentLoader

logger = logging.getLogger(__name__)


def _cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class VectorStoreService:
    """Manages Google embeddings and Pinecone vector storage with MMR and progressive fallbacks."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self._pc: Optional[Pinecone] = None
        self._index: Any = None
        self._genai_configured = False

    def _ensure_clients(self) -> None:
        if not self.settings.google_api_key:
            raise ConfigurationError("GOOGLE_API_KEY is not configured.")
        if not self.settings.pinecone_api_key:
            raise ConfigurationError("PINECONE_API_KEY is not configured.")

        if not self._genai_configured:
            genai.configure(api_key=self.settings.google_api_key)
            self._genai_configured = True

        if self._pc is None:
            self._pc = Pinecone(api_key=self.settings.pinecone_api_key)

    def is_configured(self) -> bool:
        return bool(self.settings.google_api_key and self.settings.pinecone_api_key)

    def create_embedding(
        self, text: str, task_type: str = "retrieval_document"
    ) -> List[float]:
        self._ensure_clients()
        try:
            result = genai.embed_content(
                model=self.settings.embedding_model,
                content=text,
                task_type=task_type,
            )
            return list(result["embedding"])
        except Exception as exc:
            logger.error("Embedding generation failed: %s", exc)
            raise VectorStoreError(f"Failed to generate embedding: {exc}") from exc

    def _get_or_create_index(self) -> Any:
        self._ensure_clients()
        assert self._pc is not None
        if self._index is not None:
            return self._index

        index_name = self.settings.pinecone_index_name
        existing = [idx.name for idx in self._pc.list_indexes()]
        if index_name not in existing:
            logger.info("Creating Pinecone serverless index: %s", index_name)
            self._pc.create_index(
                name=index_name,
                dimension=self.settings.embedding_dimension,
                metric="cosine",
                spec=ServerlessSpec(
                    cloud=self.settings.pinecone_cloud,
                    region=self.settings.pinecone_region,
                ),
            )
        self._index = self._pc.Index(index_name)
        return self._index

    def reset_connection(self) -> None:
        self._index = None
        self._pc = None
        logger.info("Pinecone vector store connection reset")

    def index_stats(self) -> Dict[str, Any]:
        if not self.is_configured():
            return {"configured": False, "total_vector_count": 0}
        try:
            index = self._get_or_create_index()
            stats = index.describe_index_stats()
            return {
                "configured": True,
                "index_name": self.settings.pinecone_index_name,
                "dimension": getattr(stats, "dimension", self.settings.embedding_dimension),
                "total_vector_count": getattr(stats, "total_vector_count", 0),
            }
        except Exception as exc:
            logger.warning("Failed to fetch index stats: %s", exc)
            return {"configured": True, "error": str(exc)}

    def upsert_chunks(self, chunks: List[DocumentChunk], batch_size: int = 50) -> int:
        """Embed and upsert document chunks into Pinecone in batches."""
        if not chunks:
            return 0

        index = self._get_or_create_index()
        vectors: List[Dict[str, Any]] = []
        stored_count = 0

        for idx, chunk in enumerate(chunks):
            embedding = self.create_embedding(chunk.page_content, task_type="retrieval_document")
            doc_name = chunk.metadata.get("document_name", "doc")
            chunk_id = chunk.metadata.get("chunk_id", idx)
            vector_id = f"{doc_name}_{chunk.metadata.get('doc_type', 'doc')}_{chunk_id}"

            metadata = dict(chunk.metadata)
            metadata["text"] = chunk.page_content
            # Pinecone metadata values must be str, int, float, bool, or list[str]
            clean_metadata = {
                k: v for k, v in metadata.items() if v is not None and v != ""
            }
            vectors.append({"id": vector_id, "values": embedding, "metadata": clean_metadata})

            if len(vectors) >= batch_size:
                index.upsert(vectors=vectors, namespace=self.settings.pinecone_namespace or None)
                stored_count += len(vectors)
                vectors.clear()
                time.sleep(0.05)

        if vectors:
            index.upsert(vectors=vectors, namespace=self.settings.pinecone_namespace or None)
            stored_count += len(vectors)

        logger.info("Upserted %d chunks into Pinecone index '%s'", stored_count, self.settings.pinecone_index_name)
        return stored_count

    def ingest_path(self, path: str, source_type: str = "auto") -> int:
        """Ingest a PDF file, directory of PDFs, or product CSV file."""
        from pathlib import Path

        target = Path(path)
        if source_type == "csv" or (source_type == "auto" and target.suffix.lower() == ".csv"):
            chunks = DocumentLoader.load_products_csv(str(target))
        elif target.is_dir():
            chunks = DocumentLoader.load_pdf_directory(
                str(target),
                chunk_size=self.settings.chunk_size,
                chunk_overlap=self.settings.chunk_overlap,
            )
        else:
            chunks = DocumentLoader.load_pdf(
                str(target),
                chunk_size=self.settings.chunk_size,
                chunk_overlap=self.settings.chunk_overlap,
            )
        return self.upsert_chunks(chunks)

    def _raw_query(
        self,
        query: str,
        top_k: int,
        metadata_filter: Optional[Dict[str, Any]] = None,
        include_values: bool = False,
    ) -> List[Dict[str, Any]]:
        index = self._get_or_create_index()
        query_embedding = self.create_embedding(query, task_type="retrieval_query")
        kwargs: Dict[str, Any] = {
            "vector": query_embedding,
            "top_k": top_k,
            "include_metadata": True,
            "include_values": include_values,
        }
        if metadata_filter:
            kwargs["filter"] = metadata_filter
        if self.settings.pinecone_namespace:
            kwargs["namespace"] = self.settings.pinecone_namespace

        response = index.query(**kwargs)
        docs: List[Dict[str, Any]] = []
        seen_texts = set()

        for match in getattr(response, "matches", []) or []:
            meta = dict(getattr(match, "metadata", None) or {})
            text = meta.get("text", "")
            if not text or text in seen_texts:
                continue
            seen_texts.add(text)
            docs.append(
                {
                    "content": text,
                    "score": float(getattr(match, "score", 0.0)),
                    "source": meta.get("source", "unknown"),
                    "chunk_id": meta.get("chunk_id"),
                    "product_info": meta.get("product_info") or meta.get("Product Info"),
                    "model": meta.get("model") or meta.get("Variation"),
                    "price_rs": meta.get("price_rs") or meta.get("Price(Rs)"),
                    "category": meta.get("category") or meta.get("Categories"),
                    "status": meta.get("status"),
                    "_values": getattr(match, "values", None),
                }
            )
        return docs

    @staticmethod
    def _mmr_rerank(
        query_embedding: List[float],
        candidates: List[Dict[str, Any]],
        k: int,
        lambda_mult: float,
    ) -> List[Dict[str, Any]]:
        """Apply Maximal Marginal Relevance reranking over fetched candidates."""
        if not candidates or len(candidates) <= k:
            for item in candidates:
                item.pop("_values", None)
            return candidates

        if not all(c.get("_values") for c in candidates):
            for item in candidates:
                item.pop("_values", None)
            return candidates[:k]

        selected: List[Dict[str, Any]] = []
        remaining = list(candidates)

        while remaining and len(selected) < k:
            best_idx = 0
            best_score = float("-inf")
            for idx, cand in enumerate(remaining):
                rel = _cosine_similarity(query_embedding, cand["_values"])
                div = (
                    max(_cosine_similarity(cand["_values"], s["_values"]) for s in selected)
                    if selected
                    else 0.0
                )
                mmr_score = lambda_mult * rel - (1.0 - lambda_mult) * div
                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = idx
            selected.append(remaining.pop(best_idx))

        for item in selected:
            item.pop("_values", None)
        return selected

    def search_with_strategy(
        self, query: str, strategy: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Execute primary retrieval strategy with progressive fallbacks."""
        search_type = strategy.get("search_type", "mmr")
        search_kwargs = strategy.get("search_kwargs", {})
        k = int(search_kwargs.get("k", self.settings.top_k))
        metadata_filter = strategy.get("metadata_filter")

        try:
            if search_type == "mmr":
                fetch_k = int(search_kwargs.get("fetch_k", max(k * 3, 25)))
                lambda_mult = float(search_kwargs.get("lambda_mult", self.settings.mmr_lambda))
                query_vec = self.create_embedding(query, task_type="retrieval_query")
                candidates = self._raw_query(
                    query,
                    top_k=fetch_k,
                    metadata_filter=metadata_filter,
                    include_values=True,
                )
                docs = self._mmr_rerank(query_vec, candidates, k=k, lambda_mult=lambda_mult)
            else:
                docs = self._raw_query(query, top_k=k, metadata_filter=metadata_filter)

            if not docs and metadata_filter:
                logger.info("No results with metadata filter; retrying without filter")
                docs = self._raw_query(query, top_k=min(k * 2, 25), metadata_filter=None)

            if not docs:
                docs = self._progressive_fallback(query, k)

            return docs
        except ConfigurationError:
            raise
        except Exception as exc:
            logger.exception("Primary retrieval failed: %s", exc)
            return self._emergency_fallback(query)

    def _progressive_fallback(self, query: str, k: int) -> List[Dict[str, Any]]:
        simplified = self._simplify_query(query)
        if simplified != query:
            try:
                docs = self._raw_query(simplified, top_k=max(k, 15))
                if docs:
                    return docs
            except Exception as exc:
                logger.warning("Simplified fallback failed: %s", exc)
        return []

    def _emergency_fallback(self, query: str) -> List[Dict[str, Any]]:
        try:
            short_query = " ".join(query.split()[:3]) or query
            return self._raw_query(short_query, top_k=10)
        except Exception as exc:
            logger.warning("Emergency fallback failed: %s", exc)
            return []

    @staticmethod
    def _simplify_query(query: str) -> str:
        stop_words = {
            "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by",
        }
        words = [
            w for w in query.lower().split()
            if w not in stop_words or any(c.isdigit() for c in w) or len(w) >= 6
        ]
        return " ".join(words) if words else query
