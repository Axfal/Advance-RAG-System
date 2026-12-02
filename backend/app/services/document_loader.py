"""Document loaders (PDF + Product CSV) and formatting utilities."""

import csv
from dataclasses import dataclass, field
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.core.exceptions import DocumentIngestionError

logger = logging.getLogger(__name__)


@dataclass
class DocumentChunk:
    """Lightweight, framework-agnostic document chunk."""

    page_content: str
    metadata: Dict[str, Any] = field(default_factory=dict)


def _split_text_recursive(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> List[str]:
    """Split text into overlapping chunks without requiring heavy framework imports."""
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks: List[str] = []
    step = max(chunk_size - chunk_overlap, 1)
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start += step
    return chunks


class DocumentLoader:
    """Loads PDF files, PDF directories, and structured product CSV catalogs."""

    @staticmethod
    def load_pdf(
        pdf_path: str,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> List[DocumentChunk]:
        from PyPDF2 import PdfReader

        path = Path(pdf_path)
        if not path.is_file():
            raise DocumentIngestionError(f"PDF file not found: {pdf_path}")

        reader = PdfReader(str(path))
        pages_text = [page.extract_text() or "" for page in reader.pages]
        text = "\n".join(pages_text).strip()
        if not text:
            logger.warning("No extractable text found in %s", pdf_path)
            return []

        chunks = _split_text_recursive(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        filename = path.name
        doc_name = path.stem

        documents = [
            DocumentChunk(
                page_content=chunk,
                metadata={
                    "source": filename,
                    "document_name": doc_name,
                    "chunk_id": idx,
                    "doc_type": "pdf",
                },
            )
            for idx, chunk in enumerate(chunks)
        ]
        logger.info("Loaded %d chunks from PDF %s", len(documents), filename)
        return documents

    @classmethod
    def load_pdf_directory(
        cls,
        directory_path: str,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> List[DocumentChunk]:
        dir_path = Path(directory_path)
        if not dir_path.is_dir():
            raise DocumentIngestionError(f"PDF directory not found: {directory_path}")

        pdf_files = sorted(dir_path.glob("*.pdf"))
        if not pdf_files:
            logger.warning("No PDF files found in %s", directory_path)
            return []

        all_docs: List[DocumentChunk] = []
        for pdf_file in pdf_files:
            all_docs.extend(
                cls.load_pdf(str(pdf_file), chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            )
        return all_docs

    @staticmethod
    def load_products_csv(csv_path: str, include_inactive: bool = False) -> List[DocumentChunk]:
        """Load structured product catalog rows into searchable DocumentChunks."""
        path = Path(csv_path)
        if not path.is_file():
            raise DocumentIngestionError(f"CSV file not found: {csv_path}")

        documents: List[DocumentChunk] = []
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            for idx, row in enumerate(reader):
                status = (row.get("Status") or "active").strip().lower()
                if not include_inactive and status == "inactive":
                    continue

                product_info = (row.get("Product Info") or "").strip()
                if not product_info:
                    continue

                raw_price = (row.get("Price(Rs)") or "").strip().replace(",", "")
                price_num: Optional[int] = None
                try:
                    price_num = int(float(raw_price)) if raw_price else None
                except ValueError:
                    price_num = None

                variation = (row.get("Variation") or "").strip()
                custom_id = (row.get("Custom Id") or "").strip()
                product_number = (row.get("Product Number") or "").strip()
                categories = (row.get("Categories") or "").strip()
                model = custom_id or variation or product_number

                page_content = (
                    f"Product: {product_info}\n"
                    f"Model: {model}\n"
                    f"Variation: {variation}\n"
                    f"Price (Rs): {price_num if price_num is not None else raw_price}\n"
                    f"Categories: {categories}\n"
                    f"Status: {status}"
                )

                metadata: Dict[str, Any] = {
                    "source": path.name,
                    "document_name": path.stem,
                    "chunk_id": idx,
                    "doc_type": "product",
                    "product_info": product_info,
                    "model": model,
                    "variation": variation,
                    "category": categories,
                    "status": status,
                }
                if price_num is not None:
                    metadata["price_rs"] = price_num

                documents.append(DocumentChunk(page_content=page_content, metadata=metadata))

        logger.info("Loaded %d active product records from %s", len(documents), path.name)
        return documents


class DocumentFormatter:
    """Formats retrieved documents for LLM prompts and API source citations."""

    @staticmethod
    def format_document(doc: Dict[str, Any]) -> str:
        product = doc.get("product_info") or ""
        model = doc.get("model") or ""
        price = doc.get("price_rs")
        category = doc.get("category") or ""
        source = doc.get("source") or "unknown"
        content = (doc.get("content") or "").strip()

        if product or model or price is not None:
            parts = []
            if product:
                parts.append(f"Product: {product}")
            if model:
                parts.append(f"Model: {model}")
            if price is not None:
                parts.append(f"Price (Rs): {price:,}" if isinstance(price, (int, float)) else f"Price (Rs): {price}")
            if category:
                parts.append(f"Category: {category}")
            parts.append(f"Source: {source}")
            if content:
                parts.append(f"Details: {content[:350]}")
            return "\n".join(parts)

        return f"Source: {source}\n{content}"

    @classmethod
    def format_documents_block(cls, docs: List[Dict[str, Any]]) -> str:
        if not docs:
            return "NO MATCHING DOCUMENTS OR PRODUCTS FOUND IN DATABASE."
        return "\n\n---\n\n".join(cls.format_document(doc) for doc in docs)

    @staticmethod
    def extract_source_metadata(docs: List[Dict[str, Any]], max_sources: int) -> List[Dict[str, Any]]:
        sources: List[Dict[str, Any]] = []
        for doc in docs[:max_sources]:
            content = doc.get("content", "")
            snippet = f"{content[:220]}..." if len(content) > 220 else content
            item: Dict[str, Any] = {
                "content": snippet,
                "score": round(float(doc.get("score", 0.0)), 4),
                "source": doc.get("source", "unknown"),
                "chunk_id": doc.get("chunk_id"),
                "product_info": doc.get("product_info"),
                "model": doc.get("model"),
                "price_rs": doc.get("price_rs"),
                "category": doc.get("category"),
                "status": doc.get("status"),
            }
            sources.append(item)
        return sources
