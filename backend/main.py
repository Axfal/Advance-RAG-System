"""CLI entrypoint for document ingestion and RAG pipeline verification."""

import argparse
import logging
import os

from chain import RAGChain
from config import PDF_DIR
from embed_store import EmbeddingStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def setup_rag_system(pdf_path: str = PDF_DIR) -> None:
    """Ingest PDF documents into the Pinecone vector store."""
    logger.info("Initializing Advanced RAG System ingestion from: %s", pdf_path)

    if not os.path.exists(pdf_path):
        logger.error("Path not found: %s. Place your PDF files in %s.", pdf_path, PDF_DIR)
        return

    embedding_store = EmbeddingStore()
    stored = embedding_store.store_documents(pdf_path)
    logger.info("RAG ingestion complete. Total chunks stored: %d", stored)


def test_rag() -> None:
    """Run sample queries against the RAG pipeline."""
    chain = RAGChain()
    test_questions = [
        "What are the main topics covered in the knowledge base?",
        "Summarize the key concepts from the uploaded documents.",
    ]

    for question in test_questions:
        print(f"\nQ: {question}")
        result = chain.query(question)
        print(f"A: {result['answer']}")
        print(f"Sources: {len(result['sources'])} chunks retrieved")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CLI for Base Project for Advanced RAG System"
    )
    parser.add_argument(
        "--ingest",
        nargs="?",
        const=PDF_DIR,
        metavar="PATH",
        help=f"Ingest a PDF file or directory into Pinecone (default: {PDF_DIR})",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run sample queries to verify the RAG pipeline",
    )
    args = parser.parse_args()

    if args.ingest:
        setup_rag_system(args.ingest)
    if args.test or not args.ingest:
        test_rag()


if __name__ == "__main__":
    main()
