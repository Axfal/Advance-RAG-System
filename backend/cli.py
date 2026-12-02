"""CLI entrypoint for ingesting PDFs/CSVs and testing the Context-Aware RAG pipeline."""

import argparse
import json
import logging

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.services.rag_pipeline import RAGPipeline

logger = logging.getLogger(__name__)


def main() -> None:
    settings = get_settings()
    configure_logging("INFO")

    parser = argparse.ArgumentParser(
        description="CLI for Context-Aware Advanced RAG System"
    )
    parser.add_argument(
        "--ingest-pdf",
        nargs="?",
        const=settings.pdf_dir,
        metavar="PATH",
        help=f"Ingest a PDF file or directory (default: {settings.pdf_dir})",
    )
    parser.add_argument(
        "--ingest-csv",
        nargs="?",
        const=settings.products_csv_path,
        metavar="PATH",
        help=f"Ingest a product catalog CSV (default: {settings.products_csv_path})",
    )
    parser.add_argument(
        "--query",
        type=str,
        help="Run a single context-aware query",
    )
    parser.add_argument(
        "--session-id",
        type=str,
        default="cli_session",
        help="Session ID for conversational memory",
    )
    parser.add_argument(
        "--diagnose",
        type=str,
        help="Run retrieval diagnostics for a query",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Print vector index and session stats",
    )
    args = parser.parse_args()

    pipeline = RAGPipeline(settings=settings)

    if args.ingest_pdf:
        count = pipeline.vector_store.ingest_path(args.ingest_pdf, source_type="pdf")
        logger.info("Ingested %d PDF chunks from %s", count, args.ingest_pdf)

    if args.ingest_csv:
        count = pipeline.vector_store.ingest_path(args.ingest_csv, source_type="csv")
        logger.info("Ingested %d product records from %s", count, args.ingest_csv)

    if args.stats:
        print(json.dumps(pipeline.vector_store.index_stats(), indent=2))

    if args.diagnose:
        print(json.dumps(pipeline.diagnose_retrieval(args.diagnose, args.session_id), indent=2))

    if args.query:
        result = pipeline.query(args.query, session_id=args.session_id, debug=True)
        print("\n=== ANSWER ===\n" + result["answer"])
        print(f"\n=== SOURCES ({len(result['sources'])}) ===")
        print(json.dumps(result["sources"], indent=2))
        print("\n=== ENHANCEMENT TELEMETRY ===")
        print(json.dumps(result["enhancement_info"], indent=2))


if __name__ == "__main__":
    main()
