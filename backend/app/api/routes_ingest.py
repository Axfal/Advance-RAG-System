"""Document & product catalog ingestion and preview endpoints."""

import csv
from pathlib import Path
import shutil
import tempfile
from typing import Any, Dict, List

from fastapi import APIRouter, Depends, File, Query, UploadFile
from starlette.concurrency import run_in_threadpool

from app.api.deps import get_pipeline
from app.core.exceptions import DocumentIngestionError
from app.models.schemas import IngestRequest, IngestResponse
from app.services.rag_pipeline import RAGPipeline

router = APIRouter(prefix="/api/v1/ingest", tags=["Ingestion & Catalog"])


@router.post("", response_model=IngestResponse)
async def ingest_local_source(
    payload: IngestRequest,
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> IngestResponse:
    """Ingest local PDFs or product CSV into Pinecone."""
    settings = pipeline.settings
    if payload.path:
        target_path = payload.path
    elif payload.source_type == "csv":
        target_path = settings.products_csv_path
    else:
        target_path = settings.pdf_dir

    if not Path(target_path).exists():
        raise DocumentIngestionError(f"Target path does not exist: {target_path}")

    count = await run_in_threadpool(
        pipeline.vector_store.ingest_path, target_path, payload.source_type
    )
    return IngestResponse(
        status="success",
        chunks_indexed=count,
        source_type=payload.source_type,
        detail=f"Indexed {count} chunks from {target_path}",
    )


@router.post("/upload", response_model=IngestResponse)
async def upload_and_ingest(
    file: UploadFile = File(...),
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> IngestResponse:
    """Upload a PDF or CSV file and immediately ingest it into the vector store."""
    filename = file.filename or "upload"
    suffix = Path(filename).suffix.lower()
    if suffix not in (".pdf", ".csv"):
        raise DocumentIngestionError("Only .pdf and .csv files are supported.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        source_type = "csv" if suffix == ".csv" else "pdf"
        count = await run_in_threadpool(pipeline.vector_store.ingest_path, tmp_path, source_type)
        return IngestResponse(
            status="success",
            chunks_indexed=count,
            source_type=source_type,
            detail=f"Uploaded and indexed {count} chunks from '{filename}'",
        )
    finally:
        Path(tmp_path).unlink(missing_ok=True)


@router.get("/catalog")
async def preview_catalog(
    limit: int = Query(default=24, ge=1, le=200),
    search: str | None = Query(default=None),
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> Dict[str, Any]:
    """Return a preview of the local product catalog CSV for UI browsing."""
    csv_path = Path(pipeline.settings.products_csv_path)
    if not csv_path.is_file():
        return {"total": 0, "items": []}

    items: List[Dict[str, Any]] = []
    search_lower = search.lower().strip() if search else None

    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            status = (row.get("Status") or "active").strip().lower()
            if status == "inactive":
                continue
            product_info = (row.get("Product Info") or "").strip()
            model = (row.get("Custom Id") or row.get("Variation") or "").strip()
            category = (row.get("Categories") or "").strip()
            price_raw = (row.get("Price(Rs)") or "").strip()

            if search_lower and not (
                search_lower in product_info.lower()
                or search_lower in model.lower()
                or search_lower in category.lower()
            ):
                continue

            items.append(
                {
                    "product_info": product_info,
                    "model": model,
                    "price_rs": price_raw,
                    "category": category,
                    "status": status,
                }
            )

    return {"total": len(items), "items": items[:limit]}
