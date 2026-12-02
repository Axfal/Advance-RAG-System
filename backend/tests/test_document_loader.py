"""Unit tests for DocumentLoader and DocumentFormatter."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.document_loader import DocumentFormatter, DocumentLoader


def test_load_products_csv():
    csv_path = Path(__file__).resolve().parent.parent / "data" / "products.csv"
    assert csv_path.is_file()

    docs = DocumentLoader.load_products_csv(str(csv_path))
    assert len(docs) > 50
    first = docs[0]
    assert first.metadata["doc_type"] == "product"
    assert first.metadata["status"] == "active"
    assert isinstance(first.metadata.get("price_rs"), int)
    assert "Product:" in first.page_content


def test_document_formatter():
    sample = [
        {
            "content": "Product: HMW-20DGS-20L Digital Grill Microwave Oven",
            "score": 0.91234,
            "source": "products.csv",
            "chunk_id": 2,
            "product_info": "HMW-20DGS-20L Digital Grill Microwave Oven",
            "model": "HMW-20DGS",
            "price_rs": 60899,
            "category": "Home Appliances/Microwave Ovens/Grill Series",
        }
    ]
    block = DocumentFormatter.format_documents_block(sample)
    assert "HMW-20DGS" in block
    assert "60,899" in block

    sources = DocumentFormatter.extract_source_metadata(sample, max_sources=5)
    assert len(sources) == 1
    assert sources[0]["score"] == 0.9123
    assert sources[0]["model"] == "HMW-20DGS"
