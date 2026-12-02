"""PDF document loader and chunking utilities."""

import logging
import os
from pathlib import Path
from typing import List

from PyPDF2 import PdfReader
from langchain.docstore.document import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

from config import CHUNK_OVERLAP, CHUNK_SIZE

logger = logging.getLogger(__name__)


class PDFLoader:
    """Loads PDF files and splits them into overlapping text chunks."""

    def __init__(
        self,
        pdf_path: str,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
    ) -> None:
        self.pdf_path = pdf_path
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def load_and_split(self) -> List[Document]:
        """Load a single PDF file and split its text into Document chunks."""
        if not os.path.isfile(self.pdf_path):
            raise FileNotFoundError(f"PDF file not found: {self.pdf_path}")

        reader = PdfReader(self.pdf_path)
        pages_text = [page.extract_text() or "" for page in reader.pages]
        text = "\n".join(pages_text).strip()

        if not text:
            logger.warning("No extractable text found in %s", self.pdf_path)
            return []

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
        )
        chunks = text_splitter.split_text(text)

        filename = os.path.basename(self.pdf_path)
        document_name = os.path.splitext(filename)[0]

        documents: List[Document] = []
        for idx, chunk in enumerate(chunks):
            documents.append(
                Document(
                    page_content=chunk,
                    metadata={
                        "source": filename,
                        "document_name": document_name,
                        "chunk_id": idx,
                    },
                )
            )

        logger.info("Loaded %d chunks from %s", len(documents), filename)
        return documents

    @classmethod
    def load_directory(
        cls,
        directory_path: str,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
    ) -> List[Document]:
        """Load and split all PDF files inside a directory."""
        dir_path = Path(directory_path)
        if not dir_path.is_dir():
            raise FileNotFoundError(f"PDF directory not found: {directory_path}")

        pdf_files = sorted(dir_path.glob("*.pdf"))
        if not pdf_files:
            logger.warning("No PDF files found in %s", directory_path)
            return []

        all_documents: List[Document] = []
        for pdf_file in pdf_files:
            loader = cls(
                str(pdf_file),
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            all_documents.extend(loader.load_and_split())

        return all_documents
