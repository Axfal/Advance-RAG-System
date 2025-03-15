import os
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document

class PDFLoader:
    def __init__(self, pdf_path, chunk_size=1000, chunk_overlap=200):
        self.pdf_path = pdf_path
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
    def load_and_split(self):
        """Load PDF and split into chunks"""
        reader = PdfReader(self.pdf_path)
        text = ""
        
        for page in reader.pages:
            text += page.extract_text()
            
        # Split text into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", " ", ""]
        )
        
        chunks = text_splitter.split_text(text)
        
        # Create documents
        documents = []
        for i, chunk in enumerate(chunks):
            doc = Document(
                page_content=chunk,
                metadata={
                    "source": self.pdf_path,
                    "chunk_id": i,
                    "book": "100M Dollar Offers - Alex Hormozi"
                }
            )
            documents.append(doc)
            
        return documents
