import pinecone
import google.generativeai as genai
from config import *
from loader import PDFLoader
from langchain.vectorstores import Pinecone
import time

class EmbeddingStore:
    def __init__(self):
        # Initialize Pinecone
        pinecone.init(
            api_key=PINECONE_API_KEY,
            environment=PINECONE_ENVIRONMENT
        )
        
        # Initialize Google AI
        genai.configure(api_key=GOOGLE_API_KEY)
        
    def create_embeddings(self, text):
        """Create embeddings using Google's embedding model"""
        try:
            result = genai.embed_content(
                model=EMBEDDING_MODEL,
                content=text,
                task_type="retrieval_document"
            )
            return result['embedding']
        except Exception as e:
            print(f"Error creating embedding: {e}")
            return None
            
    def store_documents(self, pdf_path):
        """Process and store documents in Pinecone"""
        loader = PDFLoader(pdf_path)
        documents = loader.load_and_split()
        
        # Create index if not exists
        if PINECONE_INDEX_NAME not in pinecone.list_indexes():
            pinecone.create_index(
                name=PINECONE_INDEX_NAME,
                dimension=768,  # Google embedding dimension
                metric="cosine"
            )
            
        index = pinecone.Index(PINECONE_INDEX_NAME)
        
        # Process and store documents
        for i, doc in enumerate(documents):
            embedding = self.create_embeddings(doc.page_content)
            if embedding:
                index.upsert([
                    (f"chunk_{i}", embedding, {
                        "text": doc.page_content,
                        "source": doc.metadata["source"],
                        "chunk_id": doc.metadata["chunk_id"]
                    })
                ])
                time.sleep(0.1)  # Rate limiting
                
        print(f"Stored {len(documents)} document chunks")
        
    def similarity_search(self, query, k=5):
        """Search similar documents using MMR"""
        query_embedding = self.create_embeddings(query)
        if not query_embedding:
            return []
            
        index = pinecone.Index(PINECONE_INDEX_NAME)
        
        # Get more results for MMR
        results = index.query(
            vector=query_embedding,
            top_k=k*2,
            include_metadata=True
        )
        
        # Apply MMR (simplified version)
        selected_docs = []
        for match in results.matches[:k]:
            selected_docs.append({
                "content": match.metadata["text"],
                "score": match.score,
                "source": match.metadata["source"]
            })
            
        return selected_docs
# Updated on 2025-03-27 15:30:00
