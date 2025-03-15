import os
from embed_store import EmbeddingStore
from chain import RAGChain

def setup_rag_system():
    """Initialize and setup the RAG system"""
    print("Setting up RAG system for Alex Hormozi's 100M Dollar Offers...")
    
    # Check if PDF exists
    pdf_path = "PDF/100M_Dollar_Offers.pdf"
    if not os.path.exists(pdf_path):
        print(f"Please place the PDF file at: {pdf_path}")
        return
    
    # Initialize embedding store
    embedding_store = EmbeddingStore()
    
    # Process and store documents
    print("Processing and storing documents...")
    embedding_store.store_documents(pdf_path)
    
    print("RAG system setup complete!")

def test_rag():
    """Test the RAG system"""
    chain = RAGChain()
    
    test_questions = [
        "What is the Grand Slam Offer?",
        "How do you create value in an offer?",
        "What are the key components of pricing?"
    ]
    
    for question in test_questions:
        print(f"\nQ: {question}")
        answer = chain.generate_response(question)
        print(f"A: {answer}")

if __name__ == "__main__":
    # Uncomment to setup the system
    # setup_rag_system()
    
    # Test the system
    test_rag()
