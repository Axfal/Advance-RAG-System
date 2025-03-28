from groq import Groq
from embed_store import EmbeddingStore
from config import *

class RAGChain:
    def __init__(self):
        self.groq_client = Groq(api_key=GROQ_API_KEY)
        self.embedding_store = EmbeddingStore()
        
    def generate_response(self, query):
        """Generate response using RAG pipeline"""
        # Retrieve relevant documents
        docs = self.embedding_store.similarity_search(query, k=3)
        
        if not docs:
            return "I couldn't find relevant information in the book."
            
        # Prepare context
        context = "\n\n".join([doc["content"] for doc in docs])
        
        # Create prompt
        prompt = f"""Based on Alex Hormozi's book "100M Dollar Offers", answer the following question using only the provided context.

Context from the book:
{context}

Question: {query}

Answer based on Alex Hormozi's teachings:"""

        # Generate response using Groq
        try:
            response = self.groq_client.chat.completions.create(
                messages=[
                    {
                        "role": "system",
                        "content": "You are an AI assistant that answers questions based on Alex Hormozi's book '100M Dollar Offers'. Only use information from the provided context."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                model=LLM_MODEL,
                temperature=0.3,
                max_tokens=1000
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            return f"Error generating response: {str(e)}"
            
    def get_sources(self, query):
        """Get source information for citations"""
        docs = self.embedding_store.similarity_search(query, k=3)
        sources = []
        for doc in docs:
            sources.append({
                "content": doc["content"][:200] + "...",
                "score": doc["score"]
            })
        return sources
# Updated on 2025-03-28 14:15:00
