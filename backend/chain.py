"""RAG pipeline combining vector retrieval with Groq LLM generation."""

import logging
from typing import Any, Dict, List

from groq import Groq

from config import GROQ_API_KEY, LLM_MODEL, LLM_TEMPERATURE, MAX_TOKENS, TOP_K
from embed_store import EmbeddingStore

logger = logging.getLogger(__name__)


class RAGChain:
    """Orchestrates document retrieval and grounded LLM response generation."""

    SYSTEM_PROMPT = (
        "You are an intelligent AI assistant for an Advanced RAG System. "
        "Answer questions accurately and concisely using only the provided context. "
        "If the answer is not contained in the context, state that clearly."
    )

    def __init__(self) -> None:
        if not GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY is not set.")
        self.groq_client = Groq(api_key=GROQ_API_KEY)
        self.embedding_store = EmbeddingStore()

    @staticmethod
    def _format_sources(docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Format retrieved documents into concise source citations."""
        sources: List[Dict[str, Any]] = []
        for doc in docs:
            content = doc["content"]
            snippet = f"{content[:200]}..." if len(content) > 200 else content
            sources.append(
                {
                    "content": snippet,
                    "score": doc["score"],
                    "source": doc.get("source", "unknown"),
                    "chunk_id": doc.get("chunk_id"),
                }
            )
        return sources

    def _generate_from_docs(self, query: str, docs: List[Dict[str, Any]]) -> str:
        """Generate an LLM answer grounded in already-retrieved documents."""
        if not docs:
            return "I couldn't find relevant information in the knowledge base."

        context = "\n\n".join(doc["content"] for doc in docs)
        prompt = (
            "Answer the following question using only the provided context.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}\n\n"
            "Answer:"
        )

        try:
            response = self.groq_client.chat.completions.create(
                messages=[
                    {"role": "system", "content": self.SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                model=LLM_MODEL,
                temperature=LLM_TEMPERATURE,
                max_tokens=MAX_TOKENS,
            )
            return response.choices[0].message.content or ""
        except Exception as exc:
            logger.error("Error generating LLM response: %s", exc)
            raise RuntimeError(f"Error generating response: {exc}") from exc

    def query(self, question: str, k: int = TOP_K) -> Dict[str, Any]:
        """Retrieve relevant documents once and return both answer and sources."""
        docs = self.embedding_store.similarity_search(question, k=k)
        answer = self._generate_from_docs(question, docs)
        sources = self._format_sources(docs)
        return {"answer": answer, "sources": sources}

    def generate_response(self, query: str, k: int = TOP_K) -> str:
        """Retrieve context and generate an answer for the given query."""
        docs = self.embedding_store.similarity_search(query, k=k)
        return self._generate_from_docs(query, docs)

    def get_sources(self, query: str, k: int = TOP_K) -> List[Dict[str, Any]]:
        """Retrieve formatted source citations for a query."""
        docs = self.embedding_store.similarity_search(query, k=k)
        return self._format_sources(docs)
