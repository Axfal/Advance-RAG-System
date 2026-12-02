"""Context-Aware RAG Pipeline orchestrating memory, query intelligence, retrieval, and generation."""

import logging
import time
from typing import Any, Dict, Iterator, List, Optional

from app.core.config import Settings, get_settings
from app.services.document_loader import DocumentFormatter
from app.services.llm_service import LLMService
from app.services.memory_manager import ConversationContext, MemoryManager
from app.services.prompts import PromptTemplates
from app.services.query_processor import SmartQueryProcessor
from app.services.vector_store import VectorStoreService
from app.services.web_search import WebSearchService

logger = logging.getLogger(__name__)


class RAGPipeline:
    """Production Context-Aware RAG orchestrator."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.memory_manager = MemoryManager(
            memory_window=self.settings.memory_window,
            db_path=self.settings.memory_db_path,
        )
        self.query_processor = SmartQueryProcessor()
        self.vector_store = VectorStoreService(self.settings)
        self.llm_service = LLMService(self.settings)
        self.web_search = WebSearchService(self.settings)

    def _prepare_context(
        self,
        question: str,
        session_id: Optional[str],
        max_sources: int,
        enable_web_search: bool,
        top_k: Optional[int],
    ) -> Dict[str, Any]:
        context = self.memory_manager.get_context(session_id)
        chat_history_formatted = self.memory_manager.render_chat_history(session_id)
        chat_history_simple = self.memory_manager.get_simple_history(session_id)

        context_info = self.query_processor.smart_context_selection(
            question, context, chat_history_simple
        )
        enhanced_query = context_info["enhanced_query"]
        analysis = self.query_processor.extract_query_intent_and_entities(enhanced_query)

        effective_k = top_k or max(max_sources, self.settings.top_k)
        retrieval_strategy = self.query_processor.build_retrieval_strategy(
            enhanced_query, analysis, context_info, default_k=effective_k
        )

        docs: List[Dict[str, Any]] = []
        retrieval_error: Optional[str] = None
        try:
            docs = self.vector_store.search_with_strategy(enhanced_query, retrieval_strategy)
        except Exception as exc:
            logger.warning("Vector store retrieval unavailable: %s", exc)
            retrieval_error = str(exc)

        search_decision = (
            self.query_processor.should_use_web_search(question, docs, context_info)
            if enable_web_search
            else {
                "use_web_search": False,
                "use_hybrid": False,
                "reason": "web_search_disabled",
                "mode": "database",
            }
        )

        web_results = ""
        used_web = False
        if search_decision.get("use_web_search") or search_decision.get("use_hybrid"):
            web_query = self._build_web_query(question, context, context_info)
            web_results = self.web_search.search(web_query)
            used_web = bool(web_results)

        return {
            "context": context,
            "chat_history_formatted": chat_history_formatted,
            "context_info": context_info,
            "enhanced_query": enhanced_query,
            "analysis": analysis,
            "retrieval_strategy": retrieval_strategy,
            "docs": docs,
            "retrieval_error": retrieval_error,
            "search_decision": search_decision,
            "web_results": web_results,
            "used_web": used_web,
        }

    @staticmethod
    def _build_web_query(
        question: str, context: ConversationContext, context_info: Dict[str, Any]
    ) -> str:
        web_query = context_info.get("enhanced_query", question)
        if context_info.get("context_used") and context_info["context_used"] not in web_query:
            web_query = f"{context_info['context_used']} {question}"
        elif context.current_products and len(web_query.split()) <= 3:
            web_query = f"{context.current_products[0]} {web_query}"
        return web_query

    def query(
        self,
        question: str,
        session_id: Optional[str] = None,
        max_sources: Optional[int] = None,
        enable_web_search: bool = True,
        top_k: Optional[int] = None,
        provider: Optional[str] = None,
        debug: bool = False,
    ) -> Dict[str, Any]:
        """Run the full Context-Aware RAG pipeline synchronously."""
        start_time = time.perf_counter()
        max_sources = max_sources or self.settings.max_sources
        normalized_sid = self.memory_manager._normalize_key(session_id)

        prep = self._prepare_context(
            question=question,
            session_id=normalized_sid,
            max_sources=max_sources,
            enable_web_search=enable_web_search,
            top_k=top_k,
        )

        docs = prep["docs"]
        web_results = prep["web_results"]
        context: ConversationContext = prep["context"]
        context_info = prep["context_info"]
        analysis = prep["analysis"]

        if not docs and not web_results:
            return self._no_results_response(
                question=question,
                session_id=normalized_sid,
                context=context,
                context_info=context_info,
                analysis=analysis,
                retrieval_strategy=prep["retrieval_strategy"],
                latency_ms=round((time.perf_counter() - start_time) * 1000, 1),
                retrieval_error=prep["retrieval_error"],
            )

        context_block = DocumentFormatter.format_documents_block(docs[:max_sources])
        prompt = PromptTemplates.render_prompt(
            intent=analysis["intent"],
            search_decision=prep["search_decision"],
            context_block=context_block,
            web_results=web_results,
            chat_history=prep["chat_history_formatted"],
            conversation_context=context.to_string(),
            question=question,
        )

        answer = self.llm_service.generate(prompt, provider=provider)
        sources = DocumentFormatter.extract_source_metadata(docs, max_sources)

        context.update_from_sources(sources, question)
        self.memory_manager.save_conversation(question, answer, normalized_sid)

        latency_ms = round((time.perf_counter() - start_time) * 1000, 1)
        followups = self.query_processor.generate_followup_suggestions(analysis, sources)

        return {
            "answer": answer,
            "sources": sources,
            "search_strategy": prep["search_decision"].get("reason", "unknown"),
            "used_web_search": prep["used_web"],
            "session_id": normalized_sid,
            "conversation_context": context.to_dict(),
            "suggested_followups": followups,
            "enhancement_info": {
                "original_query": question,
                "enhanced_query": prep["enhanced_query"],
                "context_strategy": context_info["strategy"],
                "context_used": context_info.get("context_used"),
                "query_intent": analysis["intent"],
                "query_entities": analysis["entities"],
                "retrieval_strategy": prep["retrieval_strategy"]["explanation"],
                "search_decision_reason": prep["search_decision"]["reason"],
                "documents_retrieved": len(docs),
                "has_reference": analysis["has_reference"],
                "is_followup": analysis["is_followup"],
                "latency_ms": latency_ms,
                "debug": debug,
            },
        }

    def stream_query(
        self,
        question: str,
        session_id: Optional[str] = None,
        max_sources: Optional[int] = None,
        enable_web_search: bool = True,
        top_k: Optional[int] = None,
        provider: Optional[str] = None,
    ) -> Iterator[Dict[str, Any]]:
        """Stream RAG tokens and final metadata events for Server-Sent Events."""
        start_time = time.perf_counter()
        max_sources = max_sources or self.settings.max_sources
        normalized_sid = self.memory_manager._normalize_key(session_id)

        prep = self._prepare_context(
            question=question,
            session_id=normalized_sid,
            max_sources=max_sources,
            enable_web_search=enable_web_search,
            top_k=top_k,
        )

        docs = prep["docs"]
        web_results = prep["web_results"]
        context: ConversationContext = prep["context"]
        context_info = prep["context_info"]
        analysis = prep["analysis"]

        if not docs and not web_results:
            fallback = self._no_results_response(
                question=question,
                session_id=normalized_sid,
                context=context,
                context_info=context_info,
                analysis=analysis,
                retrieval_strategy=prep["retrieval_strategy"],
                latency_ms=round((time.perf_counter() - start_time) * 1000, 1),
                retrieval_error=prep["retrieval_error"],
            )
            yield {"event": "token", "data": fallback["answer"]}
            yield {"event": "done", "data": fallback}
            return

        context_block = DocumentFormatter.format_documents_block(docs[:max_sources])
        prompt = PromptTemplates.render_prompt(
            intent=analysis["intent"],
            search_decision=prep["search_decision"],
            context_block=context_block,
            web_results=web_results,
            chat_history=prep["chat_history_formatted"],
            conversation_context=context.to_string(),
            question=question,
        )

        chunks: List[str] = []
        for token in self.llm_service.stream(prompt, provider=provider):
            chunks.append(token)
            yield {"event": "token", "data": token}

        answer = "".join(chunks).strip()
        sources = DocumentFormatter.extract_source_metadata(docs, max_sources)
        context.update_from_sources(sources, question)
        self.memory_manager.save_conversation(question, answer, normalized_sid)

        latency_ms = round((time.perf_counter() - start_time) * 1000, 1)
        followups = self.query_processor.generate_followup_suggestions(analysis, sources)

        yield {
            "event": "done",
            "data": {
                "answer": answer,
                "sources": sources,
                "search_strategy": prep["search_decision"].get("reason", "unknown"),
                "used_web_search": prep["used_web"],
                "session_id": normalized_sid,
                "conversation_context": context.to_dict(),
                "suggested_followups": followups,
                "enhancement_info": {
                    "original_query": question,
                    "enhanced_query": prep["enhanced_query"],
                    "context_strategy": context_info["strategy"],
                    "context_used": context_info.get("context_used"),
                    "query_intent": analysis["intent"],
                    "query_entities": analysis["entities"],
                    "retrieval_strategy": prep["retrieval_strategy"]["explanation"],
                    "search_decision_reason": prep["search_decision"]["reason"],
                    "documents_retrieved": len(docs),
                    "has_reference": analysis["has_reference"],
                    "is_followup": analysis["is_followup"],
                    "latency_ms": latency_ms,
                },
            },
        }

    def _no_results_response(
        self,
        question: str,
        session_id: str,
        context: ConversationContext,
        context_info: Dict[str, Any],
        analysis: Dict[str, Any],
        retrieval_strategy: Dict[str, Any],
        latency_ms: float,
        retrieval_error: Optional[str] = None,
    ) -> Dict[str, Any]:
        if retrieval_error:
            answer = (
                "The vector database is currently unavailable or not configured. "
                f"Details: {retrieval_error}"
            )
        elif context_info.get("strategy") == "no_context_fallback":
            answer = (
                "I couldn't find specific information about that in the knowledge base. "
                "Please include a product name, model number (e.g., HMW-20DGS, HRF-622ICG), "
                "or document topic so I can retrieve exact details."
            )
        else:
            answer = (
                "I couldn't find matching records in the database for that query. "
                "Please double-check the model number or try broader search terms."
            )

        self.memory_manager.save_conversation(question, answer, session_id)
        return {
            "answer": answer,
            "sources": [],
            "search_strategy": "no_results_found",
            "used_web_search": False,
            "session_id": session_id,
            "conversation_context": context.to_dict(),
            "suggested_followups": [
                "Show microwave ovens under Rs 65,000",
                "Recommend a washing machine",
            ],
            "enhancement_info": {
                "original_query": question,
                "enhanced_query": context_info.get("enhanced_query", question),
                "context_strategy": context_info.get("strategy", "unknown"),
                "context_used": context_info.get("context_used"),
                "query_intent": analysis.get("intent", "general"),
                "query_entities": analysis.get("entities", {}),
                "retrieval_strategy": retrieval_strategy.get("explanation", "unknown"),
                "search_decision_reason": "no_results_found",
                "documents_retrieved": 0,
                "has_reference": analysis.get("has_reference", False),
                "is_followup": analysis.get("is_followup", False),
                "latency_ms": latency_ms,
            },
        }

    def analyze_query(self, question: str, session_id: Optional[str] = None) -> Dict[str, Any]:
        context = self.memory_manager.get_context(session_id)
        chat_history = self.memory_manager.get_simple_history(session_id)
        context_info = self.query_processor.smart_context_selection(question, context, chat_history)
        analysis = self.query_processor.extract_query_intent_and_entities(
            context_info["enhanced_query"]
        )
        retrieval_strategy = self.query_processor.build_retrieval_strategy(
            context_info["enhanced_query"], analysis, context_info, default_k=self.settings.top_k
        )
        return {
            "original_query": question,
            "enhanced_query": context_info["enhanced_query"],
            "context_info": context_info,
            "query_analysis": analysis,
            "retrieval_strategy": retrieval_strategy,
            "conversation_context": context.to_string(),
        }

    def diagnose_retrieval(self, query: str, session_id: Optional[str] = None) -> Dict[str, Any]:
        context = self.memory_manager.get_context(session_id)
        analysis = self.query_processor.extract_query_intent_and_entities(query)
        report: Dict[str, Any] = {
            "query_analysis": analysis,
            "context": context.to_dict(),
            "strategies": {},
        }
        test_strategies = [
            {"name": "similarity_k5", "search_type": "similarity", "search_kwargs": {"k": 5}},
            {
                "name": "mmr_k5",
                "search_type": "mmr",
                "search_kwargs": {"k": 5, "fetch_k": 20, "lambda_mult": 0.5},
            },
            {"name": "broad_similarity_k15", "search_type": "similarity", "search_kwargs": {"k": 15}},
        ]
        for strat in test_strategies:
            try:
                docs = self.vector_store.search_with_strategy(query, strat)
                report["strategies"][strat["name"]] = {
                    "count": len(docs),
                    "top_score": docs[0]["score"] if docs else None,
                    "preview": docs[0]["content"][:180] if docs else None,
                }
            except Exception as exc:
                report["strategies"][strat["name"]] = {"error": str(exc)}
        return report
