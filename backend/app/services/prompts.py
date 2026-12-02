"""Prompt templates for context-aware product and document RAG."""

from typing import Dict


class PromptTemplates:
    """Structured prompt templates supporting QA, comparison, recommendation, and hybrid web."""

    SYSTEM_PROMPT = (
        "You are a senior AI Product & Knowledge Assistant. "
        "Provide accurate, well-structured, grounded answers using the retrieved database context "
        "and conversation history. When answering product queries, include complete product names, "
        "model numbers, prices (in Rs), and variants/colors when available. "
        "Never fabricate specifications or prices not present in the context."
    )

    QA_PROMPT = """CONTEXT (Knowledge Base & Products):
{context}

PREVIOUS CONVERSATION:
{chat_history}

ACTIVE CONVERSATION CONTEXT:
{conversation_context}

USER QUESTION: {question}

Provide a clear, complete, and well-formatted response:"""

    COMPARISON_PROMPT = """Compare the relevant products or items clearly using structured bullet points or a concise markdown table.
Include product names, model numbers, prices (Rs), and key differentiating features.

CONTEXT:
{context}

PREVIOUS CONVERSATION:
{chat_history}

ACTIVE CONVERSATION CONTEXT:
{conversation_context}

USER QUESTION: {question}

Provide a structured comparison:"""

    RECOMMENDATION_PROMPT = """Recommend the best matching options based on the user's criteria.
List 3-4 top matches with model number, price (Rs), key features, and why each fits.

CONTEXT:
{context}

PREVIOUS CONVERSATION:
{chat_history}

ACTIVE CONVERSATION CONTEXT:
{conversation_context}

USER QUESTION: {question}

Provide tailored recommendations:"""

    WEB_SEARCH_PROMPT = """Answer the user's question using the web search results and conversation context.
If citing web information, clearly note that it comes from web search.

PREVIOUS CONVERSATION:
{chat_history}

ACTIVE CONVERSATION CONTEXT:
{conversation_context}

WEB RESULTS:
{web_results}

USER QUESTION: {question}

Provide complete, grounded information:"""

    HYBRID_PROMPT = """Combine the local knowledge base (primary source) with supplementary web results.
Include complete product details (Name, Model, Price in Rs, Color/Variant) where applicable.

LOCAL DATABASE CONTEXT:
{context}

WEB RESULTS:
{web_results}

PREVIOUS CONVERSATION:
{chat_history}

ACTIVE CONVERSATION CONTEXT:
{conversation_context}

USER QUESTION: {question}

Provide a comprehensive, grounded response:"""

    @classmethod
    def render_prompt(
        cls,
        intent: str,
        search_decision: Dict[str, object],
        context_block: str,
        web_results: str,
        chat_history: str,
        conversation_context: str,
        question: str,
    ) -> str:
        """Select and format the best prompt template for the current query."""
        if search_decision.get("use_web_search") and not search_decision.get("use_hybrid"):
            return cls.WEB_SEARCH_PROMPT.format(
                web_results=web_results,
                chat_history=chat_history,
                conversation_context=conversation_context,
                question=question,
            )

        if search_decision.get("use_hybrid") and web_results:
            return cls.HYBRID_PROMPT.format(
                context=context_block,
                web_results=web_results,
                chat_history=chat_history,
                conversation_context=conversation_context,
                question=question,
            )

        if intent == "comparison":
            return cls.COMPARISON_PROMPT.format(
                context=context_block,
                chat_history=chat_history,
                conversation_context=conversation_context,
                question=question,
            )

        if intent == "recommendation":
            return cls.RECOMMENDATION_PROMPT.format(
                context=context_block,
                chat_history=chat_history,
                conversation_context=conversation_context,
                question=question,
            )

        return cls.QA_PROMPT.format(
            context=context_block,
            chat_history=chat_history,
            conversation_context=conversation_context,
            question=question,
        )
