"""Smart query processing, intent/entity extraction, and context-aware retrieval strategy."""

import logging
import re
from typing import Any, Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from app.services.memory_manager import ConversationContext

logger = logging.getLogger(__name__)


class SmartQueryProcessor:
    """Analyzes user queries, resolves conversational follow-ups, and selects retrieval strategies."""

    INTENT_PATTERNS = {
        "price_filter": re.compile(
            r"\b(under|below|less than|above|over|more than|between|cheaper|expensive|budget|cost|price|rs\.?|rupees)\b",
            re.IGNORECASE,
        ),
        "comparison": re.compile(
            r"\b(vs|versus|compare|difference|better|which|against)\b",
            re.IGNORECASE,
        ),
        "specification": re.compile(
            r"\b(specs?|specifications?|features?|details?|capacity|size|dimensions)\b",
            re.IGNORECASE,
        ),
        "review": re.compile(
            r"\b(review|reviews|rating|feedback|opinion|pros|cons|issues?|problems?)\b",
            re.IGNORECASE,
        ),
        "recommendation": re.compile(
            r"\b(recommend|suggest|best|good|should|advice|help|choose)\b",
            re.IGNORECASE,
        ),
        "color_filter": re.compile(
            r"\b(color|colour|red|blue|white|black|silver|grey|gray|golden)\b",
            re.IGNORECASE,
        ),
    }

    PRODUCT_PATTERNS = {
        "microwave": re.compile(r"\b(microwave|oven|grill|hmw-|cdl-|digital.*oven)\b", re.IGNORECASE),
        "washing_machine": re.compile(
            r"\b(washing\s*machine|washer|hw\d+|front.*load|top.*load)\b",
            re.IGNORECASE,
        ),
        "refrigerator": re.compile(
            r"\b(refrigerator|fridge|hrf-|cooling|freezer|side.*by.*side)\b",
            re.IGNORECASE,
        ),
        "tv": re.compile(r"\b(tv|television|led|lcd|smart.*tv)\b", re.IGNORECASE),
        "laptop": re.compile(r"\b(laptop|notebook|computer)\b", re.IGNORECASE),
        "kitchen_hob": re.compile(r"\b(hob|burner|hcc-|hood|stove)\b", re.IGNORECASE),
        "air_conditioner": re.compile(r"\b(air\s*conditioner|inverter\s*ac|split\s*ac|hsu-)\b", re.IGNORECASE),
    }

    REFERENCE_INDICATORS = [
        "it", "this", "that", "the same", "above", "mentioned", "about it", "for it",
        "of it", "this product", "that model", "this one", "that one", "the product",
        "the model", "these", "those", "same", "similar", "like this",
    ]

    FOLLOWUP_PATTERNS = [
        r"^\s*(under|above|below|over)\s+\d+",
        r"^\s*(red|blue|white|black|silver|grey|gray)\s*(color|model)?",
        r"^\s*(reviews?|feedback|pros|cons)",
        r"^\s*(compare|vs|versus)",
        r"^\s*(other|more|different)",
    ]

    def extract_query_intent_and_entities(self, query: str) -> Dict[str, Any]:
        """Classify query intent and extract product types, prices, colors, and model IDs."""
        query_lower = query.lower().strip()

        intent = "general"
        for candidate in (
            "price_filter",
            "color_filter",
            "comparison",
            "review",
            "recommendation",
            "specification",
        ):
            if self.INTENT_PATTERNS[candidate].search(query_lower):
                intent = candidate
                break

        entities: Dict[str, Any] = {}

        product_types = [
            ptype for ptype, pat in self.PRODUCT_PATTERNS.items() if pat.search(query_lower)
        ]
        if product_types:
            entities["product_type"] = product_types

        price_matches = re.findall(r"\b(\d+(?:,\d+)*(?:k|K)?)\b", query_lower)
        if price_matches:
            entities["price"] = price_matches

        color_matches = re.findall(
            r"\b(red|blue|white|black|silver|grey|gray|golden)\b", query_lower
        )
        if color_matches:
            entities["color"] = color_matches

        model_matches = re.findall(r"\b([A-Z]{2,}\d*-[A-Z0-9]+)\b", query, re.IGNORECASE)
        if model_matches:
            entities["model"] = model_matches

        has_reference = (
            any(ref in query_lower for ref in self.REFERENCE_INDICATORS)
            or any(re.match(pattern, query_lower) for pattern in self.FOLLOWUP_PATTERNS)
        )

        is_followup = (
            has_reference
            or (len(query.split()) <= 3 and intent in ["price_filter", "color_filter"])
            or any(re.match(pattern, query_lower) for pattern in self.FOLLOWUP_PATTERNS)
        )

        return {
            "intent": intent,
            "entities": entities,
            "has_reference": has_reference,
            "is_followup": is_followup,
            "query_length": len(query.split()),
        }

    def smart_context_selection(
        self,
        current_query: str,
        context: "ConversationContext",
        chat_history: List[Dict[str, str]],
    ) -> Dict[str, Any]:
        """Resolve conversational references and enrich follow-up queries with prior context."""
        analysis = self.extract_query_intent_and_entities(current_query)

        if analysis["is_followup"] or analysis["query_length"] <= 2:
            return self._handle_followup_query(current_query, context, chat_history, analysis)

        return self._handle_complete_query(current_query, context, analysis)

    def _handle_followup_query(
        self,
        query: str,
        context: "ConversationContext",
        chat_history: List[Dict[str, str]],
        analysis: Dict[str, Any],
    ) -> Dict[str, Any]:
        intent = analysis["intent"]
        recent_context = self._get_recent_product_context(chat_history, lookback=3)

        if intent in ("price_filter", "color_filter") and recent_context:
            return {
                "enhanced_query": f"{recent_context['product_info']} {query}",
                "strategy": f"{intent}_with_context",
                "context_used": recent_context["product_info"],
            }

        if context.current_products:
            product_context = context.current_products[0]
            return {
                "enhanced_query": f"{product_context} {query}",
                "strategy": "current_product_context",
                "context_used": product_context,
            }

        if intent == "price_filter":
            inferred = self._infer_product_type_from_history(chat_history)
            if inferred:
                return {
                    "enhanced_query": f"{inferred} {query}",
                    "strategy": "inferred_product_context",
                    "context_used": inferred,
                }

        return {
            "enhanced_query": query,
            "strategy": "no_context_fallback",
            "context_used": None,
        }

    def _handle_complete_query(
        self,
        query: str,
        context: "ConversationContext",
        analysis: Dict[str, Any],
    ) -> Dict[str, Any]:
        if analysis["intent"] == "recommendation" and not analysis["entities"].get("product_type"):
            if context.current_products:
                category = self._extract_product_category(context.current_products[0])
                if category:
                    return {
                        "enhanced_query": f"{category} {query}",
                        "strategy": "category_recommendation",
                        "context_used": category,
                    }

        return {
            "enhanced_query": query,
            "strategy": "standalone_query",
            "context_used": None,
        }

    def _get_recent_product_context(
        self, chat_history: List[Dict[str, str]], lookback: int = 3
    ) -> Optional[Dict[str, Any]]:
        start_idx = max(0, len(chat_history) - lookback * 2)
        for entry in reversed(chat_history[start_idx:]):
            if entry.get("type") == "user":
                content = entry.get("content", "")
                analysis = self.extract_query_intent_and_entities(content)
                if analysis["entities"].get("product_type") or analysis["entities"].get("model"):
                    return {"product_info": content, "analysis": analysis}
                for product_type, pattern in self.PRODUCT_PATTERNS.items():
                    if pattern.search(content.lower()):
                        return {"product_info": content, "product_type": product_type}
        return None

    def _infer_product_type_from_history(
        self, chat_history: List[Dict[str, str]]
    ) -> Optional[str]:
        mentions: List[str] = []
        for entry in chat_history[-6:]:
            if entry.get("type") in ("user", "assistant"):
                content = entry.get("content", "").lower()
                for product_type, pattern in self.PRODUCT_PATTERNS.items():
                    if pattern.search(content):
                        mentions.append(product_type)
        return mentions[-1] if mentions else None

    def _extract_product_category(self, product_string: str) -> str:
        content_lower = product_string.lower()
        for product_type, pattern in self.PRODUCT_PATTERNS.items():
            if pattern.search(content_lower):
                return product_type
        return product_string.split()[0] if product_string else ""

    def build_retrieval_strategy(
        self,
        enhanced_query: str,
        analysis: Dict[str, Any],
        context_info: Dict[str, Any],
        default_k: int = 10,
    ) -> Dict[str, Any]:
        """Determine search algorithm (MMR vs similarity), top_k, and Pinecone metadata filters."""
        intent = analysis["intent"]

        strategy: Dict[str, Any] = {
            "search_type": "mmr",
            "search_kwargs": {"k": default_k, "fetch_k": max(default_k * 3, 25), "lambda_mult": 0.5},
            "metadata_filter": None,
            "explanation": "default_mmr_search",
        }

        if intent == "price_filter":
            price_constraints = self.parse_price_constraints(enhanced_query)
            strategy.update(
                {
                    "search_type": "similarity",
                    "search_kwargs": {"k": max(default_k, 15)},
                    "explanation": "price_filtered_search",
                }
            )
            if price_constraints:
                strategy["metadata_filter"] = price_constraints

        elif intent == "color_filter":
            strategy.update(
                {
                    "search_type": "similarity",
                    "search_kwargs": {"k": max(default_k, 12)},
                    "explanation": "color_filtered_search",
                }
            )

        elif intent == "comparison":
            strategy.update(
                {
                    "search_type": "mmr",
                    "search_kwargs": {"k": max(default_k, 16), "fetch_k": 50, "lambda_mult": 0.8},
                    "explanation": "high_diversity_comparison",
                }
            )

        elif intent == "recommendation":
            strategy.update(
                {
                    "search_type": "mmr",
                    "search_kwargs": {"k": max(default_k, 15), "fetch_k": 40, "lambda_mult": 0.6},
                    "explanation": "balanced_recommendation",
                }
            )

        elif context_info.get("strategy") == "no_context_fallback":
            strategy.update(
                {
                    "search_type": "similarity",
                    "search_kwargs": {"k": max(default_k, 18)},
                    "explanation": "broad_context_search",
                }
            )

        return strategy

    def parse_price_constraints(self, query: str) -> Optional[Dict[str, Any]]:
        """Parse natural language price filters into Pinecone metadata filter syntax."""
        patterns = [
            r"(under|below|less than)\s*(?:rs\.?\s*)?(\d+(?:,\d+)*(?:k|K)?)",
            r"(above|over|more than)\s*(?:rs\.?\s*)?(\d+(?:,\d+)*(?:k|K)?)",
            r"between\s*(?:rs\.?\s*)?(\d+(?:,\d+)*(?:k|K)?)\s*(?:and|to|-)\s*(?:rs\.?\s*)?(\d+(?:,\d+)*(?:k|K)?)",
        ]

        for pattern in patterns:
            match = re.search(pattern, query, re.IGNORECASE)
            if not match:
                continue
            if "between" in pattern:
                min_val = self._parse_price_value(match.group(1))
                max_val = self._parse_price_value(match.group(2))
                if min_val is not None and max_val is not None:
                    return {"price_rs": {"$gte": min_val, "$lte": max_val}}
            else:
                op = match.group(1).lower()
                value = self._parse_price_value(match.group(2))
                if value is not None:
                    if op in ("under", "below", "less than"):
                        return {"price_rs": {"$lt": value}}
                    if op in ("above", "over", "more than"):
                        return {"price_rs": {"$gt": value}}
        return None

    @staticmethod
    def _parse_price_value(value_str: str) -> Optional[int]:
        try:
            cleaned = value_str.strip()
            if cleaned.lower().endswith("k"):
                return int(float(cleaned[:-1]) * 1000)
            return int(cleaned.replace(",", ""))
        except (ValueError, AttributeError):
            return None

    def should_use_web_search(
        self,
        query: str,
        docs: List[Dict[str, Any]],
        context_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Decide between local vector DB only, hybrid (DB + web), or web-only fallback."""
        analysis = self.extract_query_intent_and_entities(query)
        intent = analysis["intent"]

        if intent == "review":
            return {
                "use_web_search": True,
                "use_hybrid": True,
                "reason": "review_query_requires_web",
                "mode": "hybrid",
            }

        if intent == "comparison" and (
            analysis["entities"].get("model") or context_info.get("context_used")
        ):
            return {
                "use_web_search": True,
                "use_hybrid": True,
                "reason": "comparison_with_specific_products",
                "mode": "hybrid",
            }

        if intent in ("price_filter", "color_filter"):
            if docs and len(docs) >= 3:
                return {
                    "use_web_search": False,
                    "use_hybrid": False,
                    "reason": f"{intent}_resolved_locally",
                    "mode": "database",
                }
            return {
                "use_web_search": True,
                "use_hybrid": True,
                "reason": f"{intent}_needs_web_supplement",
                "mode": "hybrid",
            }

        if not docs:
            return {
                "use_web_search": True,
                "use_hybrid": False,
                "reason": "no_local_results_found",
                "mode": "web_only",
            }

        if len(docs) < 4 and intent in ("recommendation", "specification"):
            return {
                "use_web_search": True,
                "use_hybrid": True,
                "reason": "insufficient_local_results",
                "mode": "hybrid",
            }

        return {
            "use_web_search": False,
            "use_hybrid": False,
            "reason": "sufficient_local_results",
            "mode": "database",
        }

    @staticmethod
    def generate_followup_suggestions(
        analysis: Dict[str, Any], sources: List[Dict[str, Any]]
    ) -> List[str]:
        """Generate context-aware follow-up chips for the UI."""
        intent = analysis.get("intent", "general")
        models = [s.get("model") for s in sources if s.get("model")]
        suggestions: List[str] = []

        if intent != "price_filter":
            suggestions.append("Show options under Rs 65,000")
        if len(models) >= 2 and intent != "comparison":
            suggestions.append(f"Compare {models[0]} vs {models[1]}")
        elif models and intent != "specification":
            suggestions.append(f"Full specifications of {models[0]}")
        if intent != "review":
            suggestions.append("What are the reviews and pros/cons?")
        return suggestions[:3]
