"""Thread-safe, SQLite-backed conversation memory and product context manager."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
import sqlite3
import threading
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class ChatTurn:
    """Represents a single turn in a conversation."""

    role: str  # "user" | "assistant"
    content: str
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> Dict[str, str]:
        return {
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp,
        }


class ConversationContext:
    """Tracks discussed products, models, categories, intents, and price filters."""

    CATEGORY_KEYWORDS: Dict[str, List[str]] = {
        "microwave": ["microwave", "oven", "grill"],
        "washing_machine": ["washing", "machine", "washer"],
        "refrigerator": ["refrigerator", "fridge", "cooling", "freezer"],
        "tv": ["tv", "television", "led", "lcd"],
        "laptop": ["laptop", "computer", "notebook"],
        "kitchen_hob": ["hob", "burner", "hood", "stove"],
        "air_conditioner": ["ac", "air conditioner", "inverter ac", "split"],
    }

    def __init__(self) -> None:
        self.current_products: List[str] = []
        self.last_query_type: Optional[str] = None
        self.mentioned_models: List[str] = []
        self.session_start: str = datetime.now(timezone.utc).isoformat()
        self.updated_at: str = self.session_start
        self.recent_intents: List[str] = []
        self.product_categories: List[str] = []
        self.last_price_range: Optional[Dict[str, int]] = None

    def update_from_sources(self, sources: List[Dict[str, Any]], query: str) -> None:
        """Update tracked entities from retrieved sources and the user query."""
        current_products: List[str] = []
        mentioned_models: List[str] = []
        product_categories: List[str] = []

        for source in sources:
            label = source.get("product_info") or source.get("source")
            if label and label not in current_products:
                current_products.append(str(label))

            model = source.get("model")
            if model and str(model) not in mentioned_models:
                mentioned_models.append(str(model))

            category_text = (
                f"{source.get('category', '')} {source.get('product_info', '')} {source.get('source', '')}"
            )
            category = self._extract_product_category(category_text)
            if category and category not in product_categories:
                product_categories.append(category)

        if current_products:
            self.current_products = current_products[:5]
        if mentioned_models:
            merged_models = mentioned_models + [m for m in self.mentioned_models if m not in mentioned_models]
            self.mentioned_models = merged_models[:10]
        if product_categories:
            merged_cats = product_categories + [c for c in self.product_categories if c not in product_categories]
            self.product_categories = merged_cats[:5]

        query_type = self._classify_query_type(query)
        self.last_query_type = query_type
        self.recent_intents = (self.recent_intents + [query_type])[-5:]

        price_range = self._extract_price_range(query)
        if price_range:
            self.last_price_range = price_range

        self.updated_at = datetime.now(timezone.utc).isoformat()

    @classmethod
    def _extract_product_category(cls, text: str) -> Optional[str]:
        text_lower = text.lower()
        for category, keywords in cls.CATEGORY_KEYWORDS.items():
            if any(word in text_lower for word in keywords):
                return category
        return None

    def _extract_price_range(self, query: str) -> Optional[Dict[str, int]]:
        query_lower = query.lower()
        patterns = [
            (r"(?:under|below|less than)\s+(?:rs\.?\s*)?(\d+(?:,\d+)*(?:k)?)", lambda x: {"max": self._parse_price(x)}),
            (r"(?:above|over|more than)\s+(?:rs\.?\s*)?(\d+(?:,\d+)*(?:k)?)", lambda x: {"min": self._parse_price(x)}),
            (
                r"between\s+(?:rs\.?\s*)?(\d+(?:,\d+)*(?:k)?)\s+(?:and|to|-)\s+(?:rs\.?\s*)?(\d+(?:,\d+)*(?:k)?)",
                lambda x, y: {"min": self._parse_price(x), "max": self._parse_price(y)},
            ),
        ]
        for pattern, parser in patterns:
            match = re.search(pattern, query_lower)
            if match:
                try:
                    return parser(*match.groups())
                except (ValueError, TypeError):
                    continue
        return None

    @staticmethod
    def _parse_price(price_str: str) -> int:
        cleaned = price_str.lower().replace(",", "").strip()
        if cleaned.endswith("k"):
            return int(float(cleaned[:-1]) * 1000)
        return int(cleaned)

    @staticmethod
    def _classify_query_type(query: str) -> str:
        query_lower = query.lower()
        if any(w in query_lower for w in ["review", "reviews", "rating", "pros", "cons", "issues", "feedback", "opinion"]):
            return "review_inquiry"
        if any(w in query_lower for w in ["price", "cost", "rs", "rupees", "amount", "under", "above", "between"]):
            return "price_inquiry"
        if any(w in query_lower for w in ["compare", " vs ", "versus", "difference", "better"]):
            return "comparison_inquiry"
        if any(w in query_lower for w in ["color", "colour", "red", "blue", "white", "black", "silver", "grey", "gray"]):
            return "color_inquiry"
        if any(w in query_lower for w in ["spec", "specifications", "features", "details", "capacity"]):
            return "specification_inquiry"
        if any(w in query_lower for w in ["recommend", "suggest", "best", "good"]):
            return "recommendation_inquiry"
        return "general_inquiry"

    def get_dominant_product_category(self) -> Optional[str]:
        if self.product_categories:
            return self.product_categories[0]
        if self.current_products:
            return self._extract_product_category(self.current_products[0])
        return None

    def is_price_inquiry_context(self) -> bool:
        return (
            self.last_query_type == "price_inquiry"
            or "price_inquiry" in self.recent_intents[-3:]
            or self.last_price_range is not None
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "current_products": self.current_products,
            "last_query_type": self.last_query_type,
            "mentioned_models": self.mentioned_models,
            "session_start": self.session_start,
            "updated_at": self.updated_at,
            "recent_intents": self.recent_intents,
            "product_categories": self.product_categories,
            "last_price_range": self.last_price_range,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ConversationContext":
        ctx = cls()
        ctx.current_products = list(data.get("current_products", []))
        ctx.last_query_type = data.get("last_query_type")
        ctx.mentioned_models = list(data.get("mentioned_models", []))
        ctx.session_start = data.get("session_start", ctx.session_start)
        ctx.updated_at = data.get("updated_at", ctx.session_start)
        ctx.recent_intents = list(data.get("recent_intents", []))
        ctx.product_categories = list(data.get("product_categories", []))
        ctx.last_price_range = data.get("last_price_range")
        return ctx

    def to_string(self) -> str:
        if not any([self.current_products, self.mentioned_models, self.product_categories]):
            return "No previous product context."
        parts = []
        if self.current_products:
            parts.append(f"Currently discussing: {', '.join(self.current_products[:3])}")
        if self.product_categories:
            parts.append(f"Product categories: {', '.join(self.product_categories)}")
        if self.mentioned_models:
            parts.append(f"Models mentioned: {', '.join(self.mentioned_models[:5])}")
        if self.last_query_type:
            parts.append(f"Previous query type: {self.last_query_type}")
        if self.last_price_range:
            parts.append(f"Last price range: {self.last_price_range}")
        return "\n".join(parts)


class MemoryManager:
    """Thread-safe conversation memory manager with optional SQLite persistence."""

    def __init__(self, memory_window: int = 10, db_path: Optional[str] = None) -> None:
        self.memory_window = memory_window
        self.db_path = db_path
        self._histories: Dict[str, List[ChatTurn]] = {}
        self._contexts: Dict[str, ConversationContext] = {}
        self._lock = threading.RLock()

        if self.db_path:
            self._init_db()
            self._load_from_db()

    def _connect(self) -> sqlite3.Connection:
        assert self.db_path is not None
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        assert self.db_path is not None
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    context_json TEXT NOT NULL,
                    history_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _load_from_db(self) -> None:
        if not self.db_path:
            return
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT session_id, context_json, history_json FROM sessions"
                ).fetchall()
            for row in rows:
                sid = row["session_id"]
                ctx_data = json.loads(row["context_json"])
                hist_data = json.loads(row["history_json"])
                self._contexts[sid] = ConversationContext.from_dict(ctx_data)
                self._histories[sid] = [ChatTurn(**item) for item in hist_data]
            if rows:
                logger.info("Loaded %d persisted conversation sessions", len(rows))
        except Exception as exc:
            logger.warning("Failed to load persisted sessions: %s", exc)

    def _persist_session(self, session_id: str) -> None:
        if not self.db_path:
            return
        try:
            ctx = self._contexts[session_id]
            hist = self._histories[session_id]
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO sessions (session_id, context_json, history_json, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(session_id) DO UPDATE SET
                        context_json = excluded.context_json,
                        history_json = excluded.history_json,
                        updated_at = excluded.updated_at
                    """,
                    (
                        session_id,
                        json.dumps(ctx.to_dict()),
                        json.dumps([t.to_dict() for t in hist]),
                        ctx.updated_at,
                    ),
                )
                conn.commit()
        except Exception as exc:
            logger.warning("Failed to persist session %s: %s", session_id, exc)

    @staticmethod
    def _normalize_key(session_id: Optional[str]) -> str:
        return session_id.strip() if session_id and session_id.strip() else "default_session"

    def _ensure_session(self, key: str) -> None:
        if key not in self._histories:
            self._histories[key] = []
        if key not in self._contexts:
            self._contexts[key] = ConversationContext()

    def get_context(self, session_id: Optional[str] = None) -> ConversationContext:
        key = self._normalize_key(session_id)
        with self._lock:
            self._ensure_session(key)
            return self._contexts[key]

    def get_history(self, session_id: Optional[str] = None) -> List[ChatTurn]:
        key = self._normalize_key(session_id)
        with self._lock:
            self._ensure_session(key)
            max_messages = self.memory_window * 2
            return list(self._histories[key][-max_messages:])

    def get_simple_history(self, session_id: Optional[str] = None) -> List[Dict[str, str]]:
        """Return recent chat history in simplified dict format for query processing."""
        turns = self.get_history(session_id)
        return [{"type": t.role, "content": t.content} for t in turns]

    def save_conversation(
        self,
        question: str,
        answer: str,
        session_id: Optional[str] = None,
    ) -> None:
        key = self._normalize_key(session_id)
        with self._lock:
            self._ensure_session(key)
            self._histories[key].append(ChatTurn(role="user", content=question))
            self._histories[key].append(ChatTurn(role="assistant", content=answer))
            max_messages = self.memory_window * 2
            if len(self._histories[key]) > max_messages:
                self._histories[key] = self._histories[key][-max_messages:]
            self._contexts[key].updated_at = datetime.now(timezone.utc).isoformat()
            self._persist_session(key)
            logger.debug("Saved conversation turn for session=%s", key)

    def render_chat_history(
        self, session_id: Optional[str] = None, max_exchanges: int = 4
    ) -> str:
        turns = self.get_history(session_id)
        if not turns:
            return "No previous conversation."

        recent = turns[-(max_exchanges * 2) :]
        lines: List[str] = []
        for turn in recent:
            prefix = "User" if turn.role == "user" else "Assistant"
            content = turn.content
            if turn.role == "assistant" and len(content) > 350:
                content = content[:350] + "..."
            lines.append(f"{prefix}: {content}")
        return "\n".join(lines)

    def clear_session(self, session_id: Optional[str] = None) -> bool:
        key = self._normalize_key(session_id)
        with self._lock:
            existed = key in self._histories or key in self._contexts
            self._histories.pop(key, None)
            self._contexts.pop(key, None)
            if self.db_path:
                with self._connect() as conn:
                    conn.execute("DELETE FROM sessions WHERE session_id = ?", (key,))
                    conn.commit()
            logger.info("Cleared session=%s (existed=%s)", key, existed)
            return existed

    def clear_all(self) -> int:
        with self._lock:
            count = len(self._histories)
            self._histories.clear()
            self._contexts.clear()
            if self.db_path:
                with self._connect() as conn:
                    conn.execute("DELETE FROM sessions")
                    conn.commit()
            logger.info("Cleared all %d sessions", count)
            return count

    def list_sessions(self) -> List[Dict[str, Any]]:
        with self._lock:
            summaries = [self.get_session_summary(sid) for sid in self._histories]
            summaries.sort(key=lambda s: s.get("updated_at") or s["session_start"], reverse=True)
            return summaries

    def session_exists(self, session_id: str) -> bool:
        key = self._normalize_key(session_id)
        with self._lock:
            return key in self._histories

    def get_session_summary(self, session_id: Optional[str] = None) -> Dict[str, Any]:
        key = self._normalize_key(session_id)
        with self._lock:
            self._ensure_session(key)
            ctx = self._contexts[key]
            hist = self._histories[key]
            return {
                "session_id": key,
                "conversation_length": len(hist) // 2,
                "current_products": list(ctx.current_products),
                "product_categories": list(ctx.product_categories),
                "mentioned_models": list(ctx.mentioned_models),
                "recent_intents": list(ctx.recent_intents),
                "last_query_type": ctx.last_query_type,
                "last_price_range": ctx.last_price_range,
                "session_start": ctx.session_start,
                "updated_at": ctx.updated_at,
                "has_active_context": bool(ctx.current_products or ctx.product_categories),
            }
