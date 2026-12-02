"""Optional web search service for hybrid RAG augmentation."""

import logging
from typing import Any, Dict, List, Optional

import requests

from app.core.config import Settings, get_settings

logger = logging.getLogger(__name__)


class WebSearchService:
    """Performs live web search via Serper API when configured."""

    SERPER_URL = "https://google.serper.dev/search"

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()

    def is_configured(self) -> bool:
        return bool(self.settings.serper_api_key)

    def search(self, query: str, num_results: int = 5) -> str:
        """Execute a web search and return formatted snippets."""
        if not self.is_configured():
            logger.debug("Web search skipped: SERPER_API_KEY not configured")
            return ""

        try:
            response = requests.post(
                self.SERPER_URL,
                headers={
                    "X-API-KEY": self.settings.serper_api_key,
                    "Content-Type": "application/json",
                },
                json={"q": query, "num": num_results},
                timeout=10,
            )
            response.raise_for_status()
            payload: Dict[str, Any] = response.json()
            organic: List[Dict[str, Any]] = payload.get("organic", [])
            if not organic:
                return ""

            lines = []
            for item in organic[:num_results]:
                title = item.get("title", "")
                snippet = item.get("snippet", "")
                link = item.get("link", "")
                lines.append(f"- {title}: {snippet} ({link})")
            return "\n".join(lines)
        except Exception as exc:
            logger.warning("Web search failed for query '%s': %s", query, exc)
            return ""
