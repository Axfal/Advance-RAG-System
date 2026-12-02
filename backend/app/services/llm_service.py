"""Multi-provider LLM service supporting Groq and Google Gemini with streaming."""

import logging
from typing import Iterator, Optional

import google.generativeai as genai
from groq import Groq

from app.core.config import Settings, get_settings
from app.core.exceptions import ConfigurationError, LLMProviderError
from app.services.prompts import PromptTemplates

logger = logging.getLogger(__name__)


class LLMService:
    """Unified LLM interface with Groq primary and Gemini fallback/selection."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self._groq_client: Optional[Groq] = None

    def _get_groq(self) -> Groq:
        if not self.settings.groq_api_key:
            raise ConfigurationError("GROQ_API_KEY is not configured.")
        if self._groq_client is None:
            self._groq_client = Groq(api_key=self.settings.groq_api_key)
        return self._groq_client

    def _resolve_provider(self, provider: Optional[str] = None) -> str:
        selected = (provider or self.settings.llm_provider or "groq").lower().strip()
        if selected == "groq" and self.settings.groq_api_key:
            return "groq"
        if selected == "gemini" and self.settings.google_api_key:
            return "gemini"
        if self.settings.groq_api_key:
            return "groq"
        if self.settings.google_api_key:
            return "gemini"
        raise ConfigurationError("Neither GROQ_API_KEY nor GOOGLE_API_KEY is configured.")

    def is_configured(self) -> bool:
        return bool(self.settings.groq_api_key or self.settings.google_api_key)

    def generate(self, prompt: str, provider: Optional[str] = None) -> str:
        active_provider = self._resolve_provider(provider)
        try:
            if active_provider == "gemini":
                return self._generate_gemini(prompt)
            return self._generate_groq(prompt)
        except ConfigurationError:
            raise
        except Exception as exc:
            logger.exception("LLM generation error (%s): %s", active_provider, exc)
            raise LLMProviderError(f"LLM generation failed ({active_provider}): {exc}") from exc

    def stream(self, prompt: str, provider: Optional[str] = None) -> Iterator[str]:
        active_provider = self._resolve_provider(provider)
        try:
            if active_provider == "gemini":
                yield from self._stream_gemini(prompt)
            else:
                yield from self._stream_groq(prompt)
        except ConfigurationError:
            raise
        except Exception as exc:
            logger.exception("LLM streaming error (%s): %s", active_provider, exc)
            raise LLMProviderError(f"LLM streaming failed ({active_provider}): {exc}") from exc

    def _generate_groq(self, prompt: str) -> str:
        client = self._get_groq()
        response = client.chat.completions.create(
            messages=[
                {"role": "system", "content": PromptTemplates.SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            model=self.settings.llm_model,
            temperature=self.settings.llm_temperature,
            max_tokens=self.settings.max_tokens,
        )
        return (response.choices[0].message.content or "").strip()

    def _stream_groq(self, prompt: str) -> Iterator[str]:
        client = self._get_groq()
        stream = client.chat.completions.create(
            messages=[
                {"role": "system", "content": PromptTemplates.SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            model=self.settings.llm_model,
            temperature=self.settings.llm_temperature,
            max_tokens=self.settings.max_tokens,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                yield delta

    def _generate_gemini(self, prompt: str) -> str:
        genai.configure(api_key=self.settings.google_api_key)
        model = genai.GenerativeModel(
            model_name=self.settings.gemini_model,
            system_instruction=PromptTemplates.SYSTEM_PROMPT,
        )
        response = model.generate_content(prompt)
        return (getattr(response, "text", "") or "").strip()

    def _stream_gemini(self, prompt: str) -> Iterator[str]:
        genai.configure(api_key=self.settings.google_api_key)
        model = genai.GenerativeModel(
            model_name=self.settings.gemini_model,
            system_instruction=PromptTemplates.SYSTEM_PROMPT,
        )
        for chunk in model.generate_content(prompt, stream=True):
            text = getattr(chunk, "text", None)
            if text:
                yield text
