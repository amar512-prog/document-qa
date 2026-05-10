from __future__ import annotations

import logging

from openai import OpenAI, OpenAIError

from app.core.config import get_settings

logger = logging.getLogger(__name__)


class LLMUnavailableError(RuntimeError):
    """Raised when the configured OpenAI-compatible endpoint cannot complete a request."""


class OpenAICompatibleClient:
    def __init__(self) -> None:
        settings = get_settings()
        self.settings = settings
        self.client = self._build_client(
            api_key=settings.effective_openai_api_key,
            base_url=settings.effective_openai_base_url,
        )
        self.fallback_client = None
        if settings.has_openai_api_key:
            self.fallback_client = self._build_client(
                api_key=settings.local_llm_api_key,
                base_url=settings.local_llm_base_url,
            )

    def complete(self, prompt: str, *, system_prompt: str | None = None) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        try:
            response = self._complete_with_client(
                self.client,
                model=self.settings.effective_openai_model,
                messages=messages,
            )
        except OpenAIError as exc:
            if self.fallback_client is not None:
                logger.warning(
                    "Hosted LLM request failed for model %s; falling back to local model %s: %s",
                    self.settings.effective_openai_model,
                    self.settings.local_llm_model,
                    exc,
                )
                try:
                    response = self._complete_with_client(
                        self.fallback_client,
                        model=self.settings.local_llm_model,
                        messages=messages,
                    )
                except OpenAIError as fallback_exc:
                    raise LLMUnavailableError(self.settings.hosted_then_local_llm_unavailable_message) from fallback_exc
            else:
                raise LLMUnavailableError(self.settings.llm_unavailable_message) from exc
        return response.choices[0].message.content or ""

    def _build_client(self, *, api_key: str, base_url: str | None) -> OpenAI:
        client_kwargs = {
            "api_key": api_key,
            "timeout": self.settings.openai_timeout_seconds,
        }
        if base_url:
            client_kwargs["base_url"] = base_url
        return OpenAI(**client_kwargs)

    def _complete_with_client(self, client: OpenAI, *, model: str, messages: list[dict[str, str]]):
        return client.chat.completions.create(
            model=model,
            temperature=0.1,
            messages=messages,
        )
