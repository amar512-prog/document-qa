from __future__ import annotations

from openai import OpenAI, OpenAIError

from app.core.config import get_settings


class LLMUnavailableError(RuntimeError):
    """Raised when the configured OpenAI-compatible endpoint cannot complete a request."""


class OpenAICompatibleClient:
    def __init__(self) -> None:
        settings = get_settings()
        self.settings = settings
        client_kwargs = {
            "api_key": settings.effective_openai_api_key,
            "timeout": settings.openai_timeout_seconds,
        }
        if settings.effective_openai_base_url:
            client_kwargs["base_url"] = settings.effective_openai_base_url
        self.client = OpenAI(**client_kwargs)

    def complete(self, prompt: str, *, system_prompt: str | None = None) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        try:
            response = self.client.chat.completions.create(
                model=self.settings.effective_openai_model,
                temperature=0.1,
                messages=messages,
            )
        except OpenAIError as exc:
            raise LLMUnavailableError(self.settings.llm_unavailable_message) from exc
        return response.choices[0].message.content or ""
