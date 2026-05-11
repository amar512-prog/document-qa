from __future__ import annotations

import logging
import time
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


    def complete(self, prompt: str, *, system_prompt: str | None = None, trace_label: str | None = None) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        started = time.perf_counter()
        used_fallback = False
        try:
            response = self._complete_with_client(
                self.client,
                model=self.settings.effective_openai_model,
                messages=messages,
            )
        except OpenAIError as exc:
            elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
            self._log_failure_trace(
                trace_label=trace_label,
                prompt=prompt,
                error_text=str(exc),
                elapsed_ms=elapsed_ms,
                used_fallback=False,
            )
            if self.fallback_client is not None:
                logger.warning(
                    "Hosted LLM request failed for model %s; falling back to local model %s: %s",
                    self.settings.effective_openai_model,
                    self.settings.local_llm_model,
                    exc,
                )
                try:
                    used_fallback = True
                    response = self._complete_with_client(
                        self.fallback_client,
                        model=self.settings.local_llm_model,
                        messages=messages,
                    )
                except OpenAIError as fallback_exc:
                    elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
                    self._log_failure_trace(
                        trace_label=trace_label,
                        prompt=prompt,
                        error_text=str(fallback_exc),
                        elapsed_ms=elapsed_ms,
                        used_fallback=True,
                    )
                    raise LLMUnavailableError(self.settings.hosted_then_local_llm_unavailable_message) from fallback_exc
            else:
                raise LLMUnavailableError(self.settings.llm_unavailable_message) from exc
        content = response.choices[0].message.content or ""
        elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
        self._log_trace(
            trace_label=trace_label,
            prompt=prompt,
            response_text=content,
            elapsed_ms=elapsed_ms,
            used_fallback=used_fallback,
        )
        return content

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

    def _log_trace(
        self,
        *,
        trace_label: str | None,
        prompt: str,
        response_text: str,
        elapsed_ms: float,
        used_fallback: bool,
    ) -> None:
        if not self.settings.llm_trace_enabled:
            return
        logger.warning(
            "[llm-trace] label=%s model=%s endpoint=%s fallback=%s timeout_s=%s elapsed_ms=%s prompt_chars=%s response_chars=%s\nPROMPT_BEGIN\n%s\nPROMPT_END\nRESPONSE_BEGIN\n%s\nRESPONSE_END",
            trace_label or "unspecified",
            self.settings.local_llm_model if used_fallback else self.settings.effective_openai_model,
            self.settings.local_llm_base_url if used_fallback else (self.settings.effective_openai_base_url or "openai-default"),
            used_fallback,
            self.settings.openai_timeout_seconds,
            elapsed_ms,
            len(prompt),
            len(response_text),
            truncate_for_trace(prompt, self.settings.llm_trace_max_chars),
            truncate_for_trace(response_text, self.settings.llm_trace_max_chars),
        )

    def _log_failure_trace(
        self,
        *,
        trace_label: str | None,
        prompt: str,
        error_text: str,
        elapsed_ms: float,
        used_fallback: bool,
    ) -> None:
        if not self.settings.llm_trace_enabled:
            return
        logger.warning(
            "[llm-trace-failure] label=%s model=%s endpoint=%s fallback=%s timeout_s=%s elapsed_ms=%s prompt_chars=%s error=%s\nPROMPT_BEGIN\n%s\nPROMPT_END",
            trace_label or "unspecified",
            self.settings.local_llm_model if used_fallback else self.settings.effective_openai_model,
            self.settings.local_llm_base_url if used_fallback else (self.settings.effective_openai_base_url or "openai-default"),
            used_fallback,
            self.settings.openai_timeout_seconds,
            elapsed_ms,
            len(prompt),
            error_text,
            truncate_for_trace(prompt, self.settings.llm_trace_max_chars),
        )


def truncate_for_trace(text: str, limit: int) -> str:
    if limit <= 0 or len(text) <= limit:
        return text
    return f"{text[:limit]}\n...[truncated {len(text) - limit} chars]..."
