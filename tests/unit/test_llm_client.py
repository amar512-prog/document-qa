from __future__ import annotations

from types import SimpleNamespace

import pytest
from openai import OpenAIError

from app.core.config import Settings
from app.services import llm_client
from app.services.llm_client import LLMUnavailableError, OpenAICompatibleClient


class FakeOpenAIError(OpenAIError):
    def __init__(self, message: str) -> None:
        super().__init__(message)


class FakeCompletions:
    def __init__(self, responses) -> None:
        self.responses = list(responses)
        self.calls = []

    def create(self, *, model, temperature, messages):
        self.calls.append(
            {
                "model": model,
                "temperature": temperature,
                "messages": messages,
            }
        )
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=response))]
        )


class FakeOpenAIClient:
    def __init__(self, responses) -> None:
        self.chat = SimpleNamespace(completions=FakeCompletions(responses))


def test_hosted_llm_falls_back_to_local_llm_when_primary_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(
        _env_file=None,
        openai_api_key="hf-test",
        openai_base_url="https://router.huggingface.co/v1",
        openai_model="deepseek-ai/DeepSeek-R1",
        local_llm_base_url="http://localhost:8000/v1",
        local_llm_model="Qwen/Qwen3-0.6B",
    )
    hosted_client = FakeOpenAIClient([FakeOpenAIError("hosted down")])
    local_client = FakeOpenAIClient(["local fallback answer"])
    clients = [hosted_client, local_client]

    monkeypatch.setattr(llm_client, "get_settings", lambda: settings)
    monkeypatch.setattr(
        OpenAICompatibleClient,
        "_build_client",
        lambda self, *, api_key, base_url: clients.pop(0),
    )

    client = OpenAICompatibleClient()
    answer = client.complete("hello")

    assert answer == "local fallback answer"
    assert hosted_client.chat.completions.calls[0]["model"] == "deepseek-ai/DeepSeek-R1"
    assert local_client.chat.completions.calls[0]["model"] == "Qwen/Qwen3-0.6B"


def test_hosted_and_local_failures_raise_combined_unavailable_error(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(
        _env_file=None,
        openai_api_key="hf-test",
        openai_base_url="https://router.huggingface.co/v1",
        openai_model="deepseek-ai/DeepSeek-R1",
        local_llm_base_url="http://localhost:8000/v1",
        local_llm_model="Qwen/Qwen3-0.6B",
    )
    hosted_client = FakeOpenAIClient([FakeOpenAIError("hosted down")])
    local_client = FakeOpenAIClient([FakeOpenAIError("local down")])
    clients = [hosted_client, local_client]

    monkeypatch.setattr(llm_client, "get_settings", lambda: settings)
    monkeypatch.setattr(
        OpenAICompatibleClient,
        "_build_client",
        lambda self, *, api_key, base_url: clients.pop(0),
    )

    client = OpenAICompatibleClient()

    with pytest.raises(LLMUnavailableError) as excinfo:
        client.complete("hello")

    assert "Hosted LLM failed and local fallback is unavailable" in str(excinfo.value)


def test_local_only_mode_preserves_existing_behavior(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(
        _env_file=None,
        openai_api_key="",
        local_llm_model="Qwen/Qwen3-0.6B",
    )
    local_client = FakeOpenAIClient(["local only answer"])

    monkeypatch.setattr(llm_client, "get_settings", lambda: settings)
    monkeypatch.setattr(
        OpenAICompatibleClient,
        "_build_client",
        lambda self, *, api_key, base_url: local_client,
    )

    client = OpenAICompatibleClient()
    answer = client.complete("hello")

    assert answer == "local only answer"
    assert client.fallback_client is None
    assert local_client.chat.completions.calls[0]["model"] == "Qwen/Qwen3-0.6B"
