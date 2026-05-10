from app.core.config import Settings


def test_settings_fall_back_to_local_reasoning_model_when_api_key_missing() -> None:
    settings = Settings(
        _env_file=None,
        openai_api_key="",
        openai_base_url=None,
        openai_model=None,
    )

    assert settings.llm_mode == "local"
    assert settings.effective_openai_api_key == "local-dev"
    assert settings.effective_openai_base_url == "http://host.docker.internal:8000/v1"
    assert settings.effective_openai_model == "Qwen/Qwen3-0.6B"


def test_settings_use_openai_defaults_when_api_key_exists() -> None:
    settings = Settings(
        _env_file=None,
        openai_api_key="sk-test",
        openai_base_url=None,
        openai_model=None,
    )

    assert settings.llm_mode == "openai"
    assert settings.effective_openai_api_key == "sk-test"
    assert settings.effective_openai_base_url is None
    assert settings.effective_openai_model == "gpt-4.1-mini"


def test_settings_preserve_explicit_local_overrides_without_api_key() -> None:
    settings = Settings(
        _env_file=None,
        openai_api_key=None,
        openai_base_url="http://localhost:8000/v1",
        openai_model="Qwen/Qwen3-0.6B",
    )

    assert settings.llm_mode == "local"
    assert settings.effective_openai_base_url == "http://localhost:8000/v1"
    assert settings.effective_openai_model == "Qwen/Qwen3-0.6B"


def test_placeholder_local_dev_key_stays_in_local_mode() -> None:
    settings = Settings(
        _env_file=None,
        openai_api_key="local-dev",
        openai_base_url="http://host.docker.internal:8000/v1",
        openai_model="Qwen/Qwen3-0.6B",
    )

    assert settings.llm_mode == "local"
    assert settings.effective_openai_api_key == "local-dev"


def test_placeholder_local_model_uses_reasoning_default() -> None:
    settings = Settings(
        _env_file=None,
        openai_api_key="local-dev",
        openai_model="local-model",
    )

    assert settings.llm_mode == "local"
    assert settings.effective_openai_model == "Qwen/Qwen3-0.6B"
