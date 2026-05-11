from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "Smart Document QA"
    app_env: str = "local"
    demo_mode: bool = True
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    database_url: str = "postgresql+psycopg://docqa:docqa@db:5432/docqa"
    redis_url: str = "redis://redis:6379/0"
    celery_concurrency: int = 1

    openai_base_url: str | None = None
    openai_api_key: str | None = None
    openai_model: str | None = None
    openai_timeout_seconds: int = 180
    local_llm_base_url: str = "http://host.docker.internal:8000/v1"
    local_llm_api_key: str = "local-dev"
    local_llm_model: str = "Qwen/Qwen3-0.6B"
    local_llm_model_placeholder: str = "local-model"
    default_openai_model: str = "gpt-4.1-mini"

    hf_token: str | None = None
    hf_inference_provider: str | None = "auto"
    hf_embedding_model: str | None = None

    embedding_model: str = "infgrad/Jasper-Token-Compression-600M"
    embedding_device: str = "cpu"
    embedding_batch_size: int = 4
    embedding_trust_remote_code: bool = True
    embedding_query_prompt_name: str | None = "query"
    embedding_compression_ratio: float | None = 0.5
    embedding_tokenizer_padding_side: str | None = "left"

    chunk_target_chars: int = 800
    chunk_max_chars: int = 900
    chunk_overlap_chars: int = 120
    chunk_verification_enabled: bool = True
    chunk_verification_max_windows: int = 4
    chunk_verification_trace_enabled: bool = False
    top_k: int = 6
    max_evidence_chunks: int = 6
    max_context_chars: int = 10000
    min_retrieval_score: float = 0.35
    quality_max_plan_queries: int = 3
    quality_candidate_pool_size: int = 12
    quality_max_selected_chunks: int = 4
    llm_trace_enabled: bool = False
    llm_trace_max_chars: int = 16000

    max_upload_mb: int = 15
    allowed_extensions: str = ".pdf,.docx"
    queue_stale_after_minutes: int = 10

    data_dir: Path = Field(default_factory=lambda: Path("data"))
    answer_no_match_text: str = "I could not find this information in the uploaded document."

    @property
    def allowed_extensions_set(self) -> set[str]:
        return {item.strip().lower() for item in self.allowed_extensions.split(",") if item.strip()}

    @staticmethod
    def _clean_optional(value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @property
    def has_openai_api_key(self) -> bool:
        configured = self._clean_optional(self.openai_api_key)
        return configured is not None and configured != self.local_llm_api_key

    @property
    def llm_mode(self) -> str:
        return "openai" if self.has_openai_api_key else "local"

    @property
    def effective_openai_base_url(self) -> str | None:
        configured = self._clean_optional(self.openai_base_url)
        if configured:
            return configured
        if self.has_openai_api_key:
            return None
        return self.local_llm_base_url

    @property
    def effective_openai_api_key(self) -> str:
        configured = self._clean_optional(self.openai_api_key)
        if configured and configured != self.local_llm_api_key:
            return configured
        return self.local_llm_api_key

    @property
    def effective_openai_model(self) -> str:
        configured = self._clean_optional(self.openai_model)
        if configured and not (
            self.llm_mode == "local" and configured == self.local_llm_model_placeholder
        ):
            return configured
        if self.has_openai_api_key:
            return self.default_openai_model
        return self.local_llm_model

    @property
    def llm_unavailable_message(self) -> str:
        if self.llm_mode == "local":
            return (
                "Local LLM unavailable. "
                f"Check {self.effective_openai_base_url} and model {self.effective_openai_model}."
            )
        return "OpenAI unavailable. Check OPENAI_API_KEY, OPENAI_BASE_URL, and network access."

    @property
    def local_llm_unavailable_message(self) -> str:
        return (
            "Local LLM unavailable. "
            f"Check {self.local_llm_base_url} and model {self.local_llm_model}."
        )

    @property
    def hosted_then_local_llm_unavailable_message(self) -> str:
        return (
            "Hosted LLM failed and local fallback is unavailable. "
            f"Check OPENAI_BASE_URL/OPENAI_API_KEY plus local fallback {self.local_llm_base_url} "
            f"with model {self.local_llm_model}."
        )

    @property
    def use_hf_inference_embeddings(self) -> bool:
        return self._clean_optional(self.hf_token) is not None

    @property
    def effective_hf_inference_provider(self) -> str | None:
        return self._clean_optional(self.hf_inference_provider)

    @property
    def effective_hf_embedding_model(self) -> str:
        configured = self._clean_optional(self.hf_embedding_model)
        if configured:
            return configured
        return self.embedding_model


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
