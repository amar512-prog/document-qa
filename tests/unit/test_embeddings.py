import numpy as np

from app.core.config import Settings
from app.rag import embeddings


class QueryAwareModel:
    def __init__(self) -> None:
        self.calls = []

    def encode(
        self,
        texts,
        *,
        batch_size,
        normalize_embeddings,
        convert_to_numpy,
        show_progress_bar,
        prompt_name=None,
        compression_ratio=None,
    ):
        self.calls.append(
            {
                "texts": texts,
                "batch_size": batch_size,
                "normalize_embeddings": normalize_embeddings,
                "convert_to_numpy": convert_to_numpy,
                "show_progress_bar": show_progress_bar,
                "prompt_name": prompt_name,
                "compression_ratio": compression_ratio,
            }
        )
        return np.ones((len(texts), 3), dtype=np.float32)


class PlainModel:
    def __init__(self) -> None:
        self.calls = []

    def encode(
        self,
        texts,
        *,
        batch_size,
        normalize_embeddings,
        convert_to_numpy,
        show_progress_bar,
    ):
        self.calls.append(
            {
                "texts": texts,
                "batch_size": batch_size,
                "normalize_embeddings": normalize_embeddings,
                "convert_to_numpy": convert_to_numpy,
                "show_progress_bar": show_progress_bar,
            }
        )
        return np.ones((len(texts), 2), dtype=np.float32)


def test_embed_query_passes_jasper_specific_kwargs_when_supported(monkeypatch) -> None:
    model = QueryAwareModel()
    settings = Settings(
        _env_file=None,
        embedding_batch_size=4,
        embedding_query_prompt_name="query",
        embedding_compression_ratio=0.5,
    )

    monkeypatch.setattr(embeddings, "get_embedding_model", lambda: model)
    monkeypatch.setattr(embeddings, "get_settings", lambda: settings)

    vector = embeddings.embed_query("What is in the document?")

    assert vector.shape == (3,)
    assert model.calls[0]["prompt_name"] == "query"
    assert model.calls[0]["compression_ratio"] == 0.5


def test_embed_query_skips_extra_kwargs_when_model_does_not_support_them(monkeypatch) -> None:
    model = PlainModel()
    settings = Settings(
        _env_file=None,
        embedding_batch_size=4,
        embedding_query_prompt_name="query",
        embedding_compression_ratio=0.5,
    )

    monkeypatch.setattr(embeddings, "get_embedding_model", lambda: model)
    monkeypatch.setattr(embeddings, "get_settings", lambda: settings)

    vector = embeddings.embed_query("What is in the document?")

    assert vector.shape == (2,)
    assert "prompt_name" not in model.calls[0]
