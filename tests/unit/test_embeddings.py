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


class FakeHFClient:
    def __init__(self, response) -> None:
        self.response = response
        self.calls = []

    def feature_extraction(self, texts, **kwargs):
        self.calls.append({"texts": texts, **kwargs})
        return self.response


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


def test_embed_query_uses_hf_inference_when_token_present(monkeypatch) -> None:
    client = FakeHFClient([[0.1, 0.2, 0.3]])
    settings = Settings(
        _env_file=None,
        hf_token="hf_test",
        embedding_model="infgrad/Jasper-Token-Compression-600M",
        hf_embedding_model="Qwen/Qwen3-Embedding-8B",
        embedding_query_prompt_name="query",
    )

    monkeypatch.setattr(embeddings, "get_hf_inference_client", lambda: client)
    monkeypatch.setattr(embeddings, "get_settings", lambda: settings)

    vector = embeddings.embed_query("What is in the document?")

    assert vector.shape == (3,)
    assert client.calls[0]["texts"] == ["What is in the document?"]
    assert client.calls[0]["model"] == "Qwen/Qwen3-Embedding-8B"
    assert client.calls[0]["normalize"] is True
    assert client.calls[0]["prompt_name"] == "query"


def test_embed_texts_hf_inference_normalizes_single_vector_shape(monkeypatch) -> None:
    client = FakeHFClient([0.1, 0.2, 0.3])
    settings = Settings(
        _env_file=None,
        hf_token="hf_test",
        embedding_model="infgrad/Jasper-Token-Compression-600M",
        embedding_query_prompt_name=None,
    )

    monkeypatch.setattr(embeddings, "get_hf_inference_client", lambda: client)
    monkeypatch.setattr(embeddings, "get_settings", lambda: settings)

    matrix = embeddings.embed_texts(["hello world"])

    assert matrix.shape == (1, 3)
    assert "prompt_name" not in client.calls[0]


def test_embed_query_falls_back_to_local_model_when_hf_inference_fails(monkeypatch) -> None:
    class FailingHFClient:
        def feature_extraction(self, texts, **kwargs):
            raise RuntimeError("router unavailable")

    model = QueryAwareModel()
    settings = Settings(
        _env_file=None,
        hf_token="hf_test",
        hf_embedding_model="Qwen/Qwen3-Embedding-8B",
        embedding_model="infgrad/Jasper-Token-Compression-600M",
        embedding_batch_size=4,
        embedding_query_prompt_name="query",
        embedding_compression_ratio=0.5,
    )

    monkeypatch.setattr(embeddings, "get_hf_inference_client", lambda: FailingHFClient())
    monkeypatch.setattr(embeddings, "get_embedding_model", lambda: model)
    monkeypatch.setattr(embeddings, "get_settings", lambda: settings)

    vector = embeddings.embed_query("What is in the document?")

    assert vector.shape == (3,)
    assert model.calls[0]["prompt_name"] == "query"
