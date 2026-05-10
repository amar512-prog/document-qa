from __future__ import annotations

import inspect
import logging
from functools import lru_cache

import numpy as np

from app.core.config import get_settings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_embedding_model():
    from sentence_transformers import SentenceTransformer

    settings = get_settings()
    init_kwargs: dict[str, object] = {
        "device": settings.embedding_device,
    }
    if settings.embedding_trust_remote_code:
        init_kwargs["trust_remote_code"] = True

    tokenizer_kwargs = _build_tokenizer_kwargs(settings)
    if tokenizer_kwargs:
        init_kwargs["tokenizer_kwargs"] = tokenizer_kwargs

    model_kwargs = _build_model_kwargs(settings)
    if model_kwargs:
        init_kwargs["model_kwargs"] = model_kwargs

    return SentenceTransformer(settings.embedding_model, **init_kwargs)


@lru_cache(maxsize=1)
def get_hf_inference_client():
    from huggingface_hub import InferenceClient

    settings = get_settings()
    init_kwargs: dict[str, object] = {
        "api_key": settings.hf_token,
    }
    if settings.effective_hf_inference_provider:
        init_kwargs["provider"] = settings.effective_hf_inference_provider
    return InferenceClient(**init_kwargs)


def embed_texts(texts: list[str], *, is_query: bool = False) -> np.ndarray:
    settings = get_settings()
    if settings.use_hf_inference_embeddings:
        try:
            return _embed_texts_via_hf_api(texts, is_query=is_query)
        except Exception as exc:
            logger.warning("HF embedding API failed; falling back to local embedder: %s", exc)
            return _embed_texts_locally(texts, is_query=is_query)

    return _embed_texts_locally(texts, is_query=is_query)


def _embed_texts_locally(texts: list[str], *, is_query: bool) -> np.ndarray:
    settings = get_settings()
    model = get_embedding_model()
    encode_kwargs = {
        "batch_size": settings.embedding_batch_size,
        "normalize_embeddings": True,
        "convert_to_numpy": True,
        "show_progress_bar": False,
    }
    supported_kwargs = _get_supported_encode_kwargs(model)
    if is_query and settings.embedding_query_prompt_name and "prompt_name" in supported_kwargs:
        encode_kwargs["prompt_name"] = settings.embedding_query_prompt_name
    if settings.embedding_compression_ratio is not None and "compression_ratio" in supported_kwargs:
        encode_kwargs["compression_ratio"] = settings.embedding_compression_ratio

    embeddings = model.encode(texts, **encode_kwargs)
    return embeddings.astype("float32")


def embed_query(text: str) -> np.ndarray:
    return embed_texts([text], is_query=True)[0]


def _embed_texts_via_hf_api(texts: list[str], *, is_query: bool) -> np.ndarray:
    settings = get_settings()
    client = get_hf_inference_client()
    request_kwargs: dict[str, object] = {
        "model": settings.effective_hf_embedding_model,
        "normalize": True,
    }
    if is_query and settings.embedding_query_prompt_name:
        request_kwargs["prompt_name"] = settings.embedding_query_prompt_name

    response = client.feature_extraction(texts, **request_kwargs)
    embeddings = np.asarray(response, dtype="float32")
    if embeddings.ndim == 1:
        embeddings = embeddings.reshape(1, -1)
    return embeddings


def _build_tokenizer_kwargs(settings) -> dict[str, object]:
    if not settings.embedding_tokenizer_padding_side:
        return {}
    return {"padding_side": settings.embedding_tokenizer_padding_side}


def _build_model_kwargs(settings) -> dict[str, object]:
    model_kwargs: dict[str, object] = {}
    if settings.embedding_trust_remote_code:
        model_kwargs["trust_remote_code"] = True
    return model_kwargs


def _get_supported_encode_kwargs(model) -> set[str]:
    return set(inspect.signature(model.encode).parameters)
