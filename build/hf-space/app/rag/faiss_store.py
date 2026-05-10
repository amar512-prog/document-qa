from __future__ import annotations

import numpy as np


def build_index(embeddings: np.ndarray) -> tuple[bytes, int]:
    import faiss

    if embeddings.size == 0:
        raise ValueError("Cannot build a FAISS index with no embeddings.")
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)
    serialized = faiss.serialize_index(index)
    return bytes(serialized), dimension


def search_index(index_bytes: bytes, query_vector: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
    import faiss

    index = faiss.deserialize_index(np.frombuffer(index_bytes, dtype="uint8").copy())
    scores, indices = index.search(np.asarray([query_vector], dtype="float32"), top_k)
    return scores[0], indices[0]
