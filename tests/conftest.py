from __future__ import annotations

import json
import math
import pickle
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient


def keyword_vector(text: str) -> np.ndarray:
    lowered = text.lower()
    buckets = np.array(
        [
            sum(word in lowered for word in ["python", "fastapi", "postgresql", "redis", "docker", "celery", "role", "mandatory"]),
            sum(word in lowered for word in ["priya", "raghav", "asha", "neel", "candidate"]),
            sum(word in lowered for word in ["policy", "score", "feedback", "panel", "system design"]),
            sum(word in lowered for word in ["llm", "faiss", "retrieval", "source", "grounded"]),
        ],
        dtype="float32",
    )
    norm = math.sqrt(float((buckets ** 2).sum()))
    return buckets if norm == 0 else buckets / norm


class FakeLLM:
    def complete(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        trace_label: str | None = None,
        **_: object,
    ) -> str:
        if "You are verifying document chunk boundaries after deterministic chunking." in prompt:
            decisions = []
            for line in prompt.splitlines():
                if not line.startswith("Boundary:"):
                    continue
                left_text, right_text = line.split(":", 1)[1].strip().split("-", 1)
                decisions.append(
                    {
                        "left_chunk_index": int(left_text),
                        "right_chunk_index": int(right_text),
                        "action": "keep",
                        "reason": "The chunks are independently meaningful.",
                    }
                )
            return json.dumps({"decisions": decisions})

        if "Rewrite the user's latest question" in prompt:
            if "Which of those are mandatory?" in prompt:
                return "Which of the listed skills are mandatory for this role?"
            return prompt.split("Latest question:", 1)[-1].strip()

        if "routing a document question before retrieval" in prompt:
            question_match = re.search(r"Question:\s*(.+?)\n\nSelected document roster:", prompt, re.DOTALL)
            question = question_match.group(1).strip().lower() if question_match else ""
            document_ids = re.findall(r"Document ID:\s*([^\n]+)", prompt)
            if any(term in question for term in ["summarize", "summary", "overall", "highlights", "compare"]):
                targets = document_ids if ("compare" in question or "documents" in question) else document_ids[:1]
                return json.dumps(
                    {
                        "chunk_scope": "all_chunks",
                        "target_document_ids": targets,
                        "reason": "This question needs full-document context.",
                        "document_mentions": [],
                    }
                )
            return json.dumps(
                {
                    "chunk_scope": "partial_chunks",
                    "target_document_ids": document_ids[:1] or document_ids,
                    "reason": "A focused retrieval path should be enough.",
                    "document_mentions": [],
                }
            )

        if "planning deeper retrieval" in prompt:
            lowered = prompt.lower()
            if "best matches" in lowered:
                return json.dumps(
                    {
                        "queries": [
                            "backend role requirements FastAPI Redis PostgreSQL Celery",
                            "candidate profile backend ownership FastAPI Celery",
                        ],
                        "focus": "backend fit and candidate evidence",
                    }
                )
            if "must-have skills" in lowered or "mandatory" in lowered:
                return json.dumps(
                    {
                        "queries": ["Must-have skills Python FastAPI PostgreSQL Redis Docker Celery"],
                        "focus": "required skills",
                    }
                )
            return json.dumps({"queries": [], "focus": "direct lookup"})

        if "selecting the best evidence chunks" in prompt:
            chunk_ids = [
                line.split(":", 1)[1].strip()
                for line in prompt.splitlines()
                if line.startswith("Chunk ID:")
            ]
            return json.dumps(
                {
                    "verdict": "sufficient",
                    "selected_chunk_ids": chunk_ids[: min(4, len(chunk_ids))],
                    "refined_query": None,
                    "reason": "Top chunks already cover the question.",
                }
            )

        chunk_ids = []
        for line in prompt.splitlines():
            if line.startswith("Chunk ID:"):
                chunk_ids.append(line.split(":", 1)[1].strip())

        lowered = prompt.lower()
        if "summarize this document" in lowered:
            target = ",".join(chunk_ids[:3]) if len(chunk_ids) >= 3 else (chunk_ids[0] if chunk_ids else "chunk-1")
            return f"The document provides a broad overview of the subject, covering key background, skills, projects, and other supporting details. [[{target}]]"
        if "summarize this candidate profile" in lowered or "overall background, skills, and experience" in lowered:
            target = ",".join(chunk_ids[:3]) if len(chunk_ids) >= 3 else (chunk_ids[0] if chunk_ids else "chunk-1")
            return f"The document describes an AI/ML software developer with strong Python, LLM, computer vision, and backend project experience across multiple roles and academic training. [[{target}]]"
        if "main highlights across this resume" in lowered or "overview of this document" in lowered:
            target = ",".join(chunk_ids[:3]) if len(chunk_ids) >= 3 else (chunk_ids[0] if chunk_ids else "chunk-1")
            return f"The resume highlights software engineering work in AI/ML systems, several end-to-end projects, and formal computer science degrees from IIT Delhi. [[{target}]]"
        if "strong fit based on the full resume" in lowered:
            target = ",".join(chunk_ids[:4]) if len(chunk_ids) >= 4 else (chunk_ids[0] if chunk_ids else "chunk-1")
            return f"The candidate appears strong because the resume combines core engineering skills, applied AI projects, and relevant professional experience. [[{target}]]"
        if "compare all selected documents" in lowered or "compare these documents" in lowered:
            if len(chunk_ids) >= 2:
                target = f"{chunk_ids[0]},{chunk_ids[-1]}"
            else:
                target = chunk_ids[0] if chunk_ids else "chunk-1"
            return f"The documents differ in purpose: one describes role requirements and another summarizes candidate qualifications. [[{target}]]"
        if "must-have skills" in lowered or "mandatory" in lowered:
            target = chunk_ids[0] if chunk_ids else "chunk-1"
            return f"The must-have skills are Python, FastAPI, PostgreSQL, Redis, Docker, REST APIs, and Celery/background jobs. [[{target}]]"
        if "best matches" in lowered:
            target = ",".join(chunk_ids[:2]) if len(chunk_ids) >= 2 else (chunk_ids[0] if chunk_ids else "chunk-1")
            return f"Priya Nair is the strongest match because she has FastAPI, Celery, Redis, PostgreSQL, and backend ownership experience. [[{target}]]"
        if "below 3" in lowered:
            target = chunk_ids[0] if chunk_ids else "chunk-1"
            return f"A system design score below 3 triggers a panel review before a hire recommendation can proceed. [[{target}]]"
        return "NO_ANSWER"


def fake_build_index(embeddings: np.ndarray) -> tuple[bytes, int]:
    return pickle.dumps(embeddings), embeddings.shape[1]


def fake_search_index(index_bytes: bytes, query_vector: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
    embeddings = pickle.loads(index_bytes)
    scores = embeddings @ query_vector
    ranked_indices = np.argsort(scores)[::-1][:top_k]
    return scores[ranked_indices], ranked_indices.astype(int)


@pytest.fixture()
def app_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    db_path = tmp_path / "test.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379/9")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:8000/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "local-dev")
    monkeypatch.setenv("OPENAI_MODEL", "local-model")
    monkeypatch.setenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

    from app.core.config import get_settings
    from app.db.session import clear_engine_cache

    get_settings.cache_clear()
    clear_engine_cache()

    from app.db.base import Base
    from app.db.session import get_engine
    from app.models import entities  # noqa: F401

    Base.metadata.create_all(bind=get_engine())
    yield
    Base.metadata.drop_all(bind=get_engine())


@pytest.fixture()
def client(app_environment, monkeypatch: pytest.MonkeyPatch):
    from app.main import create_app
    from app.services import qa_service
    from app.services.document_service import enqueue_document_processing

    monkeypatch.setattr(
        "app.services.document_service.enqueue_document_processing",
        lambda document_id: SimpleNamespace(id=f"task-{document_id}"),
    )
    monkeypatch.setattr("app.services.qa_service.OpenAICompatibleClient", FakeLLM)
    monkeypatch.setattr("app.rag.chunk_verification.OpenAICompatibleClient", FakeLLM)
    monkeypatch.setattr(
        "app.services.document_processor.embed_texts",
        lambda texts: np.asarray([keyword_vector(text) for text in texts], dtype="float32"),
    )
    monkeypatch.setattr("app.services.document_processor.build_index", fake_build_index)
    monkeypatch.setattr(
        "app.rag.retrieval.embed_query",
        lambda text: keyword_vector(text),
    )
    monkeypatch.setattr("app.rag.retrieval.search_index", fake_search_index)

    return TestClient(create_app())
