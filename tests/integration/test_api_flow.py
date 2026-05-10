from pathlib import Path

from app.core.config import Settings
from app.rag.types import GroundedAnswer
from app.services.llm_client import LLMUnavailableError
from app.db.session import session_scope
from app.models.entities import Document, DocumentChunk
from app.services.document_processor import process_document


ROOT = Path(__file__).resolve().parents[2]


def upload_sample_document(client, relative_path: str) -> str:
    sample_file = ROOT / "sample_docs" / relative_path
    with sample_file.open("rb") as handle:
        response = client.post("/documents", files={"file": (sample_file.name, handle, "application/pdf")})
    assert response.status_code == 202
    return response.json()["document_id"]


def test_upload_process_and_question_flow(client) -> None:
    sample_file = ROOT / "sample_docs" / "complete_backend_hiring_packet.pdf"
    with sample_file.open("rb") as handle:
        response = client.post("/documents", files={"file": (sample_file.name, handle, "application/pdf")})

    assert response.status_code == 202
    payload = response.json()
    document_id = payload["document_id"]
    assert payload["task_id"].startswith("task-")

    status_before = client.get(f"/documents/{document_id}/status")
    assert status_before.status_code == 200
    assert status_before.json()["status"] == "queued"

    process_document(document_id)

    status_after = client.get(f"/documents/{document_id}/status")
    assert status_after.status_code == 200
    assert status_after.json()["status"] == "ready"
    assert status_after.json()["processing_stage"] == "ready"
    assert status_after.json()["chunk_count"] > 0

    with session_scope() as db:
        chunk_rows = (
            db.query(DocumentChunk)
            .filter(DocumentChunk.document_id == document_id)
            .order_by(DocumentChunk.chunk_index.asc())
            .all()
        )
        assert chunk_rows
        assert {chunk.metadata_json["verification_status"] for chunk in chunk_rows} == {"verified"}

    first_answer = client.post(
        f"/documents/{document_id}/questions",
        json={"question": "What are the must-have skills for this role?"},
    )
    assert first_answer.status_code == 200
    first_payload = first_answer.json()
    assert first_payload["status"] == "answered"
    assert first_payload["conversation_id"]
    assert first_payload["sources"]
    assert first_payload["retrieval_mode"] == "latency"
    assert first_payload["sources"][0]["document_id"] == document_id

    follow_up = client.post(
        f"/conversations/{first_payload['conversation_id']}/questions",
        json={"question": "Which of those are mandatory?"},
    )
    assert follow_up.status_code == 200
    follow_payload = follow_up.json()
    assert follow_payload["conversation_id"] == first_payload["conversation_id"]
    assert "mandatory" in follow_payload["rewritten_query"].lower()


def test_multi_document_conversation_flow(client) -> None:
    role_document_id = upload_sample_document(client, "complete_backend_hiring_packet.pdf")
    candidates_document_id = upload_sample_document(client, "candidate_profiles_packet.pdf")

    process_document(role_document_id)
    process_document(candidates_document_id)

    first_answer = client.post(
        "/questions",
        json={
            "question": "Which candidate best matches the role?",
            "document_ids": [role_document_id, candidates_document_id],
        },
    )
    assert first_answer.status_code == 200
    first_payload = first_answer.json()
    assert first_payload["status"] == "answered"
    assert first_payload["conversation_id"]
    assert first_payload["sources"]
    assert first_payload["retrieval_mode"] == "latency"
    assert all(source["document_id"] for source in first_payload["sources"])

    conversation = client.get(f"/conversations/{first_payload['conversation_id']}")
    assert conversation.status_code == 200
    conversation_payload = conversation.json()
    assert conversation_payload["document_id"] == role_document_id
    assert conversation_payload["document_ids"] == [role_document_id, candidates_document_id]
    assert [document["id"] for document in conversation_payload["documents"]] == [role_document_id, candidates_document_id]

    follow_up = client.post(
        f"/conversations/{first_payload['conversation_id']}/questions",
        json={"question": "Which of those are mandatory?"},
    )
    assert follow_up.status_code == 200
    follow_payload = follow_up.json()
    assert follow_payload["conversation_id"] == first_payload["conversation_id"]
    assert "mandatory" in follow_payload["rewritten_query"].lower()
    assert any(source["document_id"] == role_document_id for source in follow_payload["sources"])


def test_ask_before_ready_returns_conflict(client) -> None:
    sample_file = ROOT / "sample_docs" / "candidate_profiles_packet.pdf"
    with sample_file.open("rb") as handle:
        response = client.post("/documents", files={"file": (sample_file.name, handle, "application/pdf")})
    document_id = response.json()["document_id"]

    answer = client.post(
        f"/documents/{document_id}/questions",
        json={"question": "Which candidate best matches the role?"},
    )
    assert answer.status_code == 409


def test_quality_retrieval_mode_flow(client) -> None:
    document_id = upload_sample_document(client, "complete_backend_hiring_packet.pdf")
    process_document(document_id)

    answer = client.post(
        f"/documents/{document_id}/questions",
        json={"question": "What are the must-have skills for this role?", "retrieval_mode": "quality"},
    )

    assert answer.status_code == 200
    payload = answer.json()
    assert payload["status"] == "answered"
    assert payload["retrieval_mode"] == "quality"
    assert payload["sources"]


def test_single_document_summary_uses_all_chunks(client, monkeypatch) -> None:
    document_id = upload_sample_document(client, "candidate_profiles_packet.pdf")
    process_document(document_id)
    observed = {}

    original_loader = __import__("app.services.qa_service", fromlist=["load_all_chunk_evidence"]).load_all_chunk_evidence

    def capture_all_chunk_evidence(db, *, documents):
        hits = original_loader(db, documents=documents)
        observed["count"] = len(hits)
        observed["document_ids"] = [document.id for document in documents]
        return hits

    monkeypatch.setattr("app.services.qa_service.load_all_chunk_evidence", capture_all_chunk_evidence)

    answer = client.post(
        f"/documents/{document_id}/questions",
        json={"question": "Summarize this document."},
    )

    assert answer.status_code == 200
    payload = answer.json()
    assert payload["status"] == "answered"
    assert payload["sources"]

    with session_scope() as db:
        document = db.get(Document, document_id)
        assert document is not None
        assert observed["count"] == document.chunk_count
        assert observed["document_ids"] == [document_id]


def test_multi_document_compare_uses_all_selected_documents(client, monkeypatch) -> None:
    role_document_id = upload_sample_document(client, "complete_backend_hiring_packet.pdf")
    candidates_document_id = upload_sample_document(client, "candidate_profiles_packet.pdf")

    process_document(role_document_id)
    process_document(candidates_document_id)
    observed = {}

    original_loader = __import__("app.services.qa_service", fromlist=["load_all_chunk_evidence"]).load_all_chunk_evidence

    def capture_all_chunk_evidence(db, *, documents):
        hits = original_loader(db, documents=documents)
        observed["count"] = len(hits)
        observed["document_ids"] = [document.id for document in documents]
        return hits

    monkeypatch.setattr("app.services.qa_service.load_all_chunk_evidence", capture_all_chunk_evidence)

    answer = client.post(
        "/questions",
        json={
            "question": "Compare these documents.",
            "document_ids": [role_document_id, candidates_document_id],
        },
    )

    assert answer.status_code == 200
    payload = answer.json()
    assert payload["status"] == "answered"
    assert payload["sources"]
    assert {source["document_id"] for source in payload["sources"]} == {role_document_id, candidates_document_id}
    assert observed["document_ids"] == [role_document_id, candidates_document_id]
    assert observed["count"] > 0


def test_ask_after_embedding_model_change_returns_reprocess_conflict(client, monkeypatch) -> None:
    sample_file = ROOT / "sample_docs" / "complete_backend_hiring_packet.pdf"
    with sample_file.open("rb") as handle:
        response = client.post("/documents", files={"file": (sample_file.name, handle, "application/pdf")})

    document_id = response.json()["document_id"]
    process_document(document_id)

    monkeypatch.setattr(
        "app.services.document_service.get_settings",
        lambda: Settings(_env_file=None, embedding_model="different/test-model"),
    )

    answer = client.post(
        f"/documents/{document_id}/questions",
        json={"question": "What are the must-have skills for this role?"},
    )
    assert answer.status_code == 409
    assert "Reprocess or re-upload the document" in answer.json()["detail"]


def test_invalid_file_type_returns_415(client, tmp_path) -> None:
    sample_file = tmp_path / "notes.txt"
    sample_file.write_text("not a supported file", encoding="utf-8")

    with sample_file.open("rb") as handle:
        response = client.post("/documents", files={"file": (sample_file.name, handle, "text/plain")})

    assert response.status_code == 415


def test_llm_unavailable_returns_503(client, monkeypatch) -> None:
    class UnavailableLLM:
        def complete(self, prompt: str, *, system_prompt: str | None = None) -> str:
            raise LLMUnavailableError("LLM unavailable. Check OPENAI_BASE_URL and model server.")

    monkeypatch.setattr("app.services.qa_service.OpenAICompatibleClient", UnavailableLLM)

    sample_file = ROOT / "sample_docs" / "complete_backend_hiring_packet.pdf"
    with sample_file.open("rb") as handle:
        response = client.post("/documents", files={"file": (sample_file.name, handle, "application/pdf")})

    document_id = response.json()["document_id"]
    process_document(document_id)

    answer = client.post(
        f"/documents/{document_id}/questions",
        json={"question": "What are the must-have skills for this role?"},
    )
    assert answer.status_code == 503
    assert answer.json()["detail"] == "LLM unavailable. Check OPENAI_BASE_URL and model server."


def test_malformed_local_answer_falls_back_to_grounded_evidence(client, monkeypatch) -> None:
    class CitationOnlyLLM:
        def complete(self, prompt: str, *, system_prompt: str | None = None) -> str:
            if "Rewrite the user's latest question" in prompt:
                return "What are the must-have skills for this role?"
            return "[[chunk-1]]"

    monkeypatch.setattr("app.services.qa_service.OpenAICompatibleClient", CitationOnlyLLM)
    monkeypatch.setattr(
        "app.services.qa_service.verify_grounded_answer",
        lambda raw_answer, hits: GroundedAnswer(
            answer="I could not find this information in the uploaded document.",
            cited_chunk_ids=[],
            status="no_answer",
        ),
    )
    monkeypatch.setattr(
        "app.services.qa_service.build_extractive_fallback_answer",
        lambda question, hits: GroundedAnswer(
            answer="Python, FastAPI, PostgreSQL, Redis, Docker, REST APIs, and Celery/background jobs are mandatory.",
            cited_chunk_ids=[hits[0].chunk_id],
            status="answered",
        ),
    )

    sample_file = ROOT / "sample_docs" / "complete_backend_hiring_packet.pdf"
    with sample_file.open("rb") as handle:
        response = client.post("/documents", files={"file": (sample_file.name, handle, "application/pdf")})

    document_id = response.json()["document_id"]
    process_document(document_id)

    answer = client.post(
        f"/documents/{document_id}/questions",
        json={"question": "What are the must-have skills for this role?"},
    )
    assert answer.status_code == 200
    payload = answer.json()
    assert payload["status"] == "answered"
    assert payload["sources"]
    assert "Python" in payload["answer"]
