import json

import pytest

from app.rag.chunk_verification import verify_semantic_chunks
from app.rag.types import ChunkDraft
from app.services.llm_client import LLMUnavailableError


class BatchVerificationLLM:
    def __init__(self, responses: list[str | Exception]) -> None:
        self.responses = list(responses)
        self.prompts: list[str] = []

    def complete(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        trace_label: str | None = None,
        **_: object,
    ) -> str:
        self.prompts.append(prompt)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class FakeVerificationLLM:
    def __init__(self, response: str) -> None:
        self.response = response

    def complete(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        trace_label: str | None = None,
        **_: object,
    ) -> str:
        return self.response


def make_chunk(index: int, section_title: str, raw_text: str) -> ChunkDraft:
    return ChunkDraft(
        chunk_index=index,
        raw_text=raw_text,
        contextual_text=f"Document: Candidate Resume | Section: {section_title}\n\n{raw_text}",
        section_title=section_title,
        heading_path=["Candidate Resume", section_title],
        page_number=1,
        metadata={"document_title": "Candidate Resume"},
    )


def test_chunk_verification_merges_llm_approved_boundary() -> None:
    chunks = [
        make_chunk(0, "Campus Attendance System:", "Designed and implemented a robust attendance system."),
        make_chunk(1, "Campus Attendance System:", "The system used edge devices and a central hub for synchronization."),
    ]

    verified = verify_semantic_chunks(
        "Candidate Resume",
        chunks,
        llm=FakeVerificationLLM(
            '{"decisions":[{"left_chunk_index":0,"right_chunk_index":1,"action":"merge","reason":"The second chunk clearly continues the same project description."}]}'
        ),
    )

    assert len(verified) == 1
    assert "robust attendance system" in verified[0].raw_text
    assert "edge devices and a central hub" in verified[0].raw_text
    assert verified[0].metadata["verification_status"] == "verified"
    assert verified[0].metadata["verification_action"] == "merge"
    assert verified[0].metadata["verified_from_chunk_indices"] == [0, 1]


def test_chunk_verification_reviews_all_adjacent_boundaries_in_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "app.rag.chunk_verification.get_settings",
        lambda: __import__("app.core.config", fromlist=["Settings"]).Settings(
            _env_file=None,
            chunk_verification_max_windows=2,
        ),
    )
    chunks = [
        make_chunk(0, "Section A", "Alpha statement."),
        make_chunk(1, "Section B", "Bravo statement."),
        make_chunk(2, "Section C", "Charlie statement."),
        make_chunk(3, "Section D", "Delta statement."),
    ]
    llm = BatchVerificationLLM(
        [
            json.dumps(
                {
                    "decisions": [
                        {"left_chunk_index": 0, "right_chunk_index": 1, "action": "keep", "reason": "Different units."},
                        {"left_chunk_index": 1, "right_chunk_index": 2, "action": "merge", "reason": "Continuation."},
                    ]
                }
            ),
            json.dumps(
                {
                    "decisions": [
                        {"left_chunk_index": 2, "right_chunk_index": 3, "action": "keep", "reason": "Separate topic."}
                    ]
                }
            ),
        ]
    )

    verified = verify_semantic_chunks("Candidate Resume", chunks, llm=llm)

    assert len(llm.prompts) == 2
    assert "Boundary: 0-1" in llm.prompts[0]
    assert "Boundary: 1-2" in llm.prompts[0]
    assert "Boundary: 2-3" in llm.prompts[1]
    assert len(verified) == 3
    assert verified[1].metadata["verification_action"] == "merge"
    assert verified[1].metadata["verified_from_chunk_indices"] == [1, 2]


def test_chunk_verification_falls_back_on_invalid_response() -> None:
    chunks = [
        make_chunk(0, "Campus Attendance System:", "Designed and implemented a robust attendance system."),
        make_chunk(1, "Campus Attendance System:", "The system used edge devices and a central hub for synchronization."),
    ]

    verified = verify_semantic_chunks(
        "Candidate Resume",
        chunks,
        llm=FakeVerificationLLM("NO_ANSWER"),
    )

    assert len(verified) == 2
    assert verified[0].metadata["verification_status"] == "skipped_invalid_response"
    assert verified[1].metadata["verification_status"] == "skipped_invalid_response"
    assert verified[0].metadata["verified_from_chunk_indices"] == [0]


def test_chunk_verification_marks_chunks_unavailable_when_both_verifiers_fail() -> None:
    chunks = [
        make_chunk(0, "Campus Attendance System:", "Designed and implemented a robust attendance system."),
        make_chunk(1, "Campus Attendance System:", "The system used edge devices and a central hub for synchronization."),
    ]

    verified = verify_semantic_chunks(
        "Candidate Resume",
        chunks,
        llm=BatchVerificationLLM([LLMUnavailableError("both verifiers failed")]),
    )

    assert len(verified) == 2
    assert verified[0].metadata["verification_status"] == "skipped_llm_unavailable"
    assert verified[1].metadata["verification_status"] == "skipped_llm_unavailable"


def test_chunk_verification_preserves_successful_batches_before_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "app.rag.chunk_verification.get_settings",
        lambda: __import__("app.core.config", fromlist=["Settings"]).Settings(
            _env_file=None,
            chunk_verification_max_windows=1,
        ),
    )
    chunks = [
        make_chunk(0, "Section A", "Alpha statement."),
        make_chunk(1, "Section B", "Bravo statement."),
        make_chunk(2, "Section C", "Charlie statement."),
    ]
    llm = BatchVerificationLLM(
        [
            json.dumps(
                {
                    "decisions": [
                        {"left_chunk_index": 0, "right_chunk_index": 1, "action": "merge", "reason": "Continuation."}
                    ]
                }
            ),
            LLMUnavailableError("second batch failed"),
        ]
    )

    verified = verify_semantic_chunks("Candidate Resume", chunks, llm=llm)

    assert len(llm.prompts) == 2
    assert len(verified) == 2
    assert verified[0].metadata["verification_status"] == "verified_partial"
    assert verified[0].metadata["verification_action"] == "merge"
    assert verified[0].metadata["verified_from_chunk_indices"] == [0, 1]
    assert verified[0].metadata["verification_completed_batches"] == 1
