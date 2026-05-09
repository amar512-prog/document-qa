from app.rag.chunk_verification import verify_semantic_chunks
from app.rag.types import ChunkDraft


class FakeVerificationLLM:
    def __init__(self, response: str) -> None:
        self.response = response

    def complete(self, prompt: str, *, system_prompt: str | None = None) -> str:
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
