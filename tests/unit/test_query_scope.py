from __future__ import annotations

from types import SimpleNamespace

from app.rag.query_scope import determine_query_scope, heuristic_query_scope


class ScopeLLM:
    def __init__(self, response: str) -> None:
        self.response = response

    def complete(self, prompt: str, *, system_prompt: str | None = None) -> str:
        return self.response


def make_document(document_id: str, title: str, filename: str) -> SimpleNamespace:
    return SimpleNamespace(
        id=document_id,
        title=title,
        filename=filename,
        summary_text=f"Summary for {title}",
        keyphrases=[title],
        section_titles=["Overview", "Details"],
    )


def test_heuristic_query_scope_marks_summary_as_all_chunks() -> None:
    document = make_document("doc-1", "Resume", "resume.pdf")

    decision = heuristic_query_scope(question="Summarize this document.", documents=[document])

    assert decision.chunk_scope == "all_chunks"
    assert decision.target_document_ids == ["doc-1"]


def test_determine_query_scope_uses_llm_selected_documents() -> None:
    documents = [
        make_document("doc-1", "Backend Hiring Packet", "backend.pdf"),
        make_document("doc-2", "Candidate Profiles Packet", "profiles.pdf"),
    ]
    llm = ScopeLLM(
        '{"chunk_scope":"all_chunks","target_document_ids":["doc-2"],"reason":"The query names the candidate packet.","document_mentions":["Candidate Profiles Packet"]}'
    )

    decision = determine_query_scope(
        question="Summarize the Candidate Profiles Packet.",
        documents=documents,
        llm=llm,
    )

    assert decision.chunk_scope == "all_chunks"
    assert decision.target_document_ids == ["doc-2"]
    assert decision.document_mentions == ["Candidate Profiles Packet"]
