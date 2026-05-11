from __future__ import annotations

from app.rag.quality_retrieval import dedupe_queries, judge_quality_evidence, parse_json_payload
from app.rag.types import SearchHit


class StubLLM:
    def __init__(self, response: str) -> None:
        self.response = response
        self.last_trace_label: str | None = None

    def complete(self, prompt: str, *, trace_label: str | None = None) -> str:
        self.last_trace_label = trace_label
        return self.response


def make_hit(*, chunk_id: str, section_title: str, raw_text: str) -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id,
        document_id="doc-1",
        document_title="Example Document",
        document_filename="example.pdf",
        chunk_index=0,
        score=0.9,
        semantic_score=0.8,
        raw_text=raw_text,
        contextual_text=raw_text,
        section_title=section_title,
        heading_path=[section_title],
        page_number=1,
    )


def test_parse_json_payload_ignores_thinking_blocks() -> None:
    payload = parse_json_payload(
        "<think>drafting</think>\n```json\n{\"verdict\":\"sufficient\",\"selected_chunk_ids\":[\"chunk-1\"]}\n```"
    )

    assert payload == {"verdict": "sufficient", "selected_chunk_ids": ["chunk-1"]}


def test_dedupe_queries_preserves_order_and_filters_empty_values() -> None:
    queries = dedupe_queries(["skills section", "skills section", "", "experience projects"])

    assert queries == ["skills section", "experience projects"]


def test_judge_quality_evidence_maps_candidate_aliases_back_to_chunk_ids() -> None:
    llm = StubLLM(
        '{"verdict":"sufficient","selected_candidate_ids":["H2"],"refined_query":null,"reason":"Direct field match."}'
    )
    hits = [
        make_hit(chunk_id="chunk-1", section_title="WORK EXPERIENCE", raw_text="Worked on analytics systems."),
        make_hit(chunk_id="chunk-2", section_title="SKILLS", raw_text="Programming Languages: Python, C++."),
    ]

    selection = judge_quality_evidence(
        question="What programming languages does the candidate list?",
        hits=hits,
        llm=llm,
        trace_label="eval:q1:quality_evidence_judge_initial",
    )

    assert selection is not None
    assert selection.selected_chunk_ids == ["chunk-2"]
    assert llm.last_trace_label == "eval:q1:quality_evidence_judge_initial"
