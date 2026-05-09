from __future__ import annotations

from app.rag.quality_retrieval import dedupe_queries, parse_json_payload


def test_parse_json_payload_ignores_thinking_blocks() -> None:
    payload = parse_json_payload(
        "<think>drafting</think>\n```json\n{\"verdict\":\"sufficient\",\"selected_chunk_ids\":[\"chunk-1\"]}\n```"
    )

    assert payload == {"verdict": "sufficient", "selected_chunk_ids": ["chunk-1"]}


def test_dedupe_queries_preserves_order_and_filters_empty_values() -> None:
    queries = dedupe_queries(["skills section", "skills section", "", "experience projects"])

    assert queries == ["skills section", "experience projects"]
