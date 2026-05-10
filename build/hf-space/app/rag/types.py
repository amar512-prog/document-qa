from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class ParsedBlock:
    text: str
    block_type: str
    page_number: int | None = None
    heading_level: int | None = None


@dataclass(slots=True)
class ParsedDocument:
    title: str
    blocks: list[ParsedBlock]


@dataclass(slots=True)
class DocumentProfile:
    summary_text: str
    keyphrases: list[str]
    entities: list[str]
    section_titles: list[str]


@dataclass(slots=True)
class ChunkDraft:
    chunk_index: int
    raw_text: str
    contextual_text: str
    section_title: str | None
    heading_path: list[str]
    page_number: int | None
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class SearchHit:
    chunk_id: str
    document_id: str
    document_title: str | None
    document_filename: str
    chunk_index: int
    score: float
    semantic_score: float
    raw_text: str
    contextual_text: str
    section_title: str | None
    heading_path: list[str]
    page_number: int | None


@dataclass(slots=True)
class GroundedSentence:
    text: str
    chunk_ids: list[str]


@dataclass(slots=True)
class GroundedAnswer:
    answer: str
    cited_chunk_ids: list[str]
    status: str
