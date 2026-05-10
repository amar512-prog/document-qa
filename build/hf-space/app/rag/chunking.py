from __future__ import annotations

import re
from dataclasses import replace

from app.core.config import get_settings
from app.rag.types import ChunkDraft, ParsedBlock, ParsedDocument

DATE_RANGE_RE = re.compile(
    r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\s+\d{4}\s*-\s*(?:Present|Current|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\s+\d{4})\b",
    re.IGNORECASE,
)
ARTIFACT_PHRASE_RE = re.compile(
    r"\b(?:a|an|the)\s+((?:[A-Za-z0-9][A-Za-z0-9'/-]*\s+){0,4}(?:system|report|platform|pipeline|service|policy|scorecard|packet|application|model|api|dashboard|workflow|process))\b",
    re.IGNORECASE,
)
GENERIC_ARTIFACT_HEADS = {
    "api",
    "application",
    "dashboard",
    "model",
    "packet",
    "pipeline",
    "platform",
    "policy",
    "process",
    "report",
    "scorecard",
    "service",
    "system",
    "workflow",
}


def build_semantic_chunks(parsed_document: ParsedDocument) -> list[ChunkDraft]:
    settings = get_settings()
    chunk_max = settings.chunk_max_chars

    sections: list[tuple[list[str], list[ParsedBlock]]] = []
    heading_path: list[str] = []
    current_blocks: list[ParsedBlock] = []

    for block in parsed_document.blocks:
        if block.block_type == "heading":
            if current_blocks:
                sections.append((heading_path.copy(), current_blocks))
                current_blocks = []
            heading_level = block.heading_level or 1
            heading_path = heading_path[: heading_level - 1]
            heading_path.append(block.text)
            continue
        current_blocks.append(block)

    if current_blocks:
        sections.append((heading_path.copy(), current_blocks))

    if not sections:
        sections = [([parsed_document.title], parsed_document.blocks)]

    chunks: list[ChunkDraft] = []
    chunk_index = 0

    for path, blocks in sections:
        if not blocks:
            continue
        section_title = path[-1] if path else parsed_document.title
        normalized_blocks = [normalize_block(block) for block in blocks if block.text.strip()]
        normalized_blocks = [block for block in normalized_blocks if block.text]
        if not normalized_blocks:
            continue

        buffer_blocks: list[ParsedBlock] = []
        for index, block in enumerate(normalized_blocks):
            next_block = normalized_blocks[index + 1] if index + 1 < len(normalized_blocks) else None

            if buffer_blocks and should_flush_before_block(buffer_blocks, block, next_block):
                chunks.append(
                    make_chunk(
                        parsed_document.title,
                        section_title,
                        path,
                        join_block_texts(buffer_blocks),
                        first_page_number(buffer_blocks),
                        chunk_index,
                    )
                )
                chunk_index += 1
                buffer_blocks = []

            if len(block.text) > chunk_max:
                if buffer_blocks:
                    chunks.append(
                        make_chunk(
                            parsed_document.title,
                            section_title,
                            path,
                            join_block_texts(buffer_blocks),
                            first_page_number(buffer_blocks),
                            chunk_index,
                        )
                    )
                    chunk_index += 1
                    buffer_blocks = []

                for split_text in split_large_paragraph(
                    block.text,
                    settings.chunk_target_chars,
                    settings.chunk_max_chars,
                    settings.chunk_overlap_chars,
                ):
                    chunks.append(
                        make_chunk(
                            parsed_document.title,
                            section_title,
                            path,
                            split_text,
                            block.page_number,
                            chunk_index,
                        )
                    )
                    chunk_index += 1
                continue

            candidate_blocks = [*buffer_blocks, block]
            if len(join_block_texts(candidate_blocks)) <= chunk_max:
                buffer_blocks = candidate_blocks
                continue

            if buffer_blocks:
                chunks.append(
                    make_chunk(
                        parsed_document.title,
                        section_title,
                        path,
                        join_block_texts(buffer_blocks),
                        first_page_number(buffer_blocks),
                        chunk_index,
                    )
                )
                chunk_index += 1
            buffer_blocks = [block]

        if buffer_blocks:
            chunks.append(
                make_chunk(
                    parsed_document.title,
                    section_title,
                    path,
                    join_block_texts(buffer_blocks),
                    first_page_number(buffer_blocks),
                    chunk_index,
                )
            )
            chunk_index += 1

    linked_chunks: list[ChunkDraft] = []
    for idx, chunk in enumerate(chunks):
        metadata = dict(chunk.metadata)
        metadata["is_semantic_chunk"] = True
        metadata["document_title"] = parsed_document.title
        metadata["prev_chunk_index"] = idx - 1 if idx > 0 else None
        metadata["next_chunk_index"] = idx + 1 if idx < len(chunks) - 1 else None
        linked_chunks.append(replace(chunk, metadata=metadata))
    return linked_chunks


def make_chunk(
    document_title: str,
    section_title: str | None,
    heading_path: list[str],
    raw_text: str,
    page_number: int | None,
    chunk_index: int,
) -> ChunkDraft:
    parent_context = " > ".join(heading_path[:-1]) if len(heading_path) > 1 else document_title
    contextual_prefix = f"Document: {document_title}"
    if section_title:
        contextual_prefix += f" | Section: {section_title}"
    if parent_context:
        contextual_prefix += f" | Context: {parent_context}"

    return ChunkDraft(
        chunk_index=chunk_index,
        raw_text=raw_text.strip(),
        contextual_text=f"{contextual_prefix}\n\n{raw_text.strip()}",
        section_title=section_title,
        heading_path=heading_path.copy(),
        page_number=page_number,
        metadata={"parent_context": parent_context},
    )


def normalize_block_text(block: ParsedBlock) -> str:
    if block.block_type == "bullet":
        return block.text
    if block.block_type == "table":
        return block.text
    return re.sub(r"\s+", " ", block.text).strip()


def normalize_block(block: ParsedBlock) -> ParsedBlock:
    return ParsedBlock(
        text=normalize_block_text(block),
        block_type=block.block_type,
        page_number=block.page_number,
        heading_level=block.heading_level,
    )


def join_block_texts(blocks: list[ParsedBlock]) -> str:
    return "\n\n".join(block.text for block in blocks if block.text.strip()).strip()


def first_page_number(blocks: list[ParsedBlock]) -> int | None:
    return next((block.page_number for block in blocks if block.page_number is not None), None)


def should_flush_before_block(
    buffer_blocks: list[ParsedBlock],
    current_block: ParsedBlock,
    next_block: ParsedBlock | None,
) -> bool:
    if not buffer_blocks:
        return False
    if looks_like_semantic_anchor(current_block, next_block):
        return True
    if current_block.block_type == "bullet":
        current_topic = extract_semantic_topic(current_block.text)
        buffer_topic = extract_buffer_topic(buffer_blocks)
        if current_topic and buffer_topic and current_topic != buffer_topic:
            return True
    return False


def looks_like_semantic_anchor(block: ParsedBlock, next_block: ParsedBlock | None) -> bool:
    if block.block_type != "paragraph" or next_block is None:
        return False
    if next_block.block_type not in {"bullet", "paragraph"}:
        return False

    text = block.text.strip()
    if not text or len(text) > 180:
        return False
    if DATE_RANGE_RE.search(text):
        return True
    if " - " in text and sum(1 for word in text.split() if word[:1].isupper()) >= 2:
        return True
    return False


def extract_buffer_topic(blocks: list[ParsedBlock]) -> str | None:
    for block in reversed(blocks):
        if block.block_type != "bullet":
            continue
        topic = extract_semantic_topic(block.text)
        if topic:
            return topic
    return None


def extract_semantic_topic(text: str) -> str | None:
    artifact_match = ARTIFACT_PHRASE_RE.search(text)
    if artifact_match:
        topic = re.sub(r"\s+", " ", artifact_match.group(1).strip().lower())
        if is_generic_semantic_topic(topic):
            return None
        return topic
    return None


def is_generic_semantic_topic(topic: str) -> bool:
    words = topic.split()
    if len(words) != 1:
        return False
    return words[0] in GENERIC_ARTIFACT_HEADS


def split_large_paragraph(text: str, chunk_target: int, chunk_max: int, overlap_chars: int) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    if len(sentences) <= 1:
        return split_fixed_width(text, chunk_target, overlap_chars)

    chunks: list[str] = []
    buffer = ""
    for sentence in sentences:
        candidate = sentence if not buffer else f"{buffer} {sentence}"
        if len(candidate) <= chunk_max:
            buffer = candidate
            continue
        if buffer:
            chunks.append(buffer.strip())
            overlap = buffer[-overlap_chars:] if overlap_chars > 0 else ""
            buffer = f"{overlap} {sentence}".strip() if overlap else sentence
        else:
            chunks.extend(split_fixed_width(sentence, chunk_target, overlap_chars))
            buffer = ""
    if buffer:
        chunks.append(buffer.strip())
    return chunks


def split_fixed_width(text: str, chunk_target: int, overlap_chars: int) -> list[str]:
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_target, len(text))
        if end < len(text):
            candidate_end = text.rfind(" ", start + max(chunk_target // 2, 1), end)
            if candidate_end > start:
                end = candidate_end
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        start = max(end - overlap_chars, start + 1)
        if start < len(text) and not text[start].isspace():
            next_space = text.find(" ", start, min(start + 40, len(text)))
            if next_space != -1:
                start = next_space + 1
    return chunks
