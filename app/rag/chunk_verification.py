from __future__ import annotations

import json
import re
from dataclasses import replace

from app.core.config import get_settings
from app.rag.chunking import make_chunk
from app.rag.prompts import build_chunk_verification_prompt
from app.rag.types import ChunkDraft
from app.services.llm_client import LLMUnavailableError, OpenAICompatibleClient


THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)
FENCED_BLOCK_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
CONTINUATION_PREFIXES = (
    "also ",
    "another ",
    "additionally ",
    "further ",
    "furthermore ",
    "the system ",
    "the platform ",
    "this solution ",
    "this system ",
    "built on ",
    "it ",
)


def verify_semantic_chunks(
    document_title: str,
    chunks: list[ChunkDraft],
    *,
    llm: OpenAICompatibleClient | None = None,
) -> list[ChunkDraft]:
    settings = get_settings()
    if not settings.chunk_verification_enabled:
        return annotate_chunks(chunks, verification_status="skipped_disabled")
    if len(chunks) < 2:
        return annotate_chunks(chunks, verification_status="skipped_too_short")

    candidate_windows = build_candidate_windows(chunks)
    if not candidate_windows:
        return annotate_chunks(chunks, verification_status="skipped_no_candidates")

    llm = llm or OpenAICompatibleClient()
    try:
        raw_response = llm.complete(
            build_chunk_verification_prompt(
                document_title=document_title,
                chunks=chunks,
                candidate_windows=candidate_windows,
                chunk_max_chars=settings.chunk_max_chars,
            )
        )
    except LLMUnavailableError:
        return annotate_chunks(chunks, verification_status="skipped_llm_unavailable")
    except Exception:
        return annotate_chunks(chunks, verification_status="skipped_llm_error")

    decisions = parse_chunk_verification_response(raw_response)
    if decisions is None:
        return annotate_chunks(chunks, verification_status="skipped_invalid_response")

    merge_boundaries: set[int] = set()
    decision_notes: dict[int, str] = {}
    for decision in decisions:
        left_index = decision.get("left_chunk_index")
        right_index = decision.get("right_chunk_index")
        action = str(decision.get("action", "")).strip().lower()
        if not isinstance(left_index, int) or not isinstance(right_index, int):
            continue
        if right_index != left_index + 1:
            continue
        if action not in {"merge", "keep"}:
            continue
        decision_notes[left_index] = str(decision.get("reason", "")).strip()
        if action == "merge":
            merge_boundaries.add(left_index)

    return apply_merge_decisions(
        document_title=document_title,
        chunks=chunks,
        merge_boundaries=merge_boundaries,
        decision_notes=decision_notes,
    )


def build_candidate_windows(chunks: list[ChunkDraft]) -> list[dict[str, int]]:
    settings = get_settings()
    candidate_windows: list[dict[str, int]] = []
    for left_index in range(len(chunks) - 1):
        if is_verification_candidate(chunks[left_index], chunks[left_index + 1], settings.chunk_max_chars):
            candidate_windows.append(
                {
                    "left_index": left_index,
                    "right_index": left_index + 1,
                }
            )
        if len(candidate_windows) >= settings.chunk_verification_max_windows:
            break
    return candidate_windows


def is_verification_candidate(left: ChunkDraft, right: ChunkDraft, chunk_max_chars: int) -> bool:
    if left.section_title != right.section_title and left.heading_path != right.heading_path:
        return False

    combined_length = len(left.raw_text) + len(right.raw_text) + 2
    if combined_length > chunk_max_chars + 180:
        return False

    shorter_chunk = min(len(left.raw_text), len(right.raw_text))
    if shorter_chunk <= max(180, chunk_max_chars // 4):
        return True

    if left.raw_text.count("•") and right.raw_text.count("•"):
        return True

    right_lower = right.raw_text.strip().lower()
    if any(right_lower.startswith(prefix) for prefix in CONTINUATION_PREFIXES):
        return True

    return left.section_title == right.section_title


def parse_chunk_verification_response(raw_response: str) -> list[dict[str, object]] | None:
    cleaned = THINK_BLOCK_RE.sub("", raw_response).strip()
    candidates: list[str] = []

    fenced_match = FENCED_BLOCK_RE.search(cleaned)
    if fenced_match:
        candidates.append(fenced_match.group(1).strip())

    brace_match = JSON_BLOCK_RE.search(cleaned)
    if brace_match:
        candidates.append(brace_match.group(0).strip())

    candidates.append(cleaned)

    for candidate in candidates:
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict):
            continue
        decisions = payload.get("decisions")
        if isinstance(decisions, list):
            return [item for item in decisions if isinstance(item, dict)]
    return None


def apply_merge_decisions(
    *,
    document_title: str,
    chunks: list[ChunkDraft],
    merge_boundaries: set[int],
    decision_notes: dict[int, str],
) -> list[ChunkDraft]:
    verified_chunks: list[ChunkDraft] = []
    cursor = 0
    new_chunk_index = 0

    while cursor < len(chunks):
        group = [chunks[cursor]]
        boundary_reasons: list[str] = []
        action = "keep"
        while cursor < len(chunks) - 1 and cursor in merge_boundaries:
            boundary_reasons.append(decision_notes.get(cursor, ""))
            cursor += 1
            group.append(chunks[cursor])
            action = "merge"

        verified_chunks.append(
            build_verified_chunk(
                document_title=document_title,
                group=group,
                chunk_index=new_chunk_index,
                action=action,
                boundary_reasons=boundary_reasons,
            )
        )
        new_chunk_index += 1
        cursor += 1

    relinked_chunks: list[ChunkDraft] = []
    for index, chunk in enumerate(verified_chunks):
        metadata = dict(chunk.metadata)
        metadata["prev_chunk_index"] = index - 1 if index > 0 else None
        metadata["next_chunk_index"] = index + 1 if index < len(verified_chunks) - 1 else None
        relinked_chunks.append(replace(chunk, chunk_index=index, metadata=metadata))
    return relinked_chunks


def build_verified_chunk(
    *,
    document_title: str,
    group: list[ChunkDraft],
    chunk_index: int,
    action: str,
    boundary_reasons: list[str],
) -> ChunkDraft:
    first_chunk = group[0]
    raw_text = "\n\n".join(chunk.raw_text.strip() for chunk in group if chunk.raw_text.strip())
    page_number = next((chunk.page_number for chunk in group if chunk.page_number is not None), None)
    verified_chunk = make_chunk(
        document_title=document_title,
        section_title=first_chunk.section_title,
        heading_path=first_chunk.heading_path,
        raw_text=raw_text,
        page_number=page_number,
        chunk_index=chunk_index,
    )

    original_indices = [index for chunk in group for index in original_chunk_indices(chunk)]
    metadata = dict(verified_chunk.metadata)
    metadata["is_semantic_chunk"] = True
    metadata["document_title"] = document_title
    metadata["verification_status"] = "verified"
    metadata["verification_action"] = action
    metadata["verified_from_chunk_indices"] = original_indices
    if boundary_reasons:
        metadata["verification_reasons"] = [reason for reason in boundary_reasons if reason]
    return replace(verified_chunk, metadata=metadata)


def annotate_chunks(chunks: list[ChunkDraft], *, verification_status: str) -> list[ChunkDraft]:
    annotated: list[ChunkDraft] = []
    for chunk in chunks:
        metadata = dict(chunk.metadata)
        metadata["verification_status"] = verification_status
        metadata["verification_action"] = "keep"
        metadata["verified_from_chunk_indices"] = original_chunk_indices(chunk)
        annotated.append(replace(chunk, metadata=metadata))
    return annotated


def original_chunk_indices(chunk: ChunkDraft) -> list[int]:
    indices = chunk.metadata.get("verified_from_chunk_indices")
    if isinstance(indices, list) and all(isinstance(item, int) for item in indices):
        return list(indices)
    return [chunk.chunk_index]
