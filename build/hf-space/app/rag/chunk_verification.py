from __future__ import annotations

import json
import logging
import re
from dataclasses import replace

from app.core.config import get_settings
from app.rag.chunking import make_chunk
from app.rag.prompts import build_chunk_verification_prompt
from app.rag.types import ChunkDraft
from app.services.llm_client import LLMUnavailableError, OpenAICompatibleClient

logger = logging.getLogger(__name__)

THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)
FENCED_BLOCK_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)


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

    boundary_windows = build_boundary_windows(chunks)
    boundary_batches = batch_boundary_windows(boundary_windows, max(1, settings.chunk_verification_max_windows))
    llm = llm or OpenAICompatibleClient()
    merge_boundaries: set[int] = set()
    decision_notes: dict[int, str] = {}
    completed_batches = 0
    failure_status: str | None = None

    if settings.chunk_verification_trace_enabled:
        logger.warning(
            "[chunk-verification] document=%s chunk_count=%s boundary_count=%s batch_count=%s batch_size=%s",
            document_title,
            len(chunks),
            len(boundary_windows),
            len(boundary_batches),
            settings.chunk_verification_max_windows,
        )

    for batch_index, boundary_batch in enumerate(boundary_batches, start=1):
        prompt = build_chunk_verification_prompt(
            document_title=document_title,
            chunks=chunks,
            boundary_windows=boundary_batch,
            chunk_max_chars=settings.chunk_max_chars,
        )
        if settings.chunk_verification_trace_enabled:
            logger.warning(
                "[chunk-verification] document=%s batch=%s/%s prompt_chars=%s boundaries=%s",
                document_title,
                batch_index,
                len(boundary_batches),
                len(prompt),
                ",".join(f"{window['left_index']}-{window['right_index']}" for window in boundary_batch),
            )
        try:
            raw_response = llm.complete(
                prompt,
                trace_label=f"chunk_verification:{document_title}:batch_{batch_index}_of_{len(boundary_batches)}",
            )
        except LLMUnavailableError:
            failure_status = "skipped_llm_unavailable"
            break
        except Exception:
            failure_status = "skipped_llm_error"
            break

        decisions = parse_chunk_verification_response(raw_response)
        if decisions is None:
            if settings.chunk_verification_trace_enabled:
                logger.warning(
                    "[chunk-verification] document=%s batch=%s/%s invalid_json_response_chars=%s",
                    document_title,
                    batch_index,
                    len(boundary_batches),
                    len(raw_response),
                )
            failure_status = "skipped_invalid_response"
            break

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
        if settings.chunk_verification_trace_enabled:
            logger.warning(
                "[chunk-verification] document=%s batch=%s/%s parsed_decisions=%s merges_so_far=%s",
                document_title,
                batch_index,
                len(boundary_batches),
                len(decisions),
                len(merge_boundaries),
            )
        completed_batches = batch_index

    if failure_status is not None and completed_batches == 0:
        return annotate_chunks(chunks, verification_status=failure_status)

    verification_status = "verified_partial" if failure_status is not None else "verified"
    return apply_merge_decisions(
        document_title=document_title,
        chunks=chunks,
        merge_boundaries=merge_boundaries,
        decision_notes=decision_notes,
        verification_status=verification_status,
        completed_batches=completed_batches or len(boundary_batches),
    )


def build_boundary_windows(chunks: list[ChunkDraft]) -> list[dict[str, int]]:
    boundary_windows: list[dict[str, int]] = []
    for left_index in range(len(chunks) - 1):
        boundary_windows.append(
            {
                "left_index": left_index,
                "right_index": left_index + 1,
            }
        )
    return boundary_windows


def batch_boundary_windows(boundary_windows: list[dict[str, int]], batch_size: int) -> list[list[dict[str, int]]]:
    return [
        boundary_windows[index : index + batch_size]
        for index in range(0, len(boundary_windows), batch_size)
    ]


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
    verification_status: str,
    completed_batches: int,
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
                verification_status=verification_status,
                completed_batches=completed_batches,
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
    verification_status: str,
    completed_batches: int,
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
    metadata["verification_status"] = verification_status
    metadata["verification_action"] = action
    metadata["verified_from_chunk_indices"] = original_indices
    metadata["verification_completed_batches"] = completed_batches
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
