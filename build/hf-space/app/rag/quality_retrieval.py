from __future__ import annotations

import json
import re
from dataclasses import dataclass

from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.models.entities import Document
from app.rag.prompts import build_quality_evidence_judge_prompt, build_quality_query_plan_prompt
from app.rag.query_expansion import infer_query_mode, merge_document_profiles
from app.rag.retrieval import (
    contains_degree_language,
    extract_keywords,
    extract_requested_label,
    fuse_hit_lists,
    is_degree_query,
    is_role_query,
    looks_like_role_header,
    normalize_label,
    rerank_hits,
    retrieve_evidence,
    retrieve_evidence_for_query,
    section_matches_requested_label,
)
from app.rag.types import SearchHit
from app.services.llm_client import LLMUnavailableError, OpenAICompatibleClient


THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)
FENCED_BLOCK_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)


@dataclass(slots=True)
class QualityQueryPlan:
    queries: list[str]
    focus: str | None = None


@dataclass(slots=True)
class QualitySelection:
    verdict: str
    selected_chunk_ids: list[str]
    refined_query: str | None = None
    reason: str | None = None


def retrieve_quality_evidence(
    db: Session,
    *,
    documents: list[Document],
    query: str,
    base_alternate_queries: list[str],
    llm: OpenAICompatibleClient,
    trace_label_prefix: str | None = None,
) -> list[SearchHit]:
    settings = get_settings()
    document_ids = [document.id for document in documents]
    query_plan = build_quality_query_plan(
        question=query,
        documents=documents,
        existing_queries=[query, *base_alternate_queries],
        llm=llm,
        trace_label_prefix=trace_label_prefix,
    )
    planned_queries = dedupe_queries(base_alternate_queries + query_plan.queries)
    candidate_hits = retrieve_evidence(
        db,
        document_ids=document_ids,
        query=query,
        alternate_queries=planned_queries,
        per_query_limit=max(settings.top_k, settings.max_evidence_chunks),
        limit=settings.quality_candidate_pool_size,
    )
    if not candidate_hits:
        return []

    selection = judge_quality_evidence(
        question=query,
        hits=candidate_hits,
        llm=llm,
        trace_label=f"{trace_label_prefix}:quality_evidence_judge_initial" if trace_label_prefix else "quality_evidence_judge_initial",
    )
    if selection and selection.verdict == "weak" and selection.refined_query:
        refined_query = selection.refined_query.strip()
        existing_queries = {query, *planned_queries}
        if refined_query and refined_query not in existing_queries:
            refined_hits = retrieve_evidence_for_query(
                db,
                document_ids=document_ids,
                query=refined_query,
                per_query_limit=max(settings.top_k, settings.max_evidence_chunks),
            )
            candidate_hits = fuse_hit_lists(
                [candidate_hits, rerank_hits(query, refined_hits)],
                limit=settings.quality_candidate_pool_size,
            )
            if candidate_hits:
                selection = (
                    judge_quality_evidence(
                        question=query,
                        hits=candidate_hits,
                        llm=llm,
                        trace_label=(
                            f"{trace_label_prefix}:quality_evidence_judge_refined"
                            if trace_label_prefix
                            else "quality_evidence_judge_refined"
                        ),
                    )
                    or selection
                )

    selected_hits = select_hits_from_judgment(query=query, candidate_hits=candidate_hits, selection=selection)
    return selected_hits or candidate_hits[: settings.max_evidence_chunks]


def build_quality_query_plan(
    *,
    question: str,
    documents: list[Document],
    existing_queries: list[str],
    llm: OpenAICompatibleClient,
    trace_label_prefix: str | None = None,
) -> QualityQueryPlan:
    section_titles, keyphrases, entities, summary_text = merge_document_profiles(documents)
    if not any([section_titles, keyphrases, entities, summary_text]):
        return QualityQueryPlan(queries=[])

    try:
        raw_response = llm.complete(
            build_quality_query_plan_prompt(
                question=question,
                query_mode=infer_query_mode(question),
                summary_text=summary_text,
                section_titles=section_titles,
                keyphrases=keyphrases,
                entities=entities,
                existing_queries=existing_queries,
            ),
            trace_label=f"{trace_label_prefix}:quality_query_plan" if trace_label_prefix else "quality_query_plan",
        )
    except LLMUnavailableError:
        return QualityQueryPlan(queries=[])
    except Exception:
        return QualityQueryPlan(queries=[])

    payload = parse_json_payload(raw_response)
    if not isinstance(payload, dict):
        return QualityQueryPlan(queries=[])

    settings = get_settings()
    question_keywords = extract_keywords(question)
    requested_label = extract_requested_label(question)
    queries = [
        query
        for query in dedupe_queries(payload.get("queries", []))
        if isinstance(query, str)
        and query.strip()
        and query.strip() not in existing_queries
        and is_quality_query_candidate(
            query=query,
            question_keywords=question_keywords,
            requested_label=requested_label,
        )
    ][: settings.quality_max_plan_queries]
    focus = payload.get("focus")
    return QualityQueryPlan(
        queries=queries,
        focus=focus.strip() if isinstance(focus, str) and focus.strip() else None,
    )


def judge_quality_evidence(
    *,
    question: str,
    hits: list[SearchHit],
    llm: OpenAICompatibleClient,
    trace_label: str | None = None,
) -> QualitySelection | None:
    if not hits:
        return None
    candidate_id_map = {f"h{index}": hit.chunk_id for index, hit in enumerate(hits, start=1)}
    try:
        raw_response = llm.complete(
            build_quality_evidence_judge_prompt(
                question=question,
                query_mode=infer_query_mode(question),
                hits=hits,
            ),
            trace_label=trace_label,
        )
    except LLMUnavailableError:
        return None
    except Exception:
        return None

    payload = parse_json_payload(raw_response)
    if not isinstance(payload, dict):
        return None

    verdict = str(payload.get("verdict", "sufficient")).strip().lower()
    if verdict not in {"sufficient", "weak"}:
        verdict = "sufficient"

    selected_chunk_ids: list[str] = []
    raw_selected_values = payload.get("selected_candidate_ids", payload.get("selected_chunk_ids", []))
    if isinstance(raw_selected_values, list):
        for value in raw_selected_values:
            if not isinstance(value, str) or not value.strip():
                continue
            cleaned = value.strip()
            selected_chunk_ids.append(candidate_id_map.get(cleaned.lower(), cleaned))
    refined_query = payload.get("refined_query")
    if not isinstance(refined_query, str) or not refined_query.strip():
        refined_query = None
    reason = payload.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        reason = None
    return QualitySelection(
        verdict=verdict,
        selected_chunk_ids=selected_chunk_ids,
        refined_query=refined_query.strip() if refined_query else None,
        reason=reason.strip() if reason else None,
    )


def select_hits_from_judgment(
    *,
    query: str,
    candidate_hits: list[SearchHit],
    selection: QualitySelection | None,
) -> list[SearchHit]:
    if not candidate_hits:
        return []

    settings = get_settings()
    deterministic_hits = rerank_hits(query, candidate_hits)
    hit_map = {hit.chunk_id: hit for hit in candidate_hits}
    selected_hits: list[SearchHit] = []

    def append_hit(hit: SearchHit | None) -> None:
        if hit is not None and hit not in selected_hits:
            selected_hits.append(hit)

    target_limit = min(settings.quality_max_selected_chunks, settings.max_evidence_chunks)
    for hit in deterministic_hits[: min(2, target_limit)]:
        append_hit(hit)

    if selection:
        for chunk_id in selection.selected_chunk_ids:
            append_hit(hit_map.get(chunk_id))

    lowered_query = query.lower()
    requested_label = extract_requested_label(query)
    if requested_label:
        normalized_label = normalize_label(requested_label)
        for hit in deterministic_hits:
            if section_matches_requested_label(hit.section_title, normalized_label) or any(
                normalize_label(part) == normalized_label for part in hit.heading_path
            ):
                append_hit(hit)
                break

    if is_role_query(lowered_query):
        for hit in deterministic_hits:
            if looks_like_role_header(hit.raw_text):
                append_hit(hit)
                break

    if is_degree_query(lowered_query):
        for hit in deterministic_hits:
            if contains_degree_language(hit.raw_text) or section_matches_requested_label(hit.section_title, "education"):
                append_hit(hit)
                break

    if len(selected_hits) < target_limit and selection and selection.verdict == "weak":
        for hit in deterministic_hits:
            append_hit(hit)
            if len(selected_hits) >= target_limit:
                break

    if not selected_hits:
        selected_hits = deterministic_hits[:target_limit]

    if len(selected_hits) < target_limit:
        for hit in deterministic_hits:
            append_hit(hit)
            if len(selected_hits) >= target_limit:
                break

    return rerank_hits(query, selected_hits)[: settings.max_evidence_chunks]


def parse_json_payload(raw_response: str) -> dict[str, object] | None:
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
        if isinstance(payload, dict):
            return payload
    return None


def dedupe_queries(values: list[str] | object) -> list[str]:
    if not isinstance(values, list):
        return []
    seen: set[str] = set()
    deduped: list[str] = []
    for value in values:
        if not isinstance(value, str):
            continue
        cleaned = value.strip()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        deduped.append(cleaned)
    return deduped


def is_quality_query_candidate(
    *,
    query: str,
    question_keywords: set[str],
    requested_label: str | None,
) -> bool:
    query_keywords = extract_keywords(query)
    overlap = query_keywords & question_keywords
    if len(overlap) >= 2:
        return True
    if requested_label:
        normalized_label = normalize_label(requested_label)
        normalized_query_keywords = {normalize_label(keyword) for keyword in query_keywords}
        if normalized_label in normalized_query_keywords and overlap:
            return True
    return False
