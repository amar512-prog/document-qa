from __future__ import annotations

import json
import re
from dataclasses import dataclass

from app.models.entities import Document
from app.rag.prompts import build_query_scope_prompt
from app.services.llm_client import LLMUnavailableError, OpenAICompatibleClient


THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)
FENCED_BLOCK_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9+/._-]{2,}")
FULL_CONTEXT_TERMS = (
    "compare",
    "comparison",
    "differences",
    "based on the full",
    "based on the entire",
    "based on the full document",
    "broad evaluation",
    "full document",
    "give an overview",
    "highlights",
    "key themes",
    "main points",
    "overall",
    "overall assessment",
    "overall evaluation",
    "summarize",
    "summary",
)
ALL_DOCUMENT_TERMS = (
    "all documents",
    "all selected documents",
    "both documents",
    "compare these documents",
    "compare the documents",
    "selected documents",
)


@dataclass(slots=True)
class QueryScopeDecision:
    chunk_scope: str
    target_document_ids: list[str]
    reason: str
    document_mentions: list[str]


def determine_query_scope(
    *,
    question: str,
    documents: list[Document],
    llm: OpenAICompatibleClient,
    conversation_history: list[tuple[str, str]] | None = None,
    trace_label: str | None = None,
) -> QueryScopeDecision:
    heuristic = heuristic_query_scope(question=question, documents=documents)
    if not documents:
        return heuristic

    roster = build_document_roster(documents)
    try:
        raw_response = llm.complete(
            build_query_scope_prompt(
                question=question,
                document_roster=roster,
                conversation_history=conversation_history,
            ),
            trace_label=trace_label,
        )
    except LLMUnavailableError:
        return heuristic
    except Exception:
        return heuristic

    payload = parse_json_payload(raw_response)
    if not isinstance(payload, dict):
        return heuristic

    allowed_document_ids = {document.id for document in documents}
    target_document_ids = [
        document_id
        for document_id in payload.get("target_document_ids", [])
        if isinstance(document_id, str) and document_id in allowed_document_ids
    ]
    if not target_document_ids:
        target_document_ids = heuristic.target_document_ids

    chunk_scope = str(payload.get("chunk_scope", heuristic.chunk_scope)).strip().lower()
    if chunk_scope not in {"all_chunks", "partial_chunks"}:
        chunk_scope = heuristic.chunk_scope

    document_mentions = [
        mention.strip()
        for mention in payload.get("document_mentions", [])
        if isinstance(mention, str) and mention.strip()
    ]
    reason = str(payload.get("reason", "")).strip() or heuristic.reason

    if heuristic.chunk_scope == "all_chunks" and chunk_scope == "partial_chunks":
        chunk_scope = "all_chunks"
        target_document_ids = heuristic.target_document_ids
        if not reason:
            reason = heuristic.reason

    if heuristic.chunk_scope == "partial_chunks" and chunk_scope == "all_chunks" and not looks_like_full_context_query(question):
        chunk_scope = "partial_chunks"
        target_document_ids = heuristic.target_document_ids
        reason = heuristic.reason

    if heuristic.target_document_ids and document_mentions:
        chunk_scope = chunk_scope
    elif heuristic.target_document_ids and target_document_ids == [documents[0].id] and len(documents) > 1:
        target_document_ids = heuristic.target_document_ids

    return QueryScopeDecision(
        chunk_scope=chunk_scope,
        target_document_ids=normalize_document_ids(target_document_ids) or heuristic.target_document_ids,
        reason=reason,
        document_mentions=document_mentions,
    )


def heuristic_query_scope(*, question: str, documents: list[Document]) -> QueryScopeDecision:
    lowered = question.lower()
    mentioned_document_ids = match_document_mentions(question=question, documents=documents)
    if any(term in lowered for term in ALL_DOCUMENT_TERMS):
        return QueryScopeDecision(
            chunk_scope="all_chunks",
            target_document_ids=[document.id for document in documents],
            reason="The question refers to all selected documents.",
            document_mentions=[],
        )
    if looks_like_full_context_query(question):
        target_ids = mentioned_document_ids or [document.id for document in documents[:1]] or []
        if "compare" in lowered or "differences" in lowered:
            target_ids = mentioned_document_ids or [document.id for document in documents]
        return QueryScopeDecision(
            chunk_scope="all_chunks",
            target_document_ids=normalize_document_ids(target_ids),
            reason="The question appears to require full-document context.",
            document_mentions=[],
        )
    target_ids = mentioned_document_ids or [document.id for document in documents]
    return QueryScopeDecision(
        chunk_scope="partial_chunks",
        target_document_ids=normalize_document_ids(target_ids),
        reason="A focused retrieval path should be enough.",
        document_mentions=[],
    )


def build_document_roster(documents: list[Document]) -> list[dict[str, object]]:
    roster: list[dict[str, object]] = []
    for document in documents:
        roster.append(
            {
                "document_id": document.id,
                "title": document.title,
                "filename": document.filename,
                "summary_text": document.summary_text,
                "keyphrases": document.keyphrases or [],
                "section_titles": document.section_titles or [],
            }
        )
    return roster


def match_document_mentions(*, question: str, documents: list[Document]) -> list[str]:
    question_keywords = extract_keywords(question)
    lowered_question = question.lower()
    matched: list[str] = []
    for document in documents:
        aliases = build_document_aliases(document)
        alias_hit = any(alias and alias in lowered_question for alias in aliases if len(alias) > 4)
        keyword_hit = any(len(question_keywords & extract_keywords(alias)) >= 2 for alias in aliases)
        if alias_hit or keyword_hit:
            matched.append(document.id)
    return normalize_document_ids(matched)


def build_document_aliases(document: Document) -> list[str]:
    aliases = [
        (document.title or "").strip().lower(),
        strip_extension(document.filename or "").strip().lower(),
        (document.filename or "").strip().lower(),
    ]
    aliases.extend(value.strip().lower() for value in (document.keyphrases or [])[:4] if value)
    aliases.extend(value.strip().lower() for value in (document.section_titles or [])[:3] if value)
    return [alias for alias in aliases if alias]


def strip_extension(filename: str) -> str:
    if "." not in filename:
        return filename
    return filename.rsplit(".", 1)[0]


def normalize_document_ids(document_ids: list[str]) -> list[str]:
    seen: set[str] = set()
    normalized: list[str] = []
    for document_id in document_ids:
        if not document_id or document_id in seen:
            continue
        seen.add(document_id)
        normalized.append(document_id)
    return normalized


def extract_keywords(text: str) -> set[str]:
    return {match.group(0).lower() for match in WORD_RE.finditer(text)}


def looks_like_full_context_query(question: str) -> bool:
    lowered = question.lower()
    return any(term in lowered for term in FULL_CONTEXT_TERMS)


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
