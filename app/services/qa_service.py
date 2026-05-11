from __future__ import annotations

import logging

from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from app.api.schemas import QuestionResponse, SourceSnippet
from app.core.config import get_settings
from app.models.entities import Conversation, Document, DocumentChunk
from app.rag.grounding import (
    build_extractive_fallback_answer,
    verify_grounded_answer,
)
from app.rag.prompts import (
    LLM_NO_ANSWER_TOKEN,
    build_answer_prompt,
    build_answer_repair_prompt,
    build_hyde_prompt,
    build_rewrite_prompt,
)
from app.rag.quality_retrieval import retrieve_quality_evidence
from app.rag.query_scope import QueryScopeDecision, determine_query_scope
from app.rag.query_expansion import build_conservative_expansion, merge_document_profiles, should_run_hyde
from app.rag.retrieval import retrieve_evidence, should_answer_question
from app.rag.types import SearchHit
from app.repositories.conversations import ConversationRepository
from app.repositories.documents import DocumentRepository
from app.services.document_service import require_document_embedding_compatible, require_document_ready
from app.services.llm_client import LLMUnavailableError, OpenAICompatibleClient

logger = logging.getLogger(__name__)

def ask_question(
    db: Session,
    *,
    document_id: str = "",
    document_ids: list[str] | None = None,
    question: str,
    conversation_id: str | None = None,
    retrieval_mode: str = "latency",
) -> QuestionResponse:
    conversations = ConversationRepository(db)
    documents, conversation = resolve_documents_and_conversation(
        db,
        document_id=document_id,
        document_ids=document_ids or [],
        question=question,
        conversation_id=conversation_id,
        repository=conversations,
    )
    for document in documents:
        require_document_ready(document)
        require_document_embedding_compatible(document)
    history = conversations.list_messages(conversation.id)
    llm = OpenAICompatibleClient()

    rewritten_query = rewrite_follow_up_question(question, history, llm=llm)
    conversations.add_message(conversation_id=conversation.id, role="user", content=question, rewritten_query=rewritten_query)
    db.commit()
    scope_decision = determine_query_scope(
        question=rewritten_query,
        documents=documents,
        llm=llm,
        conversation_history=[(message.role, message.content) for message in history],
    )
    scoped_documents = [
        document
        for document in documents
        if document.id in set(scope_decision.target_document_ids or [item.id for item in documents])
    ] or documents

    if scope_decision.chunk_scope == "all_chunks":
        hits = load_all_chunk_evidence(db, documents=scoped_documents)
    else:
        alternate_queries = build_retrieval_queries(
            documents=scoped_documents,
            query=rewritten_query,
            llm=llm,
            db=db,
        )
        hits = retrieve_question_evidence(
            db,
            documents=scoped_documents,
            query=rewritten_query,
            alternate_queries=alternate_queries,
            llm=llm,
            retrieval_mode=retrieval_mode,
            trace_label_prefix="qa",
        )
    if scope_decision.chunk_scope != "all_chunks" and not should_answer_question(hits):
        safe_response = build_safe_no_answer_response(conversation.id, rewritten_query, retrieval_mode=retrieval_mode)
        conversations.add_message(
            conversation_id=conversation.id,
            role="assistant",
            content=safe_response.answer,
            rewritten_query=rewritten_query,
            sources=[],
        )
        db.commit()
        return safe_response

    try:
        raw_answer, grounded_answer, fallback_answer = generate_answer_from_hits(
            rewritten_query,
            hits,
            llm,
            full_document_context=scope_decision.chunk_scope == "all_chunks",
        )
        logger.warning(f"LLM raw answer: {raw_answer}")
    except LLMUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    logger.warning(f"Grounded answer after verification: {grounded_answer}")
    logger.warning(f"Fallback answer: {fallback_answer}")
    if grounded_answer.status == "no_answer":
        grounded_answer = fallback_answer
        logger.warning(f"Using fallback answer: {grounded_answer}")
    source_snippets = build_sources_from_hits(hits, grounded_answer.cited_chunk_ids)
    logger.warning(f"Source snippets: {source_snippets}")

    if grounded_answer.status == "no_answer":
        logger.warning("No answer found")
        response = build_safe_no_answer_response(conversation.id, rewritten_query, retrieval_mode=retrieval_mode)
        logger.warning(f"Safe no answer response: {response.answer}")
        conversations.add_message(
            conversation_id=conversation.id,
            role="assistant",
            content=response.answer,
            rewritten_query=rewritten_query,
            sources=[],
        )
        db.commit()
        return response

    conversations.add_message(
        conversation_id=conversation.id,
        role="assistant",
        content=grounded_answer.answer,
        rewritten_query=rewritten_query,
        sources=[source.model_dump() for source in source_snippets],
    )
    db.commit()

    return QuestionResponse(
        answer=grounded_answer.answer,
        conversation_id=conversation.id,
        rewritten_query=rewritten_query,
        sources=source_snippets,
        status="answered",
        retrieval_mode=retrieval_mode,
    )


def generate_answer_from_hits(
    question: str,
    hits: list[SearchHit],
    llm: OpenAICompatibleClient,
    *,
    full_document_context: bool = False,
    trace_label_prefix: str | None = None,
) -> tuple[str, object, object]:
    raw_answer = complete_with_optional_trace(
        llm,
        build_answer_prompt(
            question,
            hits,
            full_document_context=full_document_context,
        ),
        trace_label=compose_trace_label(trace_label_prefix, "answer_primary"),
    ).strip()
    grounded_answer = verify_grounded_answer(raw_answer, hits)
    if grounded_answer.status == "no_answer" and should_attempt_answer_repair(raw_answer):
        repaired_answer = complete_with_optional_trace(
            llm,
            build_answer_repair_prompt(
                question,
                hits,
                raw_answer,
                full_document_context=full_document_context,
            ),
            trace_label=compose_trace_label(trace_label_prefix, "answer_repair"),
        ).strip()
        repaired_grounded_answer = verify_grounded_answer(repaired_answer, hits)
        if repaired_grounded_answer.status == "answered":
            raw_answer = repaired_answer
            grounded_answer = repaired_grounded_answer

    fallback_answer = build_extractive_fallback_answer(question, hits)
    return raw_answer, grounded_answer, fallback_answer


def should_attempt_answer_repair(raw_answer: str) -> bool:
    cleaned = raw_answer.strip()
    if not cleaned:
        return False
    if cleaned.upper().startswith(LLM_NO_ANSWER_TOKEN):
        return False
    return True


def complete_with_optional_trace(
    llm: OpenAICompatibleClient,
    prompt: str,
    *,
    trace_label: str,
) -> str:
    try:
        return llm.complete(prompt, trace_label=trace_label)
    except TypeError:
        return llm.complete(prompt)


def compose_trace_label(prefix: str | None, phase: str) -> str:
    cleaned_prefix = (prefix or "").strip()
    if not cleaned_prefix:
        return phase
    return f"{cleaned_prefix}:{phase}"


def resolve_documents_and_conversation(
    db: Session,
    *,
    document_id: str,
    document_ids: list[str],
    question: str,
    conversation_id: str | None,
    repository: ConversationRepository,
) -> tuple[list[Document], Conversation]:
    documents = DocumentRepository(db)
    requested_document_ids = normalize_document_ids((([document_id] if document_id else []) + document_ids))
    if conversation_id:
        conversation = repository.get_conversation(conversation_id)
        if conversation is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")
        conversation_documents = repository.list_documents(conversation)
        if not conversation_documents:
            primary_document = documents.get_document(conversation.document_id)
            if primary_document is None:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
            conversation_documents = [primary_document]
        if requested_document_ids:
            if not set(requested_document_ids).issubset({document.id for document in conversation_documents}):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Conversation does not belong to the requested document set.",
                )
        return conversation_documents, conversation

    if not requested_document_ids:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="At least one document is required.")

    loaded_documents = documents.list_documents_by_ids(requested_document_ids)
    if len(loaded_documents) != len(requested_document_ids):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="One or more documents were not found.")

    conversation = repository.create_conversation(document_ids=requested_document_ids, title=question[:80])
    db.commit()
    db.refresh(conversation)
    return loaded_documents, conversation


def rewrite_follow_up_question(question: str, history, *, llm: OpenAICompatibleClient | None = None) -> str:
    prior_messages = [(message.role, message.content) for message in history]
    if not prior_messages:
        return question
    llm = llm or OpenAICompatibleClient()
    try:
        rewritten = llm.complete(build_rewrite_prompt(question, prior_messages))
        rewritten = rewritten.strip()
        return rewritten or question
    except Exception:
        return question


def build_retrieval_queries(
    *,
    documents: list[Document],
    query: str,
    llm: OpenAICompatibleClient,
    db: Session,
) -> list[str]:
    alternates: list[str] = []

    conservative_expansion = build_conservative_expansion(query, documents)
    if conservative_expansion and conservative_expansion != query:
        alternates.append(conservative_expansion)

    preliminary_hits = retrieve_evidence(
        db,
        document_ids=[document.id for document in documents],
        query=query,
        alternate_queries=alternates,
    )
    if not should_run_hyde(query, preliminary_hits):
        return alternates

    hyde_query = build_hyde_query(query=query, documents=documents, llm=llm)
    if hyde_query and hyde_query not in alternates and hyde_query != query:
        alternates.append(hyde_query)
    return alternates


def build_hyde_query(
    *,
    query: str,
    documents: list[Document],
    llm: OpenAICompatibleClient,
) -> str | None:
    section_titles, keyphrases, entities, summary_text = merge_document_profiles(documents)
    if not any([section_titles, keyphrases, entities, summary_text]):
        return None
    try:
        hyde_text = llm.complete(
            build_hyde_prompt(
                question=query,
                summary_text=summary_text,
                section_titles=section_titles,
                keyphrases=keyphrases,
                entities=entities,
            )
        ).strip()
    except Exception:
        return None
    if not hyde_text or hyde_text.strip().upper().startswith(LLM_NO_ANSWER_TOKEN):
        return None
    return hyde_text or None


def build_sources_from_hits(hits, cited_chunk_ids: list[str]) -> list[SourceSnippet]:
    evidence_map = {hit.chunk_id: hit for hit in hits}
    sources: list[SourceSnippet] = []
    for chunk_id in cited_chunk_ids:
        hit = evidence_map.get(chunk_id)
        if hit is None:
            continue
        sources.append(
            SourceSnippet(
                chunk_id=hit.chunk_id,
                document_id=hit.document_id,
                document_title=hit.document_title,
                document_filename=hit.document_filename,
                section_title=hit.section_title,
                page_number=hit.page_number,
                score=round(hit.semantic_score, 4),
                excerpt=hit.raw_text[:320],
            )
        )
    return sources


def build_safe_no_answer_response(conversation_id: str, rewritten_query: str, *, retrieval_mode: str) -> QuestionResponse:
    settings = get_settings()
    return QuestionResponse(
        answer=settings.answer_no_match_text,
        conversation_id=conversation_id,
        rewritten_query=rewritten_query,
        sources=[],
        status="no_answer",
        retrieval_mode=retrieval_mode,
    )


def retrieve_question_evidence(
    db: Session,
    *,
    documents: list[Document],
    query: str,
    alternate_queries: list[str],
    llm: OpenAICompatibleClient,
    retrieval_mode: str,
    trace_label_prefix: str | None = None,
):
    if retrieval_mode == "quality":
        quality_hits = retrieve_quality_evidence(
            db,
            documents=documents,
            query=query,
            base_alternate_queries=alternate_queries,
            llm=llm,
            trace_label_prefix=trace_label_prefix,
        )
        if quality_hits:
            return quality_hits
    return retrieve_evidence(
        db,
        document_ids=[document.id for document in documents],
        query=query,
        alternate_queries=alternate_queries,
    )


def load_all_chunk_evidence(db: Session, *, documents: list[Document]) -> list[SearchHit]:
    if not documents:
        return []

    document_order = [document.id for document in documents]
    documents_by_id = {document.id: document for document in documents}
    chunk_rows = (
        db.query(DocumentChunk)
        .filter(DocumentChunk.document_id.in_(document_order))
        .order_by(DocumentChunk.document_id.asc(), DocumentChunk.chunk_index.asc())
        .all()
    )
    chunks_by_document: dict[str, list[DocumentChunk]] = {}
    for chunk in chunk_rows:
        chunks_by_document.setdefault(chunk.document_id, []).append(chunk)

    hits: list[SearchHit] = []
    global_rank = 0
    for document_id in document_order:
        document = documents_by_id[document_id]
        for chunk in chunks_by_document.get(document_id, []):
            score = max(0.01, 1.0 - (global_rank * 0.0005))
            hits.append(
                SearchHit(
                    chunk_id=chunk.id,
                    document_id=document.id,
                    document_title=document.title,
                    document_filename=document.filename,
                    chunk_index=chunk.chunk_index,
                    score=score,
                    semantic_score=score,
                    raw_text=chunk.raw_text,
                    contextual_text=chunk.contextual_text,
                    section_title=chunk.section_title,
                    heading_path=chunk.heading_path,
                    page_number=chunk.page_number,
                )
            )
            global_rank += 1
    return hits


def normalize_document_ids(document_ids: list[str]) -> list[str]:
    seen: set[str] = set()
    normalized: list[str] = []
    for document_id in document_ids:
        if not document_id or document_id in seen:
            continue
        seen.add(document_id)
        normalized.append(document_id)
    return normalized
