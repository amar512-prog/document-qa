from __future__ import annotations

import re
from collections import defaultdict

from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.models.entities import Document, DocumentChunk, DocumentIndex
from app.rag.embeddings import embed_query
from app.rag.faiss_store import search_index
from app.rag.types import SearchHit


WORD_RE = re.compile(r"[A-Za-z0-9]{4,}")
LIST_LABEL_RE = re.compile(r"(?:^|[•\n;])\s*([A-Za-z][A-Za-z0-9 &+/.-]{2,40}):")
DATE_RANGE_RE = re.compile(
    r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\s+\d{4}\s*-\s*(?:Present|Current|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\s+\d{4})\b",
    re.IGNORECASE,
)
QUESTION_FILLER_TOKENS = {
    "a",
    "an",
    "and",
    "are",
    "candidate",
    "direct",
    "document",
    "does",
    "do",
    "experience",
    "for",
    "from",
    "has",
    "have",
    "his",
    "her",
    "in",
    "is",
    "my",
    "of",
    "our",
    "profile",
    "role",
    "that",
    "the",
    "their",
    "these",
    "this",
    "those",
    "listed",
    "mentions",
    "mentioned",
    "what",
    "which",
    "with",
}
QUESTION_LABEL_MODIFIERS = {
    "core",
    "key",
    "main",
    "mandatory",
    "must",
    "must-have",
    "must_have",
    "no",
    "required",
    "relevant",
    "technical",
}
QUESTION_AUXILIARY_TOKENS = {
    "are",
    "can",
    "could",
    "did",
    "do",
    "does",
    "had",
    "has",
    "have",
    "is",
    "should",
    "was",
    "were",
    "will",
    "would",
}
GENERIC_QUERY_SUBJECTS = {"candidate", "document", "profile", "role"}
GENERIC_SECTION_TITLES = {
    "about",
    "appendix",
    "architecture",
    "background",
    "conclusion",
    "contact",
    "education",
    "experience",
    "features",
    "general",
    "introduction",
    "notes",
    "objective",
    "objectives",
    "overview",
    "policy",
    "procedure",
    "procedures",
    "profile",
    "profiles",
    "requirements",
    "responsibilities",
    "risk",
    "risks",
    "skills",
    "summary",
    "technology",
    "technologies",
    "tools",
    "work experience",
}


def retrieve_evidence(
    db: Session,
    document_ids: list[str],
    query: str,
    alternate_queries: list[str] | None = None,
    *,
    per_query_limit: int | None = None,
    limit: int | None = None,
) -> list[SearchHit]:
    query_variants = [query]
    for alternate in alternate_queries or []:
        cleaned = alternate.strip()
        if cleaned and cleaned not in query_variants:
            query_variants.append(cleaned)

    hit_lists = [
        retrieve_evidence_for_query(
            db,
            document_ids=document_ids,
            query=current_query,
            per_query_limit=per_query_limit,
        )
        for current_query in query_variants
    ]
    return fuse_hit_lists(hit_lists, limit=limit)


def retrieve_evidence_for_query(
    db: Session,
    document_ids: list[str],
    query: str,
    *,
    per_query_limit: int | None = None,
) -> list[SearchHit]:
    if not document_ids:
        return []

    settings = get_settings()
    query_vector = embed_query(query)
    hits: list[SearchHit] = []
    documents = db.query(Document).filter(Document.id.in_(document_ids)).all()
    documents_by_id = {document.id: document for document in documents}

    for document_id in document_ids:
        index_record = db.get(DocumentIndex, document_id)
        if index_record is None:
            continue

        chunk_rows = (
            db.query(DocumentChunk)
            .filter(DocumentChunk.document_id == document_id)
            .order_by(DocumentChunk.chunk_index.asc())
            .all()
        )
        if not chunk_rows:
            continue

        document = documents_by_id.get(document_id)
        if document is None:
            continue

        scores, indices = search_index(index_record.faiss_index_bytes, query_vector, settings.top_k)
        for score, row_index in zip(scores.tolist(), indices.tolist(), strict=False):
            if row_index < 0 or row_index >= len(chunk_rows):
                continue
            chunk = chunk_rows[row_index]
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

    reranked = rerank_hits(query, hits)
    return reranked[: (per_query_limit or settings.top_k)]


def fuse_hit_lists(hit_lists: list[list[SearchHit]], *, limit: int | None = None) -> list[SearchHit]:
    settings = get_settings()
    fused_scores: defaultdict[str, float] = defaultdict(float)
    best_hits: dict[str, SearchHit] = {}
    best_semantic_scores: dict[str, float] = {}

    for hits in hit_lists:
        for rank, hit in enumerate(hits, start=1):
            fused_scores[hit.chunk_id] += 1.0 / (rank + 10.0)
            fused_scores[hit.chunk_id] += max(hit.score, 0.0) * 0.08
            if hit.chunk_id not in best_hits or hit.score > best_hits[hit.chunk_id].score:
                best_hits[hit.chunk_id] = hit
            best_semantic_scores[hit.chunk_id] = max(best_semantic_scores.get(hit.chunk_id, 0.0), hit.semantic_score)

    fused_hits: list[SearchHit] = []
    for chunk_id, fused_score in fused_scores.items():
        hit = best_hits[chunk_id]
        fused_hits.append(
            SearchHit(
                chunk_id=hit.chunk_id,
                document_id=hit.document_id,
                document_title=hit.document_title,
                document_filename=hit.document_filename,
                chunk_index=hit.chunk_index,
                score=fused_score,
                semantic_score=best_semantic_scores[chunk_id],
                raw_text=hit.raw_text,
                contextual_text=hit.contextual_text,
                section_title=hit.section_title,
                heading_path=hit.heading_path,
                page_number=hit.page_number,
            )
        )

    fused_hits.sort(key=lambda item: (item.score, item.semantic_score), reverse=True)
    return fused_hits[: (limit or settings.max_evidence_chunks)]


def rerank_hits(query: str, hits: list[SearchHit]) -> list[SearchHit]:
    keywords = extract_keywords(query)
    lowered_query = query.lower()
    requested_label = extract_requested_label(lowered_query)
    list_like_query = is_structured_list_query(lowered_query)
    rescored: list[SearchHit] = []
    for hit in hits:
        document_text = " ".join(part for part in [hit.document_title, hit.document_filename] if part).lower()
        heading_text = " ".join(hit.heading_path).lower()
        content_text = hit.raw_text.lower()
        document_overlap = sum(1 for word in keywords if word in document_text)
        heading_overlap = sum(1 for word in keywords if word in heading_text)
        content_overlap = sum(1 for word in keywords if word in content_text)
        chunk_label_overlap = score_chunk_label_overlap(keywords, hit.raw_text)
        list_like_bonus = 0.0
        if list_like_query and looks_like_list_chunk(hit.raw_text):
            list_like_bonus += 0.06
        if chunk_label_overlap:
            list_like_bonus += min(chunk_label_overlap, 3) * 0.14
        if list_like_query and hit.section_title:
            normalized_section = hit.section_title.strip().lower()
            normalized_title = (hit.document_title or "").strip().lower()
            if normalized_section and normalized_section != normalized_title:
                list_like_bonus += min(len(hit.section_title.split()), 6) * 0.01
            elif normalized_section == normalized_title:
                list_like_bonus -= 0.08
            if requested_label and section_matches_requested_label(hit.section_title, requested_label):
                list_like_bonus += 0.09
            elif requested_label and is_generic_section_title(hit.section_title):
                list_like_bonus -= 0.14
                if looks_like_list_chunk(hit.raw_text):
                    list_like_bonus -= 0.05
            elif requested_label and looks_like_specific_topic_heading(hit.section_title):
                list_like_bonus += 0.08
        if is_role_query(lowered_query) and looks_like_role_header(hit.raw_text):
            list_like_bonus += 0.2
        if is_degree_query(lowered_query):
            if hit.section_title and normalize_label(hit.section_title) == "education":
                list_like_bonus += 0.22
            if contains_degree_language(hit.raw_text):
                list_like_bonus += 0.16
        blended_score = hit.semantic_score + 0.08 * document_overlap + 0.05 * heading_overlap + 0.02 * content_overlap + list_like_bonus
        rescored.append(
            SearchHit(
                chunk_id=hit.chunk_id,
                document_id=hit.document_id,
                document_title=hit.document_title,
                document_filename=hit.document_filename,
                chunk_index=hit.chunk_index,
                score=blended_score,
                semantic_score=hit.semantic_score,
                raw_text=hit.raw_text,
                contextual_text=hit.contextual_text,
                section_title=hit.section_title,
                heading_path=hit.heading_path,
                page_number=hit.page_number,
            )
        )
    return sorted(rescored, key=lambda item: (item.score, item.semantic_score), reverse=True)


def should_answer_question(hits: list[SearchHit]) -> bool:
    settings = get_settings()
    if not hits:
        return False
    top_semantic_score = hits[0].semantic_score
    top_blended_score = hits[0].score
    comparison_hits = hits[:2]
    average_score = sum(hit.semantic_score for hit in comparison_hits) / len(comparison_hits)
    if top_semantic_score >= settings.min_retrieval_score:
        return average_score >= settings.min_retrieval_score * 0.85

    strong_supporting_hit = any(hit.semantic_score >= settings.min_retrieval_score * 0.7 for hit in hits[:3])
    if top_blended_score >= settings.min_retrieval_score and strong_supporting_hit:
        return True

    return False


def extract_keywords(text: str) -> set[str]:
    return {word.lower() for word in WORD_RE.findall(text)}


def looks_like_list_chunk(text: str) -> bool:
    bullet_count = text.count("•") + text.count(" - ")
    colon_count = text.count(":")
    return bullet_count >= 1 or colon_count >= 2


def score_chunk_label_overlap(keywords: set[str], text: str) -> int:
    if not keywords:
        return 0
    best_overlap = 0
    for label in extract_chunk_labels(text):
        overlap = len(keywords & extract_keywords(label))
        if overlap > best_overlap:
            best_overlap = overlap
    return best_overlap


def extract_chunk_labels(text: str) -> list[str]:
    return [match.strip() for match in LIST_LABEL_RE.findall(text) if match.strip()]


def extract_requested_label(question: str) -> str | None:
    lowered = question.lower().strip()
    tokens = re.findall(r"[a-z0-9_-]+", lowered)
    if not tokens:
        return None
    if tokens[0] in {"list", "summarize"}:
        return first_meaningful_label(tokens[1:])
    if tokens[0] not in {"what", "which"}:
        return None

    remainder = tokens[1:]
    if not remainder:
        return None

    if remainder[0] in QUESTION_AUXILIARY_TOKENS:
        return first_meaningful_label(remainder[1:])

    prefix: list[str] = []
    for token in remainder:
        if token in QUESTION_AUXILIARY_TOKENS:
            break
        prefix.append(token)
    return first_meaningful_label(prefix)


def first_meaningful_label(tokens: list[str]) -> str | None:
    for token in tokens:
        if token in QUESTION_FILLER_TOKENS or token in QUESTION_LABEL_MODIFIERS or token in GENERIC_QUERY_SUBJECTS:
            continue
        return token
    return None


def normalize_label(value: str) -> str:
    cleaned = re.sub(r"[^a-z0-9 ]+", " ", value.lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if cleaned.endswith("ies") and len(cleaned) > 4:
        cleaned = f"{cleaned[:-3]}y"
    elif cleaned.endswith("s") and not cleaned.endswith("ss") and len(cleaned) > 4:
        cleaned = cleaned[:-1]
    return cleaned


def is_role_query(question: str) -> bool:
    return any(term in question for term in [" role ", " title ", " position "]) or question.startswith(("what role", "which role"))


def is_degree_query(question: str) -> bool:
    return any(term in question for term in [" degree", " degrees", " qualification", " education"])


def looks_like_role_header(text: str) -> bool:
    first_line = re.sub(r"\s+", " ", text.splitlines()[0]).strip()
    if " - " not in first_line:
        return False
    return bool(DATE_RANGE_RE.search(first_line))


def contains_degree_language(text: str) -> bool:
    lowered = text.lower()
    return any(term in lowered for term in ["bachelor", "master", "doctor", "phd", "b.tech", "m.tech", "b.tech)", "m.tech)"])


def is_structured_list_query(question: str) -> bool:
    lowered = question.lower().strip()
    if any(term in lowered for term in ["list ", "enumerate", "what are", "what is listed", "requirements", "summarize "]):
        return True
    return extract_requested_label(lowered) is not None and bool(re.match(r"^(?:what|which)\b", lowered))


def section_matches_requested_label(section_title: str | None, requested_label: str) -> bool:
    if not section_title:
        return False
    normalized_section = normalize_label(section_title)
    normalized_label = normalize_label(requested_label)
    if not normalized_section or not normalized_label:
        return False
    if normalized_section == normalized_label:
        return True
    return normalized_label in normalized_section.split()


def is_generic_section_title(section_title: str | None) -> bool:
    if not section_title:
        return False
    normalized = normalize_label(section_title)
    return normalized in GENERIC_SECTION_TITLES


def looks_like_specific_topic_heading(section_title: str | None) -> bool:
    if not section_title:
        return False
    cleaned = section_title.strip()
    if cleaned.isupper():
        return False
    words = cleaned.split()
    if len(words) < 2:
        return False
    if is_generic_section_title(cleaned):
        return False
    return True
