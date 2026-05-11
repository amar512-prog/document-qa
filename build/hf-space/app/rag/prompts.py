from __future__ import annotations
import json

from app.core.config import get_settings
from app.rag.types import ChunkDraft, SearchHit


LLM_NO_ANSWER_TOKEN = "NO_ANSWER"


def build_answer_prompt(question: str, hits: list[SearchHit], *, full_document_context: bool = False) -> str:
    no_answer_text = get_settings().answer_no_match_text
    evidence_lines = []
    for hit in hits:
        evidence_lines.append(
            "\n".join(
                [
                    f"Chunk ID: {hit.chunk_id}",
                    f"Document: {hit.document_title or hit.document_filename}",
                    f"Document ID: {hit.document_id}",
                    f"Section: {hit.section_title or 'General'}",
                    f"Heading Path: {' > '.join(hit.heading_path) if hit.heading_path else 'General'}",
                    f"Page: {hit.page_number if hit.page_number is not None else 'n/a'}",
                    f"Similarity Score: {hit.semantic_score:.3f}",
                    "Evidence:",
                    hit.raw_text,
                ]
            )
        )
    evidence = "\n\n---\n\n".join(evidence_lines)
    scope_guidance = ""
    if full_document_context:
        scope_guidance = (
            "The evidence may cover one or more full documents in order.\n"
            "For overview, summary, or comparison questions, synthesize across the relevant sections instead of answering from only the first chunk.\n"
            "Prefer 2 to 4 sentences that cover the main themes asked for by the user.\n"
        )
    return (
        "You are a document question-answering assistant.\n"
        "Answer only from the supplied evidence.\n"
        f"If the evidence does not answer the question, respond with exactly {LLM_NO_ANSWER_TOKEN}.\n"
        f"{scope_guidance}"
        "Otherwise, return 1 to 4 plain lines.\n"
        "Each line must be a single sentence followed by citations in the format [[chunk-id-1,chunk-id-2]].\n"
        "Do not use bullet markers. Do not cite any chunk that is not in the evidence.\n"
        f"Do not use outside knowledge. The safe fallback text shown to the user is: {no_answer_text}\n\n"
        f"Question: {question}\n\n"
        f"Evidence:\n{evidence}\n"
    )


def build_rewrite_prompt(question: str, conversation_history: list[tuple[str, str]]) -> str:
    history = "\n".join(f"{role}: {content}" for role, content in conversation_history[-6:])
    return (
        "Rewrite the user's latest question into a standalone document-search query.\n"
        "Keep the meaning unchanged and resolve pronouns or references using the conversation.\n"
        "Return only the rewritten question.\n\n"
        f"Conversation:\n{history}\n"
        f"Latest question: {question}\n"
    )


def build_hyde_prompt(
    *,
    question: str,
    summary_text: str,
    section_titles: list[str],
    keyphrases: list[str],
    entities: list[str],
) -> str:
    return (
        "You are helping retrieve passages from a document collection.\n"
        "Write a short hypothetical answer passage that would likely appear in the document if it answered the question.\n"
        "Only reuse or paraphrase terms from the provided document map. Do not add outside facts.\n"
        "Return only 1 to 3 concise sentences.\n\n"
        f"Question: {question}\n"
        f"Document summary: {summary_text or 'n/a'}\n"
        f"Section titles: {', '.join(section_titles[:8]) or 'n/a'}\n"
        f"Key phrases: {', '.join(keyphrases[:10]) or 'n/a'}\n"
        f"Entities: {', '.join(entities[:10]) or 'n/a'}\n"
    )


def build_quality_query_plan_prompt(
    *,
    question: str,
    query_mode: str,
    summary_text: str,
    section_titles: list[str],
    keyphrases: list[str],
    entities: list[str],
    existing_queries: list[str],
) -> str:
    return (
        "You are planning deeper retrieval for a document question-answering system.\n"
        "The system can only search inside the selected uploaded documents.\n"
        "Generate up to 3 additional document-only search queries that improve recall without changing the user's intent.\n"
        "Reuse section titles, key phrases, entities, and document terminology when helpful.\n"
        "Do not add outside facts. Do not answer the question.\n"
        'Return strict JSON only in the format: {"queries":["..."],"focus":"..."}\n\n'
        f"Question: {question}\n"
        f"Query mode: {query_mode}\n"
        f"Existing retrieval queries: {', '.join(existing_queries) or 'n/a'}\n"
        f"Document summary: {summary_text or 'n/a'}\n"
        f"Section titles: {', '.join(section_titles[:10]) or 'n/a'}\n"
        f"Key phrases: {', '.join(keyphrases[:12]) or 'n/a'}\n"
        f"Entities: {', '.join(entities[:12]) or 'n/a'}\n"
    )


def build_quality_evidence_judge_prompt(
    *,
    question: str,
    query_mode: str,
    hits: list[SearchHit],
) -> str:
    candidate_lines = []
    for hit in hits:
        candidate_lines.append(
            "\n".join(
                [
                    f"Chunk ID: {hit.chunk_id}",
                    f"Document: {hit.document_title or hit.document_filename}",
                    f"Section: {hit.section_title or 'General'}",
                    f"Heading Path: {' > '.join(hit.heading_path) if hit.heading_path else 'General'}",
                    f"Blended Score: {hit.score:.3f}",
                    f"Semantic Score: {hit.semantic_score:.3f}",
                    "Excerpt:",
                    hit.raw_text[:480],
                ]
            )
        )
    candidate_text = "\n\n---\n\n".join(candidate_lines)
    return (
        "You are selecting the best evidence chunks for a document question-answering system.\n"
        "Choose the chunks that are most likely to answer the question from the provided candidates only.\n"
        "Prefer complementary evidence for list, summary, or comparison questions.\n"
        "If the evidence looks weak or overly generic, suggest one refined retrieval query using only document-facing terms.\n"
        "Do not answer the question.\n"
        'Return strict JSON only in the format: {"verdict":"sufficient","selected_chunk_ids":["chunk-1"],"refined_query":null,"reason":"..."}\n'
        "verdict must be one of sufficient or weak.\n\n"
        f"Question: {question}\n"
        f"Query mode: {query_mode}\n\n"
        f"Candidates:\n{candidate_text}\n"
    )


def build_query_scope_prompt(
    *,
    question: str,
    document_roster: list[dict[str, object]],
    conversation_history: list[tuple[str, str]] | None = None,
) -> str:
    history_lines = "\n".join(f"{role}: {content}" for role, content in (conversation_history or [])[-4:])
    roster_lines: list[str] = []
    for item in document_roster:
        roster_lines.append(
            "\n".join(
                [
                    f"Document ID: {item['document_id']}",
                    f"Title: {item['title'] or 'n/a'}",
                    f"Filename: {item['filename'] or 'n/a'}",
                    f"Summary: {item['summary_text'] or 'n/a'}",
                    f"Key phrases: {', '.join(item.get('keyphrases', [])[:8]) or 'n/a'}",
                    f"Section titles: {', '.join(item.get('section_titles', [])[:8]) or 'n/a'}",
                ]
            )
        )
    roster_text = "\n\n---\n\n".join(roster_lines)
    return (
        "You are routing a document question before retrieval.\n"
        "Choose only one chunk scope:\n"
        "- all_chunks: use when the answer needs the full document or full selected documents, such as broad summaries, overall overviews, or cross-document comparisons.\n"
        "- partial_chunks: use when a smaller set of passages is enough, such as a fact lookup, list lookup, or focused question.\n"
        "Also choose which selected documents the question is referring to.\n"
        "If the question names document titles, filenames, or document-specific information, select only those matching documents.\n"
        "If the question is about all selected documents or comparing documents, select all relevant documents.\n"
        "Return strict JSON only in the format:\n"
        '{"chunk_scope":"partial_chunks","target_document_ids":["doc-1"],"reason":"...","document_mentions":["..."]}\n'
        "target_document_ids must come only from the provided roster.\n\n"
        f"Conversation history:\n{history_lines or 'n/a'}\n\n"
        f"Question: {question}\n\n"
        f"Selected document roster:\n{roster_text}\n"
    )


def build_chunk_verification_prompt(
    *,
    document_title: str,
    chunks: list[ChunkDraft],
    boundary_windows: list[dict[str, int]],
    chunk_max_chars: int,
) -> str:
    windows: list[str] = []
    decision_skeleton = {
        "decisions": [
            {
                "left_chunk_index": window["left_index"],
                "right_chunk_index": window["right_index"],
                "action": "",
                "reason": "",
            }
            for window in boundary_windows
        ]
    }
    for window in boundary_windows:
        left_index = window["left_index"]
        right_index = window["right_index"]
        previous_chunk = chunks[left_index - 1] if left_index > 0 else None
        left_chunk = chunks[left_index]
        right_chunk = chunks[right_index]
        next_chunk = chunks[right_index + 1] if right_index + 1 < len(chunks) else None
        windows.append(
            "\n".join(
                [
                    f"Boundary: {left_chunk.chunk_index}-{right_chunk.chunk_index}",
                    f"Shared Section: {left_chunk.section_title or 'General'}",
                    f"Left Heading Path: {' > '.join(left_chunk.heading_path) if left_chunk.heading_path else 'General'}",
                    f"Right Heading Path: {' > '.join(right_chunk.heading_path) if right_chunk.heading_path else 'General'}",
                    f"Previous Chunk Preview: {preview_chunk_text(previous_chunk.raw_text) if previous_chunk else 'n/a'}",
                    f"Left Chunk ({len(left_chunk.raw_text)} chars): {preview_chunk_text(left_chunk.raw_text)}",
                    f"Right Chunk ({len(right_chunk.raw_text)} chars): {preview_chunk_text(right_chunk.raw_text)}",
                    f"Next Chunk Preview: {preview_chunk_text(next_chunk.raw_text) if next_chunk else 'n/a'}",
                ]
            )
        )
    window_text = "\n\n---\n\n".join(windows)
    return (
        "You are verifying document chunk boundaries after deterministic chunking.\n"
        "For each chunk boundary, decide whether the right chunk should stay separate or merge with the left chunk.\n"
        "Choose merge only when the right chunk is a continuation of the same semantic unit, list item group, or subtopic.\n"
        "Choose keep when the right chunk starts a different role, project, section, or independently meaningful unit.\n"
        "Do not rewrite or add facts. Do not use outside knowledge.\n"
        "Return one decision for every boundary in the same order.\n"
        "Return strict JSON only in the following format.\n"
        f'JSON schema:\n'
        f"{json.dumps(decision_skeleton, indent=2)}\n\n"
        f"Document Title: {document_title}\n"
        f"Chunk Max Chars: {chunk_max_chars}\n\n"
        f"Chunk Boundaries:\n{window_text}\n"
    )


def preview_chunk_text(text: str, limit: int = 420) -> str:
    flattened = " ".join(text.split())
    if len(flattened) <= limit:
        return flattened
    return f"{flattened[:limit].rstrip()}..."
