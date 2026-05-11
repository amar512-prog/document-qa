from __future__ import annotations
import json

from app.core.config import get_settings
from app.rag.types import ChunkDraft, SearchHit


LLM_NO_ANSWER_TOKEN = "NO_ANSWER"


def build_answer_prompt(question: str, hits: list[SearchHit], *, full_document_context: bool = False) -> str:
    no_answer_text = get_settings().answer_no_match_text
    evidence_lines = []
    for index, hit in enumerate(hits, start=1):
        evidence_lines.append(
            "\n".join(
                [
                    f"Citation ID: C{index}",
                    f"Document: {hit.document_title or hit.document_filename}",
                    f"Section: {hit.section_title or 'General'}",
                    f"Heading Path: {' > '.join(hit.heading_path) if hit.heading_path else 'General'}",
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
            "For overview, summary, comparison, recommendation, or other broad synthesis questions, synthesize across the relevant sections instead of answering from only the first chunk.\n"
            "Prefer 2 to 3 lines that cover the main supported themes requested by the question.\n"
            "Keep the answer in a clear order that follows the question or the document structure when that improves clarity.\n"
            "When summarizing broad document context, output 2 to 3 lines only.\n"
            "Each line must contain exactly one sentence.\n"
            "Attach citations to each line immediately after the sentence on the same line.\n"
            "Use exactly one citation block at the end of each line. If a line needs support from more than one chunk, put every id inside the same final block.\n"
            "Do not emit placeholder labels or section headers without a complete sentence.\n"
        )
    return (
        "You are a document question-answering assistant.\n"
        "Answer only from the supplied evidence.\n"
        f"If the evidence does not answer the question, respond with exactly {LLM_NO_ANSWER_TOKEN}.\n"
        f"{scope_guidance}"
        "If the evidence contains labeled fields or taxonomy-style lists, answer with the matching label and its exact value instead of switching to related projects, systems, or entities.\n"
        "For labeled list questions, prefer one complete sentence that gives the requested label and its full value from the evidence.\n"
        "If the question names a specific entity and asks for a role, title, requirement, qualification, or other value, answer only from the evidence line that names that same entity.\n"
        "For evaluative questions such as why something is a good match, state the supported reasons rather than only listing entity names.\n"
        "Do not infer a value from semantically related evidence when the explicit label or value is missing.\n"
        "Otherwise, return 1 to 4 plain lines.\n"
        "Each line must contain exactly one sentence followed by exactly one citation block in the format [[C1]] or [[C1,C2]].\n"
        "Only the values shown after Citation ID are legal citation ids.\n"
        "Use only citation ids such as C1, C2, and C3 exactly as shown in the evidence. Never cite document ids, section names, or placeholder text.\n"
        "Every line must start with normal sentence text. Never output citations by themselves.\n"
        "Do not put a sentence first and then append separate citation-only blocks afterward. Keep each sentence and its single final citation block together on the same line.\n"
        "A line that starts with [[ or contains only a citation block is invalid.\n"
        "Do not output JSON, markdown fences, headings, or commentary.\n"
        "Do not use bullet markers. Do not cite any chunk that is not in the evidence.\n"
        f"If you cannot write at least one supported sentence in this format, respond with exactly {LLM_NO_ANSWER_TOKEN}.\n"
        f"Do not use outside knowledge. The safe fallback text shown to the user is: {no_answer_text}\n\n"
        f"Question: {question}\n\n"
        f"Evidence:\n{evidence}\n"
    )


def build_answer_repair_prompt(
    question: str,
    hits: list[SearchHit],
    invalid_answer: str,
    *,
    full_document_context: bool = False,
) -> str:
    no_answer_text = get_settings().answer_no_match_text
    evidence_lines = []
    for index, hit in enumerate(hits, start=1):
        evidence_lines.append(
            "\n".join(
                [
                    f"Citation ID: C{index}",
                    f"Document: {hit.document_title or hit.document_filename}",
                    f"Section: {hit.section_title or 'General'}",
                    f"Heading Path: {' > '.join(hit.heading_path) if hit.heading_path else 'General'}",
                    "Evidence:",
                    hit.raw_text,
                ]
            )
        )
    evidence = "\n\n---\n\n".join(evidence_lines)
    scope_guidance = ""
    if full_document_context:
        scope_guidance = (
            "This is a broad full-document question.\n"
            "Rewrite the answer into 2 to 3 complete lines that cover the major supported themes in a clear order.\n"
            "Follow the question or the document structure when deciding the order of themes.\n"
            "Each repaired line must contain exactly one sentence.\n"
        )
    return (
        "You are repairing an answer that did not follow the required citation format.\n"
        "Rewrite the draft answer using only the supplied evidence.\n"
        f"If the evidence still does not answer the question, respond with exactly {LLM_NO_ANSWER_TOKEN}.\n"
        f"{scope_guidance}"
        "If the draft already contains supported content, preserve the same meaning and fix only the formatting and citations.\n"
        "Return only plain lines.\n"
        "Every line must contain exactly one complete sentence followed immediately by exactly one citation block in the format [[C1]] or [[C1,C2]].\n"
        "Only the values shown after Citation ID are legal citation ids.\n"
        "Use only citation ids such as C1, C2, and C3 exactly as shown in the evidence. Never cite document ids, section names, or placeholder text.\n"
        "If a line needs support from several chunks, place all of those ids inside one final citation block instead of using multiple separate citation blocks.\n"
        "A line that starts with [[ or contains only a citation block is invalid.\n"
        "Never output citation-only lines, headings, placeholders, JSON, or markdown fences.\n"
        "Never use a citation id that is not in the evidence.\n"
        f"If you cannot produce at least one supported sentence in this exact format, respond with exactly {LLM_NO_ANSWER_TOKEN}.\n"
        f"The safe fallback text shown to the user is: {no_answer_text}\n\n"
        f"Question: {question}\n\n"
        f"Invalid draft answer:\n{invalid_answer}\n\n"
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
        "For focused fact or list questions, only mention labels or values that are explicitly named in the provided summary, section titles, key phrases, or entities.\n"
        f"If the requested label or value is not explicit in the provided document map, respond with exactly {LLM_NO_ANSWER_TOKEN}.\n"
        "Do not substitute related projects, systems, or technologies for the requested label.\n"
        "Return only 1 to 3 concise sentences, or the exact token if there is not enough explicit evidence.\n\n"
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
        "Treat this as precise retrieval query rewriting, not summarization.\n"
        "Each query must be short and search-oriented, not a sentence or explanation.\n"
        "Prefer 2 to 8 words per query.\n"
        "Start from the exact answer type requested by the question.\n"
        "Preserve the exact requested field, label, title, role, requirement, qualification, company, organization, product, project, or section whenever possible.\n"
        "If the question names an entity, keep that entity unchanged in at least one query.\n"
        "For field or list questions, keep the field name in the query and optionally combine it with a relevant section or entity.\n"
        "Existing retrieval queries may contain long context-augmented strings. Do not copy those long strings verbatim; distill them into concise search terms.\n"
        "Reuse section titles, key phrases, entities, and document terminology only when they directly support the requested field or entity.\n"
        "Do not introduce a named entity from the document profile unless that same entity already appears in the question or clearly names the requested field or section.\n"
        "If the requested field is not explicit in the document profile, prefer field-only queries or field-plus-section queries such as '<field name>' or '<field name> <section name>' instead of attaching unrelated entities.\n"
        "Do not broaden the question into generic substitutes such as systems, technologies, data, experience, or topics when the user asked for a specific field or entity.\n"
        "Useful generic patterns include: '<field name>', '<field name> <section name>', '<entity name> role', '<entity name> title', or '<distinctive feature> project'.\n"
        "If no additional query would be meaningfully better than the existing queries, return an empty list.\n"
        "Do not add outside facts. Do not answer the question. Do not explain whether the answer exists.\n"
        'Return strict JSON only in the format: {"queries":["..."],"focus":"..."}\n'
        "focus should be a short noun phrase describing the answer-bearing evidence to prefer, or an empty string.\n\n"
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
    for index, hit in enumerate(hits, start=1):
        candidate_lines.append(
            "\n".join(
                [
                    f"Candidate ID: H{index}",
                    f"Chunk ID: {hit.chunk_id}",
                    f"Document: {hit.document_title or hit.document_filename}",
                    f"Section: {hit.section_title or 'General'}",
                    f"Heading Path: {' > '.join(hit.heading_path) if hit.heading_path else 'General'}",
                    "Excerpt:",
                    hit.raw_text[:480],
                ]
            )
        )
    candidate_text = "\n\n---\n\n".join(candidate_lines)
    return (
        "You are selecting the best evidence chunks for a document question-answering system.\n"
        "Choose the chunks that are most likely to answer the question from the provided candidates only.\n"
        "A candidate is directly answer-bearing only when it explicitly contains the requested field label, named entity, answer value, or an obvious answer-bearing statement.\n"
        "Do not choose a candidate only because it seems semantically similar or sounds topically related.\n"
        "Background chunks that mention related projects, technologies, work history, or themes without the requested field or entity should usually be treated as weak evidence.\n"
        "For labeled list or field questions, prioritize candidates whose section title or excerpt explicitly contains the requested field label or a complete value for that field.\n"
        "For role, title, employer, or organization questions, prioritize candidates that mention the same named organization and a role or title pattern in the same chunk.\n"
        "For project questions, prioritize candidates that mention the same project name or the distinctive feature named in the question.\n"
        "For 'which' questions, prefer the candidate that uniquely identifies one item instead of a general overview chunk.\n"
        "Prefer complementary evidence only when every selected candidate adds direct answer content.\n"
        "If none of the candidates directly answer the question, set verdict to weak. In that case selected_candidate_ids should usually be empty and refined_query should be one short field-preserving retrieval query.\n"
        "Any refined query must stay close to the original answer type and must not broaden the request into generic background terms.\n"
        "Do not answer the question.\n"
        'Return strict JSON only in the format: {"verdict":"sufficient","selected_candidate_ids":["H1"],"refined_query":null,"reason":"..."}\n'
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
        "Your job is only to choose context scope and document ids. Do not decide whether the documents contain the answer.\n"
        "Never justify the scope by claiming that the answer is absent or present. The reason should explain only why the scope is broad or focused.\n"
        "Choose only one chunk scope:\n"
        "- all_chunks: use when the answer needs the full document or full selected documents, such as broad summaries, overall overviews, or cross-document comparisons.\n"
        "- partial_chunks: use when a smaller set of passages is enough, such as a fact lookup, list lookup, or focused question.\n"
        "Use all_chunks for questions about the full document, broad overviews, section-spanning synthesis, cross-document comparisons, broad evaluations that depend on evidence from many sections, or questions explicitly based on the full or entire document.\n"
        "Use partial_chunks for focused fact, list, role/title, qualification, requirement, tool, framework, project, or section lookups.\n"
        "Also choose which selected documents the question is referring to.\n"
        "If the question names document titles, filenames, or document-specific information, select only those matching documents.\n"
        "If the question is about all selected documents or comparing documents, select all relevant documents.\n"
        "If only one document is selected, return that document id.\n"
        "Return strict JSON only in the format:\n"
        '{"chunk_scope":"partial_chunks","target_document_ids":["doc-1"],"reason":"...","document_mentions":["..."]}\n'
        "target_document_ids must come only from the provided roster, and must use the real ids from the roster rather than placeholders.\n\n"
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
