from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import select

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.core.config import get_settings
from app.db.session import session_scope
from app.models.entities import Document
from app.rag.extraction import extract_document
from app.rag.grounding import (
    THINK_BLOCK_RE,
)
from app.rag.prompts import LLM_NO_ANSWER_TOKEN
from app.rag.query_scope import QueryScopeDecision, determine_query_scope
from app.rag.query_expansion import infer_query_mode
from app.rag.retrieval import should_answer_question
from app.rag.types import SearchHit
from app.services.llm_client import OpenAICompatibleClient
from app.services.qa_service import (
    build_retrieval_queries,
    generate_answer_from_hits,
    load_all_chunk_evidence,
    retrieve_question_evidence,
)


JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)
FENCED_BLOCK_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)


@dataclass(slots=True)
class QuestionCase:
    id: str
    question: str
    expected_topics: list[str]
    expected_scope: str = "partial_chunks"


@dataclass(slots=True)
class ChunkSummary:
    chunk_id: str
    chunk_index: int
    section_title: str | None
    score: float
    semantic_score: float
    excerpt: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Amar_Agnihotri_Resume.pdf retrieval and answer quality.")
    parser.add_argument(
        "--questions",
        default="tests/data/amar_resume_questions.json",
        help="Path to the JSON file containing evaluation questions.",
    )
    parser.add_argument(
        "--filename",
        default="Amar_Agnihotri_Resume.pdf",
        help="Document filename to evaluate. Uses the most recently created matching document.",
    )
    parser.add_argument(
        "--document-id",
        default="",
        help="Optional explicit document id. If provided, it overrides --filename.",
    )
    parser.add_argument(
        "--output",
        default="reports/amar_resume_eval_report.json",
        help="Path to write the JSON evaluation report.",
    )
    parser.add_argument(
        "--retrieval-mode",
        choices=["latency", "quality"],
        default="latency",
        help="Retrieval strategy to evaluate.",
    )
    parser.add_argument(
        "--question-id",
        action="append",
        default=[],
        help="Optional question id to evaluate. Repeat to run a subset like --question-id q11 --question-id q12.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    questions = load_question_cases(Path(args.questions))
    if args.question_id:
        requested_ids = set(args.question_id)
        questions = [case for case in questions if case.id in requested_ids]
        if not questions:
            raise SystemExit(f"No questions matched requested ids: {sorted(requested_ids)}")
    llm = OpenAICompatibleClient()

    with session_scope() as db:
        document = load_document(db, document_id=args.document_id, filename=args.filename)
        if document is None:
            raise SystemExit(f"Document not found for filename={args.filename!r} document_id={args.document_id!r}")

        full_document_text = build_full_document_text(document)
        results = []
        for index, case in enumerate(questions, start=1):
            print(f"[{index}/{len(questions)}] Evaluating: {case.question}", flush=True)
            results.append(
                evaluate_question(
                    db=db,
                    document=document,
                    full_document_text=full_document_text,
                    case=case,
                    llm=llm,
                    retrieval_mode=args.retrieval_mode,
                )
            )

    report = build_report(document=document, questions=questions, results=results)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report["summary"], indent=2))
    print(f"Report written to {output_path}")


def load_question_cases(path: Path) -> list[QuestionCase]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [QuestionCase(**item) for item in payload]


def load_document(db, *, document_id: str, filename: str) -> Document | None:
    if document_id:
        return db.get(Document, document_id)
    statement = (
        select(Document)
        .where(Document.filename == filename)
        .order_by(Document.created_at.desc())
        .limit(1)
    )
    return db.execute(statement).scalar_one_or_none()


def build_full_document_text(document: Document) -> str:
    parsed = extract_document(
        filename=document.filename,
        content_type=document.content_type,
        payload=document.file_bytes,
    )
    lines: list[str] = [f"Document Title: {parsed.title}"]
    for block in parsed.blocks:
        prefix = ""
        if block.block_type == "heading":
            prefix = "#" * min(block.heading_level or 1, 3) + " "
        elif block.block_type == "bullet":
            prefix = "- " if not block.text.lstrip().startswith("•") else ""
        lines.append(f"{prefix}{block.text}")
    return "\n\n".join(lines)


def evaluate_question(
    *,
    db,
    document: Document,
    full_document_text: str,
    case: QuestionCase,
    llm: OpenAICompatibleClient,
    retrieval_mode: str,
) -> dict[str, Any]:
    scope_decision = determine_query_scope(
        question=case.question,
        documents=[document],
        llm=llm,
        conversation_history=[],
        trace_label=f"eval:{case.id}:query_scope",
    )
    scoped_documents = [document]
    if scope_decision.chunk_scope == "all_chunks":
        alternate_queries: list[str] = []
        hits = load_all_chunk_evidence(db, documents=scoped_documents)
    else:
        alternate_queries = build_retrieval_queries(
            documents=scoped_documents,
            query=case.question,
            llm=llm,
            db=db,
        )
        hits = retrieve_question_evidence(
            db,
            documents=scoped_documents,
            query=case.question,
            alternate_queries=alternate_queries,
            llm=llm,
            retrieval_mode=retrieval_mode,
            trace_label_prefix=f"eval:{case.id}",
        )
    pipeline_answer, answer_status, raw_answer = build_pipeline_answer(
        case.question,
        hits,
        llm,
        full_document_context=scope_decision.chunk_scope == "all_chunks",
        trace_label_prefix=f"eval:{case.id}",
    )
    retrieval_judgment = (
        judge_all_chunk_delivery(
            db=db,
            scope_decision=scope_decision,
            hits=hits,
            document=document,
        )
        if case.expected_scope == "all_chunks"
        else judge_retrieval(
            question_id=case.id,
            question=case.question,
            full_document_text=full_document_text,
            hits=hits,
            llm=llm,
        )
    )
    answer_judgment = judge_answer(
        question_id=case.id,
        question=case.question,
        full_document_text=full_document_text,
        candidate_answer=pipeline_answer,
        llm=llm,
    )

    return {
        "id": case.id,
        "question": case.question,
        "retrieval_mode": retrieval_mode,
        "expected_scope": case.expected_scope,
        "scope_decision": {
            "chunk_scope": scope_decision.chunk_scope,
            "target_document_ids": scope_decision.target_document_ids,
            "reason": scope_decision.reason,
            "document_mentions": scope_decision.document_mentions,
        },
        "query_mode": infer_query_mode(case.question),
        "expected_topics": case.expected_topics,
        "alternate_queries": alternate_queries,
        "retrieved_chunks": [chunk_to_dict(hit) for hit in hits],
        "should_answer_question": should_answer_question(hits),
        "raw_answer": raw_answer,
        "pipeline_answer": pipeline_answer,
        "answer_status": answer_status,
        "retrieval_judgment": retrieval_judgment,
        "answer_judgment": answer_judgment,
    }


def build_pipeline_answer(
    question: str,
    hits: list[SearchHit],
    llm: OpenAICompatibleClient,
    *,
    full_document_context: bool = False,
    trace_label_prefix: str | None = None,
) -> tuple[str, str, str]:
    settings = get_settings()
    if not should_answer_question(hits):
        return settings.answer_no_match_text, "no_answer", ""

    raw_answer, grounded_answer, fallback_answer = generate_answer_from_hits(
        question,
        hits,
        llm,
        full_document_context=full_document_context,
        trace_label_prefix=trace_label_prefix,
    )
    if grounded_answer.status == "no_answer":
        grounded_answer = fallback_answer
    return grounded_answer.answer, grounded_answer.status, raw_answer


def judge_all_chunk_delivery(
    *,
    db,
    scope_decision: QueryScopeDecision,
    hits: list[SearchHit],
    document: Document,
) -> dict[str, Any]:
    ordered_chunks = (
        db.query(Document)
        .filter(Document.id == document.id)
        .one()
        .chunks
    )
    expected_chunk_ids = [chunk.id for chunk in sorted(ordered_chunks, key=lambda item: item.chunk_index)]
    actual_chunk_ids = [hit.chunk_id for hit in hits]
    if scope_decision.chunk_scope != "all_chunks":
        return {
            "verdict": "fail",
            "score": 0.0,
            "explanation": "The router did not choose the all_chunks path for a broad question.",
            "missing_information": expected_chunk_ids,
        }
    if actual_chunk_ids == expected_chunk_ids:
        return {
            "verdict": "pass",
            "score": 1.0,
            "explanation": "All ordered chunks for the target document were provided to the LLM.",
            "missing_information": [],
        }
    missing_chunk_ids = [chunk_id for chunk_id in expected_chunk_ids if chunk_id not in actual_chunk_ids]
    if actual_chunk_ids:
        return {
            "verdict": "partial",
            "score": round(len(actual_chunk_ids) / max(len(expected_chunk_ids), 1), 3),
            "explanation": "The all_chunks path ran, but the full ordered chunk set was not delivered.",
            "missing_information": missing_chunk_ids,
        }
    return {
        "verdict": "fail",
        "score": 0.0,
        "explanation": "No chunks were delivered to the LLM for an all_chunks question.",
        "missing_information": expected_chunk_ids,
    }


def judge_retrieval(
    *,
    question_id: str,
    question: str,
    full_document_text: str,
    hits: list[SearchHit],
    llm: OpenAICompatibleClient,
) -> dict[str, Any]:
    retrieved_text = "\n\n---\n\n".join(
        [
            "\n".join(
                [
                    f"Chunk Index: {hit.chunk_index}",
                    f"Section: {hit.section_title or 'General'}",
                    f"Semantic Score: {hit.semantic_score:.4f}",
                    f"Text: {hit.raw_text}",
                ]
            )
            for hit in hits
        ]
    )
    prompt = (
        "You are grading retrieval recall for a document QA system.\n"
        "Use the full document text as the source of truth.\n"
        "Decide whether the retrieved chunks contain enough information to answer the question.\n"
        "Return only strict JSON with keys verdict, score, explanation, missing_information.\n"
        "verdict must be one of pass, partial, fail.\n"
        "score must be between 0 and 1.\n\n"
        f"Question: {question}\n\n"
        f"Retrieved chunks:\n{retrieved_text or 'No chunks retrieved.'}\n\n"
        f"Full document text:\n{full_document_text}\n"
    )
    return complete_json(
        llm,
        prompt,
        fallback={"verdict": "fail", "score": 0.0, "explanation": "Judge parsing failed.", "missing_information": []},
        trace_label=f"eval:{question_id}:retrieval_judge",
    )


def judge_answer(
    *,
    question_id: str,
    question: str,
    full_document_text: str,
    candidate_answer: str,
    llm: OpenAICompatibleClient,
) -> dict[str, Any]:
    prompt = (
        "You are grading answer quality for a document QA system.\n"
        "Use the full document text as the source of truth.\n"
        "Evaluate whether the candidate answer is relevant, correct, and complete enough for the question.\n"
        "Return only strict JSON with keys verdict, score, explanation, unsupported_claims, missing_points.\n"
        "verdict must be one of pass, partial, fail.\n"
        "score must be between 0 and 1.\n\n"
        f"Question: {question}\n\n"
        f"Candidate answer: {candidate_answer}\n\n"
        f"Full document text:\n{full_document_text}\n"
    )
    return complete_json(
        llm,
        prompt,
        fallback={
            "verdict": "fail",
            "score": 0.0,
            "explanation": "Judge parsing failed.",
            "unsupported_claims": [],
            "missing_points": [],
        },
        trace_label=f"eval:{question_id}:answer_judge",
    )


def complete_json(
    llm: OpenAICompatibleClient,
    prompt: str,
    *,
    fallback: dict[str, Any],
    trace_label: str | None = None,
) -> dict[str, Any]:
    try:
        raw = llm.complete(prompt, trace_label=trace_label).strip()
    except TypeError:
        raw = llm.complete(prompt).strip()
    cleaned = clean_llm_text(raw)
    candidate_blocks: list[str] = []

    fenced_match = FENCED_BLOCK_RE.search(cleaned)
    if fenced_match:
        candidate_blocks.append(fenced_match.group(1).strip())

    brace_match = JSON_BLOCK_RE.search(cleaned)
    if brace_match:
        candidate_blocks.append(brace_match.group(0).strip())

    candidate_blocks.append(cleaned)

    for candidate in candidate_blocks:
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value

    result = dict(fallback)
    result["raw_judge_output"] = cleaned
    return result


def clean_llm_text(text: str) -> str:
    without_thinking = THINK_BLOCK_RE.sub("", text).strip()
    fence_match = FENCED_BLOCK_RE.search(without_thinking)
    if fence_match:
        return fence_match.group(1).strip()
    return without_thinking


def chunk_to_dict(hit: SearchHit) -> dict[str, Any]:
    return asdict(
        ChunkSummary(
            chunk_id=hit.chunk_id,
            chunk_index=hit.chunk_index,
            section_title=hit.section_title,
            score=round(hit.score, 4),
            semantic_score=round(hit.semantic_score, 4),
            excerpt=hit.raw_text[:320],
        )
    )


def build_report(*, document: Document, questions: list[QuestionCase], results: list[dict[str, Any]]) -> dict[str, Any]:
    retrieval_passes = sum(1 for result in results if result["retrieval_judgment"].get("verdict") == "pass")
    retrieval_failures = sum(1 for result in results if result["retrieval_judgment"].get("verdict") == "fail")
    answer_passes = sum(1 for result in results if result["answer_judgment"].get("verdict") == "pass")
    answer_failures = sum(1 for result in results if result["answer_judgment"].get("verdict") == "fail")
    answer_no_match_count = sum(1 for result in results if result["answer_status"] == "no_answer")

    return {
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "document_id": document.id,
            "filename": document.filename,
            "question_count": len(questions),
            "llm_model": get_settings().effective_openai_model,
            "retrieval_mode": results[0]["retrieval_mode"] if results else "latency",
        },
        "summary": {
            "retrieval_passes": retrieval_passes,
            "retrieval_failures": retrieval_failures,
            "retrieval_pass_rate": round(retrieval_passes / len(questions), 3) if questions else 0.0,
            "answer_passes": answer_passes,
            "answer_failures": answer_failures,
            "answer_pass_rate": round(answer_passes / len(questions), 3) if questions else 0.0,
            "answer_no_match_count": answer_no_match_count,
        },
        "results": results,
    }


if __name__ == "__main__":
    main()
