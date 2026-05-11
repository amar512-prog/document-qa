from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_REPORT = ROOT_DIR / "reports" / "amar_resume_eval_report_quality_mode_11May.json"
DEFAULT_OUTPUT = ROOT_DIR / "reports" / "quality_failed_question_llm_traces.json"
DEFAULT_CONTAINER = "hirehub_task_amar-api-1"
QUALITY_LABEL_MARKERS = ("quality_query_plan", "quality_evidence_judge")

TRACE_LINE_RE = re.compile(
    r"^\[(?P<kind>llm-trace(?:-failure)?)\]\s+label=(?P<label>\S+)\s+model=(?P<model>\S+)\s+endpoint=(?P<endpoint>\S+)\s+"
    r"fallback=(?P<fallback>\S+)\s+timeout_s=(?P<timeout_s>\S+)\s+elapsed_ms=(?P<elapsed_ms>\S+)\s+"
    r"prompt_chars=(?P<prompt_chars>\S+)\s+response_chars=(?P<response_chars>\S+)"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Trace quality-mode-only LLM calls for failed questions from a prior evaluation report."
    )
    parser.add_argument("--report", default=str(DEFAULT_REPORT), help="Prior evaluation report to inspect for failed question ids.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Path to write the structured trace JSON.")
    parser.add_argument("--container", default=DEFAULT_CONTAINER, help="Docker container name for the local API service.")
    parser.add_argument("--filename", default="Amar_Agnihotri_Resume.pdf", help="Document filename to evaluate inside the container.")
    parser.add_argument("--document-id", default="", help="Optional explicit document id to pass to the evaluator inside the container.")
    parser.add_argument(
        "--question-id",
        action="append",
        default=[],
        help="Optional explicit question id. Repeat to override the failed ids read from the report.",
    )
    parser.add_argument(
        "--include-all-llm-calls",
        action="store_true",
        help="Include all traced LLM calls instead of only quality-only calls.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report_path = Path(args.report)
    output_path = Path(args.output)
    question_ids = args.question_id or load_failed_question_ids(report_path)
    if not question_ids:
        raise SystemExit("No failed or partial questions found to trace.")

    traces: list[dict[str, object]] = []
    raw_runs: list[dict[str, object]] = []
    for question_id in question_ids:
        completed = run_question_trace(
            container=args.container,
            filename=args.filename,
            document_id=args.document_id,
            question_id=question_id,
        )
        raw_runs.append(
            {
                "question_id": question_id,
                "returncode": completed.returncode,
                "stdout": completed.stdout,
                "stderr": completed.stderr,
            }
        )
        traces.extend(
            parse_trace_blocks(
                completed.stdout,
                question_id=question_id,
                quality_only=not args.include_all_llm_calls,
            )
        )

    output = {
        "source_report": str(report_path),
        "question_ids": question_ids,
        "trace_count": len(traces),
        "traces": traces,
        "raw_runs": raw_runs,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps({"question_ids": question_ids, "trace_count": len(traces), "output": str(output_path)}, indent=2))


def load_failed_question_ids(report_path: Path) -> list[str]:
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    question_ids: list[str] = []
    for row in payload.get("results", []):
        retrieval_verdict = extract_verdict(row, primary_key="retrieval_judgment", fallback_key="retrieval_evaluation")
        answer_verdict = extract_verdict(row, primary_key="answer_judgment", fallback_key="answer_evaluation")
        if retrieval_verdict != "pass" or answer_verdict != "pass":
            question_ids.append(row["id"])
    return question_ids


def extract_verdict(row: dict[str, object], *, primary_key: str, fallback_key: str) -> str | None:
    for key in (primary_key, fallback_key):
        payload = row.get(key)
        if not isinstance(payload, dict):
            continue
        verdict = payload.get("verdict", payload.get("label"))
        if isinstance(verdict, str) and verdict.strip():
            return verdict.strip().lower()
    return None


def run_question_trace(
    *,
    container: str,
    filename: str,
    document_id: str,
    question_id: str,
) -> subprocess.CompletedProcess[str]:
    command = [
        "docker",
        "exec",
        container,
        "sh",
        "-lc",
        build_container_command(filename=filename, document_id=document_id, question_id=question_id),
    ]
    return subprocess.run(command, capture_output=True, text=True, cwd=ROOT_DIR)


def build_container_command(*, filename: str, document_id: str, question_id: str) -> str:
    filename_arg = f" --filename {shell_quote(filename)}" if filename else ""
    document_id_arg = f" --document-id {shell_quote(document_id)}" if document_id else ""
    return (
        "LLM_TRACE_ENABLED=true PYTHONPATH=/app python scripts/evaluate_resume_questions.py"
        f"{filename_arg}"
        f"{document_id_arg}"
        " --retrieval-mode quality"
        f" --question-id {shell_quote(question_id)}"
        f" --output /app/reports/trace_{question_id}.json"
    )


def shell_quote(value: str) -> str:
    return "'" + value.replace("'", "'\"'\"'") + "'"


def parse_trace_blocks(
    stdout: str,
    *,
    question_id: str,
    quality_only: bool,
) -> list[dict[str, object]]:
    traces: list[dict[str, object]] = []
    lines = stdout.splitlines()
    index = 0
    while index < len(lines):
        match = TRACE_LINE_RE.match(lines[index].strip())
        if not match:
            index += 1
            continue

        label = match.group("label")
        if quality_only and not any(marker in label for marker in QUALITY_LABEL_MARKERS):
            index += 1
            continue

        index += 1
        prompt = ""
        response = ""
        while index < len(lines) and lines[index].strip() != "PROMPT_BEGIN":
            index += 1
        if index < len(lines) and lines[index].strip() == "PROMPT_BEGIN":
            index += 1
            prompt_lines: list[str] = []
            while index < len(lines) and lines[index].strip() != "PROMPT_END":
                prompt_lines.append(lines[index])
                index += 1
            prompt = "\n".join(prompt_lines)
        while index < len(lines) and lines[index].strip() != "RESPONSE_BEGIN":
            index += 1
        if index < len(lines) and lines[index].strip() == "RESPONSE_BEGIN":
            index += 1
            response_lines: list[str] = []
            while index < len(lines) and lines[index].strip() != "RESPONSE_END":
                response_lines.append(lines[index])
                index += 1
            response = "\n".join(response_lines)

        trace_entry = match.groupdict()
        trace_entry.update(
            {
                "question_id": question_id,
                "prompt": prompt,
                "response": response,
            }
        )
        traces.append(trace_entry)
        index += 1
    return traces


if __name__ == "__main__":
    main()
