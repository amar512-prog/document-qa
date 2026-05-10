from __future__ import annotations

import io
import re
from collections.abc import Iterable
from xml.etree import ElementTree as ET

from pypdf import PdfReader

from app.rag.types import ParsedBlock, ParsedDocument


HEADING_NUMBER_RE = re.compile(r"^(\d+(?:\.\d+)*)[\).:-]?\s+")
BULLET_RE = re.compile(r"^(?:[-*•]|\d+[\).])\s+")
DATE_RANGE_RE = re.compile(
    r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\s+\d{4}\s*-\s*(?:Present|Current|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\s+\d{4})\b",
    re.IGNORECASE,
)


def extract_document(filename: str, content_type: str, payload: bytes) -> ParsedDocument:
    extension = filename.rsplit(".", 1)[-1].lower()
    if extension == "pdf":
        return extract_pdf(payload)
    if extension == "docx":
        return extract_docx(payload)
    raise ValueError(f"Unsupported file type: {content_type or filename}")


def extract_pdf(payload: bytes) -> ParsedDocument:
    reader = PdfReader(io.BytesIO(payload))
    blocks: list[ParsedBlock] = []
    title: str | None = None

    for page_number, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        paragraphs = split_paragraphs(raw_text)
        for paragraph in paragraphs:
            normalized = normalize_text(paragraph)
            if not normalized:
                continue
            block_type, heading_level = classify_text_block(normalized)
            if title is None and normalized:
                title = normalized[:255]
            blocks.append(
                ParsedBlock(
                    text=normalized,
                    block_type=block_type,
                    page_number=page_number,
                    heading_level=heading_level,
                )
            )

    blocks = merge_pdf_blocks(blocks)

    if not blocks:
        raise ValueError("No readable text found in the uploaded document.")

    return ParsedDocument(title=title or "Uploaded PDF", blocks=blocks)


def extract_docx(payload: bytes) -> ParsedDocument:
    from docx import Document as DocxDocument

    document = DocxDocument(io.BytesIO(payload))
    blocks: list[ParsedBlock] = []
    title: str | None = None

    for paragraph in document.paragraphs:
        text = normalize_text(paragraph.text)
        if not text:
            continue
        style_name = (paragraph.style.name if paragraph.style else "").lower()
        heading_level = heading_level_from_style(style_name) or classify_text_block(text)[1]
        block_type = "heading" if heading_level else classify_text_block(text)[0]
        if title is None:
            title = text[:255]
        blocks.append(
            ParsedBlock(
                text=text,
                block_type=block_type,
                page_number=None,
                heading_level=heading_level,
            )
        )

    for table in document.tables:
        rows: list[str] = []
        for row in table.rows:
            values = [normalize_text(cell.text) for cell in row.cells]
            values = [value for value in values if value]
            if values:
                rows.append(" | ".join(values))
        if rows:
            blocks.append(
                ParsedBlock(
                    text="\n".join(rows),
                    block_type="table",
                    page_number=None,
                    heading_level=None,
                )
            )

    if not blocks:
        raise ValueError("No readable text found in the uploaded document.")

    return ParsedDocument(title=title or "Uploaded DOCX", blocks=blocks)


def split_paragraphs(raw_text: str) -> list[str]:
    chunks = re.split(r"\n\s*\n", raw_text)
    if len(chunks) == 1:
        return [line for line in raw_text.splitlines() if line.strip()]
    return chunks


def normalize_text(text: str) -> str:
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def heading_level_from_style(style_name: str) -> int | None:
    if not style_name.startswith("heading"):
        return None
    digits = "".join(ch for ch in style_name if ch.isdigit())
    return int(digits) if digits else 1


def classify_text_block(text: str) -> tuple[str, int | None]:
    if BULLET_RE.match(text):
        return "bullet", None
    if looks_like_heading(text):
        return "heading", infer_heading_level(text)
    return "paragraph", None


def looks_like_heading(text: str) -> bool:
    if BULLET_RE.match(text):
        return False
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) > 2:
        return False
    word_count = len(re.findall(r"\w+", text))
    if word_count == 0:
        return False
    if re.search(r"[.!?]$", text) and not text.endswith(":"):
        return False
    if HEADING_NUMBER_RE.match(text):
        return True
    if word_count <= 10 and text.endswith(":"):
        return True
    if word_count <= 8 and text == text.upper():
        return True
    if word_count >= 2 and word_count <= 10 and text.istitle():
        return True
    return False


def infer_heading_level(text: str) -> int:
    numbered = HEADING_NUMBER_RE.match(text)
    if numbered:
        return min(numbered.group(1).count(".") + 1, 3)
    if text == text.upper():
        return 1
    return 2


def merge_pdf_blocks(blocks: list[ParsedBlock]) -> list[ParsedBlock]:
    merged: list[ParsedBlock] = []
    for block in blocks:
        if merged and should_merge_pdf_block(merged[-1], block):
            previous = merged[-1]
            merged[-1] = ParsedBlock(
                text=merge_block_text(previous.text, block.text),
                block_type=previous.block_type,
                page_number=previous.page_number,
                heading_level=previous.heading_level,
            )
            continue
        merged.append(block)
    return merged


def should_merge_pdf_block(previous: ParsedBlock, current: ParsedBlock) -> bool:
    if previous.page_number != current.page_number:
        return False
    if previous.block_type == "heading" or current.block_type in {"heading", "bullet", "table"}:
        return False
    if looks_like_structural_anchor(current.text):
        return False
    if previous.block_type == "bullet":
        return starts_with_continuation(current.text) or not ends_with_terminal_punctuation(previous.text)
    if previous.block_type == "paragraph":
        return starts_with_continuation(current.text) or not ends_with_terminal_punctuation(previous.text)
    return False


def merge_block_text(previous_text: str, current_text: str) -> str:
    return re.sub(r"\s+", " ", f"{previous_text.strip()} {current_text.strip()}").strip()


def starts_with_continuation(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    if stripped[0].islower():
        return True
    return stripped.startswith(("(", "[", ",", ";", ":"))


def ends_with_terminal_punctuation(text: str) -> bool:
    return bool(re.search(r"[.!?]\s*$", text.strip()))


def looks_like_structural_anchor(text: str) -> bool:
    stripped = text.strip()
    if not stripped or len(stripped) > 180:
        return False
    if looks_like_heading(stripped):
        return True
    if DATE_RANGE_RE.search(stripped):
        return True
    if " - " in stripped and sum(1 for word in stripped.split() if word[:1].isupper()) >= 2:
        return True
    return False


def extract_text_from_xml_runs(elements: Iterable[ET.Element]) -> str:
    return " ".join("".join(node.itertext()) for node in elements if "".join(node.itertext()).strip())
