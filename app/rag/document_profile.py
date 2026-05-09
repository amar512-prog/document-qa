from __future__ import annotations

import re
from collections import Counter

from app.rag.types import ChunkDraft, DocumentProfile, ParsedDocument


WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9+/.-]{2,}")
CAPITALIZED_ENTITY_RE = re.compile(r"\b(?:[A-Z][a-z]+|[A-Z]{2,}|[A-Z][a-z]+[A-Z][A-Za-z]+)(?:\s+(?:[A-Z][a-z]+|[A-Z]{2,}|[A-Z][a-z]+[A-Z][A-Za-z]+)){0,4}\b")
PHRASE_LABEL_RE = re.compile(r"^[•*-]?\s*([A-Za-z][A-Za-z0-9 &+/.-]{2,40}):\s+")
STOPWORDS = {
    "about",
    "after",
    "before",
    "being",
    "between",
    "document",
    "from",
    "into",
    "other",
    "section",
    "their",
    "these",
    "those",
    "under",
    "using",
    "what",
    "when",
    "where",
    "which",
    "with",
}


def build_document_profile(parsed_document: ParsedDocument, chunks: list[ChunkDraft]) -> DocumentProfile:
    section_titles = unique_preserving_order(
        normalize_term(title)
        for title in (
            [block.text for block in parsed_document.blocks if block.block_type == "heading"]
            + [chunk.section_title or "" for chunk in chunks]
        )
        if normalize_term(title)
    )

    keyphrase_counts: Counter[str] = Counter()
    entity_counts: Counter[str] = Counter()

    for block in parsed_document.blocks:
        text = re.sub(r"\s+", " ", block.text).strip()
        if not text:
            continue
        for label in extract_label_phrases(text):
            keyphrase_counts[label] += 3
        for phrase in extract_title_like_phrases(text):
            keyphrase_counts[phrase] += 2
        for token in extract_notable_tokens(text):
            keyphrase_counts[token] += 1
        for entity in extract_entities(text):
            entity_counts[entity] += 1

    for section_title in section_titles:
        keyphrase_counts[section_title] += 4

    keyphrases = ranked_terms(keyphrase_counts, limit=12)
    entities = ranked_terms(entity_counts, limit=10)
    summary_text = build_summary(parsed_document.title, section_titles, keyphrases)

    return DocumentProfile(
        summary_text=summary_text,
        keyphrases=keyphrases,
        entities=entities,
        section_titles=section_titles[:12],
    )


def build_summary(title: str, section_titles: list[str], keyphrases: list[str]) -> str:
    summary_parts = [title.strip()]
    salient_sections = select_salient_sections(section_titles)
    if salient_sections:
        summary_parts.append(f"Key sections: {', '.join(salient_sections[:6])}.")
    if keyphrases:
        summary_parts.append(f"Key topics: {', '.join(keyphrases[:6])}.")
    return " ".join(part for part in summary_parts if part).strip()


def extract_label_phrases(text: str) -> list[str]:
    phrases: list[str] = []
    for line in text.splitlines():
        match = PHRASE_LABEL_RE.match(line.strip())
        if not match:
            continue
        phrases.append(normalize_term(match.group(1)))
    return [phrase for phrase in phrases if phrase]


def extract_title_like_phrases(text: str) -> list[str]:
    phrases: list[str] = []
    for line in text.splitlines():
        stripped = line.strip("•*- ").strip()
        if 3 <= len(stripped.split()) <= 8 and stripped.endswith(":"):
            phrases.append(normalize_term(stripped.rstrip(":")))
    return [phrase for phrase in phrases if phrase]


def extract_notable_tokens(text: str) -> list[str]:
    tokens: list[str] = []
    for match in WORD_RE.findall(text):
        lowered = match.lower()
        if lowered in STOPWORDS:
            continue
        if match.isdigit():
            continue
        if len(match) <= 3 and match.lower() == match:
            continue
        tokens.append(normalize_term(match))
    return tokens


def extract_entities(text: str) -> list[str]:
    entities: list[str] = []
    for match in CAPITALIZED_ENTITY_RE.findall(text):
        normalized = normalize_term(match)
        if not normalized:
            continue
        if normalized.lower() in STOPWORDS:
            continue
        if len(normalized.split()) == 1 and normalized.isupper() and len(normalized) <= 3:
            continue
        entities.append(normalized)
    return entities


def ranked_terms(counts: Counter[str], *, limit: int) -> list[str]:
    ranked = sorted(
        ((term, count) for term, count in counts.items() if is_useful_term(term)),
        key=lambda item: (item[1], len(item[0])),
        reverse=True,
    )
    return [term for term, _ in ranked[:limit]]


def is_useful_term(term: str) -> bool:
    lowered = term.lower()
    if lowered in STOPWORDS:
        return False
    if len(lowered) <= 2:
        return False
    if lowered.isdigit():
        return False
    return True


def normalize_term(value: str) -> str:
    cleaned = re.sub(r"\s+", " ", value).strip(" .,:;|-")
    return cleaned[:80]


def select_salient_sections(section_titles: list[str]) -> list[str]:
    scored = sorted(
        section_titles,
        key=lambda title: (section_salience_score(title), len(title)),
        reverse=True,
    )
    return unique_preserving_order(scored)


def section_salience_score(title: str) -> int:
    words = title.split()
    score = min(len(words), 6)
    if ":" in title:
        score += 2
    if len(words) >= 3:
        score += 1
    return score


def unique_preserving_order(values) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        key = value.lower()
        if key in seen:
            continue
        seen.add(key)
        ordered.append(value)
    return ordered
