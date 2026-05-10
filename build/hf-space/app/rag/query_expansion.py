from __future__ import annotations

import re

from app.models.entities import Document


WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9+/.-]{2,}")
LIST_HINTS = {"list", "enumerate", "show", "what are", "which are", "what is listed", "name"}
SUMMARY_HINTS = {"summarize", "summary", "overview", "main points"}
COMPARE_HINTS = {"compare", "difference", "versus", "best match", "which one", "across"}
QUESTION_FILLER_TOKENS = {
    "a",
    "an",
    "and",
    "are",
    "candidate",
    "document",
    "does",
    "do",
    "for",
    "from",
    "has",
    "have",
    "his",
    "her",
    "in",
    "is",
    "listed",
    "mentions",
    "mentioned",
    "of",
    "profile",
    "that",
    "the",
    "their",
    "this",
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
GENERIC_QUERY_SUBJECTS = {"candidate", "document", "profile"}
PRECISE_QUERY_LABELS = {
    "automation",
    "capability",
    "cloud",
    "database",
    "degree",
    "education",
    "framework",
    "language",
    "library",
    "position",
    "qualification",
    "role",
    "skill",
    "technology",
    "title",
    "tool",
}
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


def infer_query_mode(question: str) -> str:
    lowered = question.lower().strip()
    if any(hint in lowered for hint in COMPARE_HINTS):
        return "comparison"
    if any(hint in lowered for hint in SUMMARY_HINTS):
        return "summary"
    if re.match(r"^(?:what|which)\s+[a-z0-9_-]+s\b", lowered):
        return "list"
    if any(hint in lowered for hint in LIST_HINTS):
        return "list"
    return "fact"


def build_conservative_expansion(question: str, documents: list[Document]) -> str | None:
    sections, keyphrases, entities, summary_text = merge_document_profiles(documents)
    if not any([sections, keyphrases, entities, summary_text]):
        return None

    keywords = extract_keywords(question)
    mode = infer_query_mode(question)
    requested_label = extract_requested_label(question)
    precise_query = mode in {"fact", "list"} and is_precise_query_label(requested_label)
    allow_fallback = mode in {"summary", "comparison"} or not precise_query

    relevant_sections = select_relevant_terms(
        sections,
        keywords,
        fallback_limit=5 if mode in {"list", "summary"} else 3,
        allow_fallback=allow_fallback,
    )
    relevant_keyphrases = select_relevant_terms(
        keyphrases,
        keywords,
        fallback_limit=6 if mode == "list" else 4,
        allow_fallback=allow_fallback,
    )
    relevant_entities = select_relevant_terms(
        entities,
        keywords,
        fallback_limit=3 if mode == "comparison" else 2,
        allow_fallback=allow_fallback,
    )

    include_summary_text = mode in {"summary", "comparison"} or (
        not precise_query and any([relevant_sections, relevant_keyphrases, relevant_entities])
    )

    if precise_query and not any([relevant_sections, relevant_keyphrases, relevant_entities]):
        return None

    context_lines = [question]
    if summary_text and include_summary_text:
        context_lines.append(f"Document map: {summary_text}")
    if relevant_sections:
        context_lines.append(f"Relevant sections: {', '.join(relevant_sections)}")
    if relevant_keyphrases:
        context_lines.append(f"Relevant topics: {', '.join(relevant_keyphrases)}")
    if relevant_entities:
        context_lines.append(f"Relevant entities: {', '.join(relevant_entities)}")

    if len(context_lines) == 1:
        return None

    expanded = "\n".join(context_lines).strip()
    return expanded if expanded != question else None


def should_run_hyde(question: str, hits) -> bool:
    if not hits:
        return True
    mode = infer_query_mode(question)
    top_semantic = hits[0].semantic_score
    requested_label = extract_requested_label(question)
    if mode == "list" and requested_label and lacks_structural_coverage(hits, requested_label=requested_label):
        return True
    if top_semantic < 0.32:
        return True
    if mode in {"list", "summary"} and top_semantic < 0.45:
        return True
    return False


def merge_document_profiles(documents: list[Document]) -> tuple[list[str], list[str], list[str], str]:
    sections = unique_preserving_order(
        section
        for document in documents
        for section in (document.section_titles or [])
        if section
    )
    keyphrases = unique_preserving_order(
        phrase
        for document in documents
        for phrase in (document.keyphrases or [])
        if phrase
    )
    entities = unique_preserving_order(
        entity
        for document in documents
        for entity in (document.entities or [])
        if entity
    )
    summaries = [document.summary_text.strip() for document in documents if document.summary_text and document.summary_text.strip()]
    summary_text = " ".join(summaries[:2])
    return sections, keyphrases, entities, summary_text


def select_relevant_terms(
    terms: list[str],
    keywords: set[str],
    *,
    fallback_limit: int,
    allow_fallback: bool,
) -> list[str]:
    if not terms:
        return []

    if not keywords:
        if not allow_fallback:
            return []
        return terms[:fallback_limit]

    matched: list[str] = []
    fallback: list[str] = []
    for term in terms:
        term_keywords = extract_keywords(term)
        if keywords & term_keywords:
            matched.append(term)
        else:
            fallback.append(term)

    if matched:
        return matched[:fallback_limit]
    if not allow_fallback:
        return []
    fallback.sort(key=term_specificity_score, reverse=True)
    return fallback[:fallback_limit]


def extract_keywords(text: str) -> set[str]:
    return {
        word.lower()
        for word in WORD_RE.findall(text)
        if len(word) > 2
    }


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


def term_specificity_score(term: str) -> tuple[int, int]:
    words = term.split()
    return (min(len(words), 6) + (2 if ":" in term else 0), len(term))


def extract_requested_label(question: str) -> str | None:
    lowered = question.lower().strip()
    match = re.match(r"^(?:what|which)\s+([a-z0-9_-]+s)\b", lowered)
    if match:
        return match.group(1)
    match = re.match(r"^list\s+(?:the\s+)?([a-z0-9_-]+s)\b", lowered)
    if match:
        return match.group(1)
    return None


def lacks_structural_coverage(hits, *, requested_label: str) -> bool:
    top_hits = hits[:4]
    matching_sections = sum(
        1 for hit in top_hits if section_matches_requested_label(getattr(hit, "section_title", None), requested_label)
    )
    if matching_sections >= 1:
        return False
    specific_titles = sum(
        1
        for hit in top_hits
        if looks_like_specific_section_title(
            getattr(hit, "section_title", None),
            document_title=getattr(hit, "document_title", None),
        )
    )
    return specific_titles < 2


def normalize_label(value: str) -> str:
    cleaned = re.sub(r"[^a-z0-9 ]+", " ", value.lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if cleaned.endswith("s") and len(cleaned) > 4:
        cleaned = cleaned[:-1]
    return cleaned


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


def looks_like_specific_section_title(section_title: str | None, *, document_title: str | None = None) -> bool:
    if not section_title:
        return False
    cleaned = section_title.strip()
    if cleaned.isupper():
        return False
    if document_title and cleaned.lower() == document_title.strip().lower():
        return False
    normalized = normalize_label(cleaned)
    if normalized in GENERIC_SECTION_TITLES:
        return False
    words = cleaned.split()
    return len(words) >= 2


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


def is_precise_query_label(label: str | None) -> bool:
    return normalize_label(label or "") in PRECISE_QUERY_LABELS
