from __future__ import annotations

import re

from app.core.config import get_settings
from app.rag.prompts import LLM_NO_ANSWER_TOKEN
from app.rag.types import GroundedAnswer, GroundedSentence, SearchHit


LINE_WITH_CITATIONS_RE = re.compile(r"^(?P<text>.+?)\s*\[\[(?P<ids>[^\]]+)\]\]\s*$")
THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.IGNORECASE | re.DOTALL)
WORD_RE = re.compile(r"[A-Za-z0-9]{4,}")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
INLINE_BRACKET_CITATION_RE = re.compile(r"\[\[\s*C\d+(?:\s*,\s*C\d+)*\s*\]\]", re.IGNORECASE)
INLINE_PAREN_ALIAS_RE = re.compile(r"\(\s*C\d+(?:\s*,\s*C\d+)*\s*\)", re.IGNORECASE)
LIST_SEGMENT_RE = re.compile(
    r"(?:^|[•\n])\s*(?P<label>[A-Za-z][A-Za-z0-9 &+/.-]{2,40}):\s*(?P<value>.*?)(?=(?:\s*[•\n]\s*[A-Za-z][A-Za-z0-9 &+/.-]{2,40}:)|$)",
    re.DOTALL,
)
DATE_RANGE_RE = re.compile(
    r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\s+\d{4}\s*-\s*(?:Present|Current|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\s+\d{4})\b",
    re.IGNORECASE,
)
DEGREE_ENTRY_RE = re.compile(
    r"((?:Bachelor|Master|Doctor)[^-]+?)(?=(?:\s*-\s*\d+(?:\.\d+)?)|\s+(?:Bachelor|Master|Doctor)\b|$)",
    re.IGNORECASE,
)
SKILLS_PREFIX_RE = re.compile(r"^(?:must-have|required|core)\s+skills?\s+", re.IGNORECASE)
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
ARTIFACT_NOUNS = {"system", "report", "platform", "pipeline", "service", "policy", "scorecard", "packet", "application", "model", "dashboard"}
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
STOPWORDS = {
    "that",
    "with",
    "from",
    "into",
    "this",
    "have",
    "will",
    "what",
    "when",
    "where",
    "which",
    "their",
    "about",
    "those",
    "these",
    "there",
    "document",
}


def verify_grounded_answer(raw_answer: str, evidence: list[SearchHit]) -> GroundedAnswer:
    settings = get_settings()
    answer_candidates = extract_answer_candidates(raw_answer)
    if not answer_candidates:
        return GroundedAnswer(answer=settings.answer_no_match_text, cited_chunk_ids=[], status="no_answer")

    for candidate in answer_candidates:
        parsed = parse_grounded_answer_candidate(candidate, evidence)
        if parsed.status == "answered":
            return parsed

    text = answer_candidates[0]
    if not text or text == LLM_NO_ANSWER_TOKEN:
        return GroundedAnswer(answer=settings.answer_no_match_text, cited_chunk_ids=[], status="no_answer")

    return GroundedAnswer(answer=settings.answer_no_match_text, cited_chunk_ids=[], status="no_answer")


def parse_grounded_answer_candidate(text: str, evidence: list[SearchHit]) -> GroundedAnswer:
    settings = get_settings()
    if not text or text == LLM_NO_ANSWER_TOKEN:
        return GroundedAnswer(answer=settings.answer_no_match_text, cited_chunk_ids=[], status="no_answer")

    evidence_map = {hit.chunk_id: hit for hit in evidence}
    citation_alias_map = build_citation_alias_map(evidence)
    valid_sentences: list[GroundedSentence] = []

    for raw_line in [line.strip() for line in text.splitlines() if line.strip()]:
        match = LINE_WITH_CITATIONS_RE.match(raw_line)
        if not match:
            continue
        sentence_text = strip_inline_citation_markers(match.group("text").strip())
        chunk_ids = [
            resolve_citation_id(chunk_id.strip(), evidence_map, citation_alias_map)
            for chunk_id in match.group("ids").split(",")
            if chunk_id.strip()
        ]
        if not sentence_text or not chunk_ids:
            continue
        if any(chunk_id is None or chunk_id not in evidence_map for chunk_id in chunk_ids):
            continue
        resolved_chunk_ids = [chunk_id for chunk_id in chunk_ids if chunk_id is not None]
        if not sentence_is_supported(sentence_text, [evidence_map[chunk_id].raw_text for chunk_id in resolved_chunk_ids]):
            continue
        valid_sentences.append(GroundedSentence(text=sentence_text, chunk_ids=resolved_chunk_ids))

    if not valid_sentences:
        return GroundedAnswer(answer=settings.answer_no_match_text, cited_chunk_ids=[], status="no_answer")

    unique_sentences = dedupe_grounded_sentences(valid_sentences)

    cited_chunk_ids = unique_preserving_order(
        chunk_id for sentence in unique_sentences for chunk_id in sentence.chunk_ids
    )
    answer_text = " ".join(sentence.text for sentence in unique_sentences)
    return GroundedAnswer(answer=answer_text, cited_chunk_ids=cited_chunk_ids, status="answered")


def build_citation_alias_map(evidence: list[SearchHit]) -> dict[str, str]:
    alias_map: dict[str, str] = {}
    for index, hit in enumerate(evidence, start=1):
        alias_map[f"c{index}"] = hit.chunk_id
    return alias_map


def resolve_citation_id(
    raw_id: str,
    evidence_map: dict[str, SearchHit],
    alias_map: dict[str, str],
) -> str | None:
    if raw_id in evidence_map:
        return raw_id
    return alias_map.get(raw_id.lower())


def strip_inline_citation_markers(text: str) -> str:
    cleaned = INLINE_BRACKET_CITATION_RE.sub("", text)
    cleaned = INLINE_PAREN_ALIAS_RE.sub("", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    return cleaned


def dedupe_grounded_sentences(sentences: list[GroundedSentence]) -> list[GroundedSentence]:
    seen: set[tuple[str, tuple[str, ...]]] = set()
    unique: list[GroundedSentence] = []
    for sentence in sentences:
        key = (sentence.text, tuple(sentence.chunk_ids))
        if key in seen:
            continue
        seen.add(key)
        unique.append(sentence)
    return unique


def build_extractive_fallback_answer(question: str, evidence: list[SearchHit]) -> GroundedAnswer:
    settings = get_settings()
    lowered_question = question.lower()
    requested_label = extract_requested_label(question)
    topic_list_answer = build_topic_list_answer(question, evidence)
    structured_answer = build_structured_answer_from_hits(question, evidence)
    if structured_answer is not None:
        return structured_answer
    if topic_list_answer is not None and requested_label and not is_taxonomy_like_label(requested_label):
        return topic_list_answer
    evidence_map = {hit.chunk_id: hit for hit in evidence}
    question_keywords = {
        word.lower() for word in WORD_RE.findall(question) if word.lower() not in STOPWORDS
    }
    if not question_keywords:
        return GroundedAnswer(answer=settings.answer_no_match_text, cited_chunk_ids=[], status="no_answer")

    candidates: list[tuple[float, int, GroundedSentence]] = []
    for hit in evidence:
        sentences = split_evidence_sentences(hit.raw_text)
        for position, sentence_text in enumerate(sentences):
            if looks_like_heading(sentence_text):
                continue
            sentence_keywords = {
                word.lower()
                for word in WORD_RE.findall(sentence_text)
                if word.lower() not in STOPWORDS
            }
            metadata_keywords = {
                word.lower()
                for word in WORD_RE.findall(
                    " ".join(
                        part
                        for part in [
                            hit.document_title or "",
                            hit.document_filename or "",
                            hit.section_title or "",
                            " ".join(hit.heading_path),
                        ]
                        if part
                    )
                )
                if word.lower() not in STOPWORDS
            }
            overlap = question_keywords & sentence_keywords
            metadata_overlap = question_keywords & metadata_keywords
            section_label_match = bool(
                requested_label
                and hit.section_title
                and section_matches_requested_label(hit.section_title, requested_label)
            )
            lowered_sentence = sentence_text.lower()
            overlap_count = len(overlap)
            if not overlap_count:
                if section_label_match and looks_like_listish_text(hit.raw_text):
                    overlap_count = 1
                elif (
                    hit.semantic_score >= settings.min_retrieval_score
                    and "mandatory" in lowered_sentence
                    and any(term in lowered_question for term in ["must-have", "required", "mandatory", "skills"])
                ):
                    overlap_count = 1
                elif metadata_overlap and looks_like_listish_text(hit.raw_text):
                    if (
                        requested_label
                        and wants_specific_instances(requested_label)
                        and is_taxonomy_section(hit.section_title)
                        and not section_matches_requested_label(hit.section_title or "", requested_label)
                    ):
                        continue
                    overlap_count = max(1, len(metadata_overlap))
                else:
                    continue

            bonus = 0.0
            if "must-have" in lowered_question and "must-have" in lowered_sentence:
                bonus += 2.0
            if "mandatory" in lowered_question or "required" in lowered_question:
                if "mandatory" in lowered_sentence or "required" in lowered_sentence:
                    bonus += 1.5
            if "best match" in lowered_question and "strongest match" in lowered_sentence:
                bonus += 1.0
            if "below" in lowered_question and "below" in lowered_sentence:
                bonus += 1.0
            if "," in sentence_text:
                bonus += 0.5
            if metadata_overlap:
                bonus += 0.75 * len(metadata_overlap)
            if section_label_match:
                bonus += 1.25
            bonus += 0.05 * len(sentence_keywords)
            if len(sentence_keywords) < 3:
                bonus -= 1.0
            if "good-to-have" in lowered_sentence or "helpful but not mandatory" in lowered_sentence:
                bonus -= 1.5

            score = overlap_count + hit.score + bonus
            candidates.append((score, -position, GroundedSentence(text=sentence_text, chunk_ids=[hit.chunk_id])))

    if not candidates:
        if topic_list_answer is not None and not (requested_label and is_taxonomy_like_label(requested_label)):
            return topic_list_answer
        return GroundedAnswer(answer=settings.answer_no_match_text, cited_chunk_ids=[], status="no_answer")

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    top_score = candidates[0][0]
    selected_sentences: list[GroundedSentence] = []
    seen_texts: set[str] = set()
    max_sentences = 1 if any(term in lowered_question for term in ["which candidate", "which profile", "who has", "who mentions"]) else 2
    for score, _, sentence in candidates:
        if score < max(1.0, top_score * 0.65):
            continue
        normalized_text = sentence.text.lower()
        if normalized_text in seen_texts:
            continue
        selected_sentences.append(sentence)
        seen_texts.add(normalized_text)
        if len(selected_sentences) == max_sentences:
            break

    topic_list_answer = build_topic_list_answer(question, evidence)
    if not selected_sentences:
        if topic_list_answer is not None:
            return topic_list_answer
        return GroundedAnswer(answer=settings.answer_no_match_text, cited_chunk_ids=[], status="no_answer")

    if topic_list_answer is not None and not (requested_label and is_taxonomy_like_label(requested_label)):
        first_hit = evidence_map.get(selected_sentences[0].chunk_ids[0])
        if first_hit is not None and not looks_like_listish_text(first_hit.raw_text) and len(topic_list_answer.cited_chunk_ids) >= 2:
            return topic_list_answer

    cited_chunk_ids = unique_preserving_order(
        chunk_id for sentence in selected_sentences for chunk_id in sentence.chunk_ids
    )
    evidence_map = {hit.chunk_id: hit for hit in evidence}
    answer_text = format_extractive_answer(question, selected_sentences, evidence_map)
    return GroundedAnswer(answer=answer_text, cited_chunk_ids=cited_chunk_ids, status="answered")


def format_extractive_answer(
    question: str,
    selected_sentences: list[GroundedSentence],
    evidence_map: dict[str, SearchHit],
) -> str:
    lowered_question = question.lower()
    formatted_sentences: list[str] = []
    seen_outputs: set[str] = set()
    for sentence in selected_sentences:
        primary_hit = evidence_map.get(sentence.chunk_ids[0])
        formatted = format_sentence_for_question(lowered_question, sentence.text, primary_hit)
        if not formatted:
            continue
        key = formatted.lower()
        if key in seen_outputs:
            continue
        seen_outputs.add(key)
        formatted_sentences.append(formatted)

    if not formatted_sentences:
        return ""
    if len(formatted_sentences) == 1:
        return formatted_sentences[0]
    return " ".join(formatted_sentences)


def format_sentence_for_question(question: str, sentence_text: str, hit: SearchHit | None) -> str:
    cleaned = cleanup_extractive_sentence(sentence_text)
    if not cleaned:
        return ""
    role_answer = format_role_answer(question, hit, cleaned)
    if role_answer:
        return ensure_sentence(role_answer)

    degree_answer = format_degree_answer(question, hit, cleaned)
    if degree_answer:
        return ensure_sentence(degree_answer)

    requested_label = extract_requested_label(question)

    list_answer = format_list_answer_for_query(question, hit, cleaned)
    if list_answer:
        return ensure_sentence(list_answer)

    if is_skills_question(question):
        skill_list = extract_skill_list(cleaned)
        if skill_list:
            return ensure_sentence(f"The must-have skills are {skill_list}")
        if looks_like_listish_text(cleaned):
            return ensure_sentence(format_requested_label_list_answer(requested_label, cleaned))
        return ensure_sentence(cleaned)

    if is_entity_lookup_question(question):
        return ensure_sentence(format_entity_lookup_answer(cleaned, hit))

    if question.startswith("what happens if") or question.startswith("if "):
        return ensure_sentence(cleaned[0].upper() + cleaned[1:] if cleaned else cleaned)

    return ensure_sentence(cleaned)


def cleanup_extractive_sentence(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    cleaned = SKILLS_PREFIX_RE.sub("", cleaned)
    cleaned = re.sub(r"^(?:strengths|risks)\s*:\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.strip(" -:;,.")
    return cleaned


def is_skills_question(question: str) -> bool:
    normalized_label = normalize_label(extract_requested_label(question) or "")
    if normalized_label in {"skill", "capability", "technology", "tool"}:
        return True
    return any(term in question for term in ["must-have skills", "required skills", "mandatory skills"])


def is_list_question(question: str) -> bool:
    lowered = question.lower()
    return any(
        term in lowered
        for term in [
            "list ",
            "what are ",
            "which are ",
            "what is listed",
            "summarize ",
        ]
    ) or (extract_requested_label(lowered) is not None and bool(re.match(r"^(?:what|which)\b", lowered)))


def is_entity_lookup_question(question: str) -> bool:
    return any(term in question for term in ["which candidate", "which profile", "who has", "who mentions"])


def is_role_question(question: str) -> bool:
    lowered = question.lower()
    return any(term in lowered for term in ["what role", "which role", "what title", "which title", "what position", "which position"])


def is_degree_question(question: str) -> bool:
    lowered = question.lower()
    return any(term in lowered for term in [" degree", " degrees", " qualification", " education"]) or lowered.startswith("which degrees")


def extract_skill_list(text: str) -> str | None:
    match = re.match(r"(?P<skills>.+?)\s+(?:are|is)\s+(?:mandatory|required)\.?$", text, flags=re.IGNORECASE)
    if not match:
        return None
    return match.group("skills").strip(" ,.")


def format_entity_lookup_answer(text: str, hit: SearchHit | None) -> str:
    cleaned = text.strip()
    if not cleaned:
        return ""
    if re.match(r"^[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3}\s+(?:is|has|built|led|matches)\b", cleaned):
        return cleaned

    sentence_body = lowercase_leading_word(cleaned)
    lowered = sentence_body.lower()
    if lowered.startswith(("recent ", "strong ", "limited ", "good ", "deep ", "direct ")):
        return f"The matching profile has {sentence_body}"
    if lowered.startswith(("built ", "led ", "owned ", "managed ", "designed ", "implemented ")):
        return f"The matching profile {sentence_body}"
    if hit and hit.section_title:
        section = cleanup_extractive_sentence(hit.section_title)
        if section and len(section.split()) <= 14 and not looks_like_heading(section):
            return f"In {section}, the profile mentions {sentence_body}"
    return f"The matching profile mentions {sentence_body}"


def build_structured_answer_from_hits(question: str, evidence: list[SearchHit]) -> GroundedAnswer | None:
    for hit in evidence:
        aligned_answer = build_structured_answer_from_hit(question, hit)
        if not aligned_answer:
            continue
        return GroundedAnswer(answer=ensure_sentence(aligned_answer), cited_chunk_ids=[hit.chunk_id], status="answered")
    return None


def build_structured_answer_from_hit(question: str, hit: SearchHit) -> str | None:
    cleaned = cleanup_extractive_sentence(hit.raw_text)
    role_answer = format_role_answer(question, hit, cleaned)
    if role_answer:
        return role_answer

    degree_answer = format_degree_answer(question, hit, cleaned)
    if degree_answer:
        return degree_answer

    requested_label = extract_requested_label(question)
    if requested_label and is_taxonomy_like_label(requested_label):
        return format_list_answer_for_query(question, hit, cleaned)
    return None


def format_role_answer(question: str, hit: SearchHit | None, cleaned_text: str) -> str | None:
    if not is_role_question(question):
        return None
    source_text = hit.raw_text if hit else cleaned_text
    header = extract_role_header(source_text)
    if header is None:
        return None
    company, role = header
    return f"At {company}, the candidate held the role of {role}"


def extract_role_header(text: str) -> tuple[str, str] | None:
    for line in [re.sub(r"\s+", " ", line).strip(" •") for line in text.splitlines() if line.strip()]:
        date_match = DATE_RANGE_RE.search(line)
        if date_match is None or " - " not in line:
            continue
        prefix = line[: date_match.start()].strip(" -")
        if " - " not in prefix:
            continue
        company, role = prefix.rsplit(" - ", 1)
        company = company.strip()
        role = role.strip(" -")
        if company and role:
            return company, role
    return None


def format_degree_answer(question: str, hit: SearchHit | None, cleaned_text: str) -> str | None:
    if not is_degree_question(question):
        return None
    source_text = hit.raw_text if hit else cleaned_text
    degrees = extract_degree_phrases(source_text)
    if not degrees:
        return None
    return f"The candidate earned {join_human_list(degrees)}"


def extract_degree_phrases(text: str) -> list[str]:
    degrees: list[str] = []
    for match in DEGREE_ENTRY_RE.findall(text):
        cleaned = cleanup_extractive_sentence(re.sub(r"\s+", " ", match))
        if cleaned and cleaned not in degrees:
            degrees.append(cleaned)
    return degrees


def format_list_answer_for_query(question: str, hit: SearchHit | None, cleaned_text: str) -> str | None:
    if not is_list_question(question):
        return None

    requested_label = extract_requested_label(question)
    source_text = hit.raw_text if hit else cleaned_text
    segments = extract_labeled_segments(source_text)
    if not segments:
        if requested_label and is_taxonomy_like_label(requested_label):
            return None
        if looks_like_listish_text(cleaned_text):
            return format_requested_label_list_answer(requested_label, cleaned_text)
        return None

    matched_segments = select_matching_segments(question, segments)
    if not matched_segments and requested_label and normalize_label(requested_label) == "skill":
        matched_segments = segments

    if not matched_segments:
        return None

    label = pluralize_label(requested_label)
    if len(matched_segments) == 1:
        matched_label = matched_segments[0][0]
        question_overlap = extract_query_keywords(question) & extract_query_keywords(matched_label)
        if not requested_label or (
            not section_matches_requested_label(matched_label, requested_label)
            and not question_overlap
        ):
            label = pluralize_label(matched_label)
    if len(matched_segments) == 1:
        return f"The document lists these {label}: {matched_segments[0][1]}"
    segment_text = "; ".join(f"{segment_label}: {value}" for segment_label, value in matched_segments)
    return f"The document lists these {label}: {segment_text}"


def extract_labeled_segments(text: str) -> list[tuple[str, str]]:
    segments: list[tuple[str, str]] = []
    for match in LIST_SEGMENT_RE.finditer(text):
        label = cleanup_extractive_sentence(match.group("label"))
        value = cleanup_extractive_sentence(match.group("value"))
        if label and value:
            segments.append((label, value))
    return segments


def select_matching_segments(question: str, segments: list[tuple[str, str]]) -> list[tuple[str, str]]:
    requested_label = extract_requested_label(question)
    question_keywords = extract_query_keywords(question)
    selected: list[tuple[int, tuple[str, str]]] = []

    for segment in segments:
        label, value = segment
        label_keywords = extract_query_keywords(label)
        overlap = len(question_keywords & label_keywords)
        if requested_label and section_matches_requested_label(label, requested_label):
            overlap += 2
        if overlap <= 0:
            continue
        selected.append((overlap, segment))

    selected.sort(key=lambda item: (item[0], len(item[1][0])), reverse=True)
    ordered: list[tuple[str, str]] = []
    seen: set[str] = set()
    for _, segment in selected:
        key = segment[0].lower()
        if key in seen:
            continue
        seen.add(key)
        ordered.append(segment)
    return ordered


def extract_query_keywords(text: str) -> set[str]:
    return {
        normalize_label(word)
        for word in WORD_RE.findall(text)
        if normalize_label(word)
        and normalize_label(word) not in STOPWORDS
        and normalize_label(word) not in QUESTION_FILLER_TOKENS
    }


def join_human_list(items: list[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return f"{', '.join(items[:-1])}, and {items[-1]}"


def ensure_sentence(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return ""
    cleaned = cleaned[0].upper() + cleaned[1:]
    if cleaned[-1] not in ".!?":
        cleaned = f"{cleaned}."
    return cleaned


def lowercase_leading_word(text: str) -> str:
    if not text:
        return text
    return text[0].lower() + text[1:]


def format_generic_list_answer(text: str) -> str:
    flattened = re.sub(r"\s+", " ", text.replace("•", "; ")).strip()
    flattened = re.sub(r"\s*;\s*", "; ", flattened)
    flattened = flattened.strip(" ;")
    if flattened.count(":") >= 2:
        return f"The document lists {flattened}"
    return f"The document highlights {flattened}"


def format_requested_label_list_answer(requested_label: str | None, text: str) -> str:
    flattened = re.sub(r"\s+", " ", text.replace("•", "; ")).strip()
    flattened = re.sub(r"\s*;\s*", "; ", flattened)
    flattened = flattened.strip(" ;")
    if not requested_label:
        return format_generic_list_answer(flattened)

    label = pluralize_label(requested_label)
    if flattened.count(":") >= 1:
        return f"The document lists these {label}: {flattened}"
    return f"The document mentions these {label}: {flattened}"


def looks_like_listish_text(text: str) -> bool:
    return text.count(":") >= 2 or "•" in text or text.count(";") >= 2


def build_topic_list_answer(question: str, evidence: list[SearchHit]) -> GroundedAnswer | None:
    if not is_list_question(question.lower()):
        return None

    requested_label = extract_requested_label(question)
    topical_items = extract_topical_items(evidence, requested_label=requested_label)
    if not topical_items:
        return None

    prefix = f"The document mentions these {pluralize_label(requested_label)}" if requested_label else "The document mentions"
    cited_chunk_ids = unique_preserving_order(chunk_id for _, chunk_id in topical_items[:4])
    answer_text = ensure_sentence(f"{prefix}: {', '.join(item for item, _ in topical_items[:4])}")
    return GroundedAnswer(answer=answer_text, cited_chunk_ids=cited_chunk_ids, status="answered")


def extract_topical_items(
    evidence: list[SearchHit],
    *,
    requested_label: str | None = None,
) -> list[tuple[str, str]]:
    structural_items: list[tuple[int, int, int, str, str]] = []
    supplemental_items: list[tuple[int, int, int, str, str]] = []
    for rank, hit in enumerate(evidence):
        if hit.section_title:
            candidate = cleanup_extractive_sentence(hit.section_title)
            if looks_like_topical_item(candidate, hit, requested_label=requested_label, source="section"):
                structural_items.append(
                    (-topic_specificity_score(candidate), rank, 0, candidate, hit.chunk_id)
                )
        for match in re.findall(r"\b[A-Z][A-Za-z0-9+/.-]+(?:\s+[A-Z][A-Za-z0-9+/.-]+){1,5}\b", hit.raw_text):
            candidate = cleanup_extractive_sentence(match)
            if (
                looks_like_named_artifact(candidate)
                and looks_like_topical_item(candidate, hit, requested_label=requested_label, source="raw")
            ):
                supplemental_items.append(
                    (-topic_specificity_score(candidate), rank, 1, candidate, hit.chunk_id)
                )
        for match in re.findall(
            r"\b([A-Z][A-Za-z0-9]+(?:[A-Z][A-Za-z0-9]+)+)\b(?=,\s+(?:an?|the)\s+[^.]{0,120}\b(?:system|platform|service|pipeline|api|dashboard|application|model|report)\b)",
            hit.raw_text,
        ):
            candidate = cleanup_extractive_sentence(match)
            if (
                looks_like_named_artifact(candidate)
                and looks_like_topical_item(candidate, hit, requested_label=requested_label, source="raw")
            ):
                supplemental_items.append(
                    (-topic_specificity_score(candidate), rank, 1, candidate, hit.chunk_id)
                )

    items = structural_items if len(structural_items) >= 2 else structural_items + supplemental_items

    seen: set[str] = set()
    ordered: list[tuple[str, str]] = []
    items.sort()
    for _, _, _, item, chunk_id in items:
        key = item.lower()
        if key in seen:
            continue
        seen.add(key)
        ordered.append((item, chunk_id))
    return ordered


def looks_like_topical_item(
    text: str,
    hit: SearchHit,
    *,
    requested_label: str | None = None,
    source: str,
) -> bool:
    if not text:
        return False
    if requested_label and wants_specific_instances(requested_label) and looks_like_named_artifact(text):
        return True
    lowered = text.lower()
    if lowered == (hit.document_title or "").strip().lower():
        return False
    if len(text.split()) < 2:
        return False
    if text.isupper():
        return False
    if source == "section":
        if requested_label and section_matches_requested_label(text, requested_label):
            return True
        if requested_label and wants_specific_instances(requested_label):
            return looks_like_specific_topic_heading(text)
        return not is_generic_section_title(text)
    if requested_label and wants_specific_instances(requested_label) and is_taxonomy_section(hit.section_title):
        return False
    return True


def looks_like_named_artifact(text: str) -> bool:
    words = [word.lower() for word in text.split()]
    if len(words) > 1 and any(word in ARTIFACT_NOUNS for word in words):
        return True
    return len(words) == 1 and bool(re.search(r"[a-z][A-Z]", text))


def topic_specificity_score(text: str) -> int:
    words = text.split()
    score = min(len(words), 6)
    if looks_like_named_artifact(text):
        score += 3
    if ":" in text or "&" in text:
        score += 1
    return score


def sentence_is_supported(sentence: str, evidence_texts: list[str]) -> bool:
    merged_evidence = " ".join(evidence_texts).lower()
    keywords = [word.lower() for word in WORD_RE.findall(sentence) if word.lower() not in STOPWORDS]
    if not keywords:
        return True
    overlap = [word for word in keywords if word in merged_evidence]
    return bool(overlap)


def unique_preserving_order(values) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return ordered


def split_evidence_sentences(text: str) -> list[str]:
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return []

    merged_lines: list[str] = []
    buffer = lines[0]
    for line in lines[1:]:
        if should_merge_evidence_line(buffer, line):
            buffer = f"{buffer} {line}".strip()
        else:
            merged_lines.append(buffer)
            buffer = line
    merged_lines.append(buffer)

    parts: list[str] = []
    for line in merged_lines:
        pieces = [piece.strip() for piece in SENTENCE_SPLIT_RE.split(line) if piece.strip()]
        parts.extend(pieces or [line])
    return parts


def looks_like_heading(text: str) -> bool:
    words = WORD_RE.findall(text)
    return len(words) <= 4 and not re.search(r"[.!?:,]", text)


def looks_like_metadata_line(text: str) -> bool:
    return bool(re.match(r"^[A-Za-z][A-Za-z /-]{0,40}:\s+\S", text))


def should_merge_evidence_line(current: str, next_line: str) -> bool:
    if looks_like_heading(current):
        return True
    if extract_role_header(current) is not None:
        return False
    if looks_like_metadata_line(current):
        return False
    if re.search(r"[.!?]$", current):
        return False
    return True


def extract_answer_candidates(raw_answer: str) -> list[str]:
    base = raw_answer.strip()
    if not base:
        return []

    candidates: list[str] = []

    def add_candidate(value: str) -> None:
        cleaned = value.strip()
        if cleaned and cleaned not in candidates:
            candidates.append(cleaned)

    add_candidate(base)

    after_think = re.split(r"</think>", base, flags=re.IGNORECASE)
    if len(after_think) > 1:
        add_candidate(after_think[-1])

    for think_match in THINK_BLOCK_RE.findall(base):
        add_candidate(think_match)

    without_think_blocks = THINK_BLOCK_RE.sub("", base)
    add_candidate(without_think_blocks)

    return candidates


def normalize_label(value: str) -> str:
    cleaned = re.sub(r"[^a-z0-9 ]+", " ", value.lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if cleaned.endswith("ies") and len(cleaned) > 4:
        cleaned = f"{cleaned[:-3]}y"
    elif cleaned.endswith("s") and not cleaned.endswith("ss") and len(cleaned) > 4:
        cleaned = cleaned[:-1]
    return cleaned


def pluralize_label(value: str | None) -> str:
    normalized = normalize_label(value or "")
    if not normalized:
        return "items"
    if normalized.endswith("y") and len(normalized) > 2:
        return f"{normalized[:-1]}ies"
    if normalized.endswith("s"):
        return normalized
    return f"{normalized}s"


def section_matches_requested_label(section_title: str, requested_label: str) -> bool:
    normalized_section = normalize_label(section_title)
    normalized_label = normalize_label(requested_label)
    if not normalized_section or not normalized_label:
        return False
    if normalized_section == normalized_label:
        return True
    return normalized_label in normalized_section.split()


def is_generic_section_title(section_title: str) -> bool:
    normalized = normalize_label(section_title)
    return normalized in GENERIC_SECTION_TITLES


def is_taxonomy_section(section_title: str | None) -> bool:
    if not section_title:
        return False
    cleaned = section_title.strip()
    return cleaned.isupper() or is_generic_section_title(cleaned)


def looks_like_specific_topic_heading(section_title: str) -> bool:
    cleaned = section_title.strip()
    if cleaned.isupper():
        return False
    if "&" in cleaned and not looks_like_named_artifact(cleaned):
        return False
    words = cleaned.split()
    if len(words) < 2:
        return False
    if is_generic_section_title(cleaned):
        return False
    return looks_like_named_artifact(cleaned) or len(words) >= 3


def wants_specific_instances(requested_label: str) -> bool:
    normalized = normalize_label(requested_label)
    return normalized not in {
        "",
        "area",
        "chapter",
        "document",
        "heading",
        "point",
        "section",
        "step",
        "theme",
        "topic",
    }


def is_taxonomy_like_label(value: str) -> bool:
    return normalize_label(value) in {
        "capability",
        "cloud",
        "database",
        "degree",
        "education",
        "experience",
        "framework",
        "language",
        "library",
        "position",
        "qualification",
        "requirement",
        "role",
        "responsibility",
        "skill",
        "specialization",
        "technology",
        "title",
        "tool",
    }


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


def align_grounded_answer_to_query(question: str, grounded_answer: GroundedAnswer, evidence: list[SearchHit]) -> GroundedAnswer:
    if grounded_answer.status != "answered":
        return grounded_answer

    requested_label = extract_requested_label(question)
    if is_list_question(question.lower()) and requested_label and not is_taxonomy_like_label(requested_label):
        topic_list_answer = build_topic_list_answer(question, evidence)
        if topic_list_answer is not None:
            return topic_list_answer

    if not grounded_answer.cited_chunk_ids:
        return grounded_answer

    evidence_map = {hit.chunk_id: hit for hit in evidence}
    primary_hit = evidence_map.get(grounded_answer.cited_chunk_ids[0])
    if primary_hit is None:
        return grounded_answer

    formatted = format_sentence_for_question(question.lower(), grounded_answer.answer, primary_hit)
    if not formatted or formatted == ensure_sentence(grounded_answer.answer):
        return grounded_answer

    return GroundedAnswer(
        answer=formatted,
        cited_chunk_ids=grounded_answer.cited_chunk_ids,
        status="answered",
    )


def should_prefer_fallback_answer(
    question: str,
    grounded_answer: GroundedAnswer,
    fallback_answer: GroundedAnswer,
    evidence: list[SearchHit],
) -> bool:
    if grounded_answer.status != "answered" or fallback_answer.status != "answered":
        return False

    requested_label = extract_requested_label(question)
    if looks_query_aligned(question, fallback_answer.answer) and not looks_query_aligned(question, grounded_answer.answer):
        return True

    if not requested_label or not is_taxonomy_like_label(requested_label):
        return False

    evidence_map = {hit.chunk_id: hit for hit in evidence}
    grounded_matches = answer_matches_requested_section(grounded_answer.cited_chunk_ids, requested_label, evidence_map)
    fallback_matches = answer_matches_requested_section(fallback_answer.cited_chunk_ids, requested_label, evidence_map)
    return fallback_matches and not grounded_matches


def answer_matches_requested_section(
    cited_chunk_ids: list[str],
    requested_label: str,
    evidence_map: dict[str, SearchHit],
) -> bool:
    for chunk_id in cited_chunk_ids:
        hit = evidence_map.get(chunk_id)
        if hit and hit.section_title and section_matches_requested_label(hit.section_title, requested_label):
            return True
    return False


def looks_query_aligned(question: str, answer: str) -> bool:
    lowered_answer = answer.lower()
    if is_role_question(question):
        return "held the role of" in lowered_answer or "held the title of" in lowered_answer
    if is_degree_question(question):
        return lowered_answer.startswith("the candidate earned ")
    requested_label = extract_requested_label(question)
    if requested_label and is_taxonomy_like_label(requested_label):
        return lowered_answer.startswith("the document lists these ") or lowered_answer.startswith("the document mentions these ")
    return False
