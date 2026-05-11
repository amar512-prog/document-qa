from app.rag.grounding import (
    align_grounded_answer_to_query,
    build_extractive_fallback_answer,
    should_prefer_fallback_answer,
    verify_grounded_answer,
)
from app.rag.types import GroundedAnswer, SearchHit


def make_hit(chunk_id: str, raw_text: str) -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id,
        document_id="doc-1",
        document_title="Sample Document",
        document_filename="sample.pdf",
        chunk_index=0,
        score=0.9,
        semantic_score=0.9,
        raw_text=raw_text,
        contextual_text=raw_text,
        section_title="Policy",
        heading_path=["Policy"],
        page_number=1,
    )


def make_named_hit(
    chunk_id: str,
    *,
    document_title: str,
    section_title: str,
    raw_text: str,
    semantic_score: float,
    score: float | None = None,
) -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id,
        document_id=chunk_id.replace("chunk", "doc"),
        document_title=document_title,
        document_filename=f"{document_title.lower().replace(' ', '_')}.pdf",
        chunk_index=0,
        score=score if score is not None else semantic_score,
        semantic_score=semantic_score,
        raw_text=raw_text,
        contextual_text=raw_text,
        section_title=section_title,
        heading_path=[document_title, section_title],
        page_number=1,
    )


def test_grounding_accepts_supported_citations() -> None:
    hits = [make_hit("chunk-1", "Python and FastAPI are mandatory for this backend role.")]
    answer = verify_grounded_answer("Python and FastAPI are mandatory for this backend role. [[chunk-1]]", hits)

    assert answer.status == "answered"
    assert answer.cited_chunk_ids == ["chunk-1"]


def test_grounding_rejects_unknown_citations() -> None:
    hits = [make_hit("chunk-1", "Python and FastAPI are mandatory for this backend role.")]
    answer = verify_grounded_answer("The salary is 30 LPA. [[chunk-2]]", hits)

    assert answer.status == "no_answer"
    assert answer.cited_chunk_ids == []


def test_grounding_accepts_citation_aliases() -> None:
    hits = [make_hit("chunk-1", "Python and FastAPI are mandatory for this backend role.")]
    answer = verify_grounded_answer("Python and FastAPI are mandatory for this backend role. [[C1]]", hits)

    assert answer.status == "answered"
    assert answer.cited_chunk_ids == ["chunk-1"]


def test_grounding_strips_inline_alias_markers_from_answer_text() -> None:
    hits = [make_hit("chunk-1", "Python and FastAPI are mandatory for this backend role.")]
    raw_answer = (
        "Python and FastAPI are mandatory for this backend role (C1), and the requirement is explicit. [[C1]]"
    )

    answer = verify_grounded_answer(raw_answer, hits)

    assert answer.status == "answered"
    assert answer.answer == "Python and FastAPI are mandatory for this backend role, and the requirement is explicit."
    assert answer.cited_chunk_ids == ["chunk-1"]


def test_grounding_reads_answer_after_think_block() -> None:
    hits = [make_hit("chunk-1", "Python and FastAPI are mandatory for this backend role.")]
    raw_answer = "<think>I should cite the document.</think>\nPython and FastAPI are mandatory for this backend role. [[chunk-1]]"

    answer = verify_grounded_answer(raw_answer, hits)

    assert answer.status == "answered"
    assert answer.answer == "Python and FastAPI are mandatory for this backend role."


def test_grounding_can_salvage_answer_inside_think_block() -> None:
    hits = [make_hit("chunk-1", "Python and FastAPI are mandatory for this backend role.")]
    raw_answer = "<think>Python and FastAPI are mandatory for this backend role. [[chunk-1]]</think>"

    answer = verify_grounded_answer(raw_answer, hits)

    assert answer.status == "answered"
    assert answer.answer == "Python and FastAPI are mandatory for this backend role."


def test_extractive_fallback_recovers_from_malformed_local_output() -> None:
    hits = [
        make_hit(
            "chunk-1",
            "Python, FastAPI, PostgreSQL, Redis, Docker, REST APIs, and Celery/background jobs are mandatory.",
        )
    ]

    answer = build_extractive_fallback_answer("What are the must-have skills for this role?", hits)

    assert answer.status == "answered"
    assert "Python" in answer.answer
    assert answer.cited_chunk_ids == ["chunk-1"]
    assert answer.answer.startswith("The must-have skills are")


def test_extractive_fallback_uses_document_metadata_for_multi_document_queries() -> None:
    hits = [
        make_named_hit(
            "chunk-1",
            document_title="Backend Hiring Packet",
            section_title="Role Requirements",
            raw_text="Python, FastAPI, PostgreSQL, Redis, Docker, REST APIs, and Celery/background jobs are mandatory.",
            semantic_score=0.34,
            score=0.40,
        ),
        make_named_hit(
            "chunk-2",
            document_title="Candidate Profiles Packet",
            section_title="Senior Backend Candidate",
            raw_text="Built Python microservices with FastAPI, Celery, Redis, PostgreSQL, and Docker.",
            semantic_score=0.26,
            score=0.44,
        ),
    ]

    answer = build_extractive_fallback_answer("Which candidate has Redis experience?", hits)

    assert answer.status == "answered"
    assert answer.answer == "The matching profile built Python microservices with FastAPI, Celery, Redis, PostgreSQL, and Docker."
    assert answer.cited_chunk_ids == ["chunk-2"]


def test_extractive_fallback_formats_fragment_answers_to_match_query() -> None:
    hits = [
        make_named_hit(
            "chunk-7",
            document_title="Candidate Profiles Packet",
            section_title="Platform Candidate",
            raw_text="recent Python API work and no direct Celery ownership.",
            semantic_score=0.42,
            score=0.46,
        )
    ]

    answer = build_extractive_fallback_answer("Which profile has no direct Celery ownership?", hits)

    assert answer.status == "answered"
    assert answer.answer == "The matching profile has recent Python API work and no direct Celery ownership."
    assert answer.cited_chunk_ids == ["chunk-7"]


def test_extractive_fallback_formats_generic_list_sections() -> None:
    hits = [
        make_named_hit(
            "chunk-9",
            document_title="Candidate Resume",
            section_title="SKILLS",
            raw_text="Programming Languages: Python, C++ • Frameworks: Django, FastAPI • Tools: Docker, Postman",
            semantic_score=0.34,
            score=0.48,
        )
    ]

    answer = build_extractive_fallback_answer("What skills does this candidate have?", hits)

    assert answer.status == "answered"
    assert answer.answer.startswith("The document lists")
    assert "Programming Languages: Python, C++" in answer.answer
    assert answer.cited_chunk_ids == ["chunk-9"]


def test_extractive_fallback_handles_singular_skill_queries() -> None:
    hits = [
        make_named_hit(
            "chunk-9b",
            document_title="Candidate Resume",
            section_title="SKILLS",
            raw_text="Programming Languages: Python, C++ • Frameworks: Django, FastAPI • Tools: Docker, Postman",
            semantic_score=0.51,
            score=0.54,
        )
    ]

    answer = build_extractive_fallback_answer("What skill has this candidate?", hits)

    assert answer.status == "answered"
    assert answer.answer.startswith("The document lists these skills:")
    assert "Programming Languages: Python, C++" in answer.answer
    assert answer.cited_chunk_ids == ["chunk-9b"]


def test_extractive_fallback_extracts_matching_database_segment() -> None:
    hits = [
        make_named_hit(
            "chunk-db",
            document_title="Candidate Resume",
            section_title="SKILLS",
            raw_text=(
                "Programming Languages: Python, C++ • Frameworks & Libraries: Django, FastAPI "
                "• Databases: MySQL, PostgreSQL, PGVector • Tools & Automation: Docker, Postman"
            ),
            semantic_score=0.52,
            score=0.55,
        )
    ]

    answer = build_extractive_fallback_answer("What databases does the candidate mention?", hits)

    assert answer.status == "answered"
    assert answer.answer == "The document lists these databases: MySQL, PostgreSQL, PGVector."
    assert answer.cited_chunk_ids == ["chunk-db"]


def test_extractive_fallback_extracts_matching_tools_segment() -> None:
    hits = [
        make_named_hit(
            "chunk-tools",
            document_title="Candidate Resume",
            section_title="SKILLS",
            raw_text=(
                "Programming Languages: Python, C++ • Frameworks & Libraries: Django, FastAPI "
                "• Databases: MySQL, PostgreSQL, PGVector • Tools & Automation: Git, Docker, Postman"
            ),
            semantic_score=0.52,
            score=0.55,
        )
    ]

    answer = build_extractive_fallback_answer("What tools and automation technologies are listed?", hits)

    assert answer.status == "answered"
    assert answer.answer == "The document lists these tools: Git, Docker, Postman."
    assert answer.cited_chunk_ids == ["chunk-tools"]


def test_extractive_fallback_formats_role_queries_from_experience_header() -> None:
    hits = [
        make_named_hit(
            "chunk-role",
            document_title="Candidate Resume",
            section_title="WORK EXPERIENCE",
            raw_text=(
                "TechCompiler Data Systems - AI/ML Software Developer Jul 2024 - Sep 2024\n\n"
                "• Developed MedicosReport, an LLM-based medical report generation system."
            ),
            semantic_score=0.55,
            score=0.58,
        )
    ]

    answer = build_extractive_fallback_answer("What role did the candidate hold at TechCompiler Data Systems?", hits)

    assert answer.status == "answered"
    assert answer.answer == "At TechCompiler Data Systems, the candidate held the role of AI/ML Software Developer."
    assert answer.cited_chunk_ids == ["chunk-role"]


def test_extractive_fallback_formats_degree_queries_from_education_chunk() -> None:
    hits = [
        make_named_hit(
            "chunk-edu",
            document_title="Candidate Resume",
            section_title="EDUCATION",
            raw_text=(
                "Indian Institute of Technology, Delhi\n\n"
                "Master of Technology (M.Tech), Computer Science - 6.80 "
                "Bachelor of Technology (B.Tech), Computer Science - 6.00"
            ),
            semantic_score=0.61,
            score=0.64,
        )
    ]

    answer = build_extractive_fallback_answer("Which degrees did the candidate earn at IIT Delhi?", hits)

    assert answer.status == "answered"
    assert answer.answer == (
        "The candidate earned Master of Technology (M.Tech), Computer Science and "
        "Bachelor of Technology (B.Tech), Computer Science."
    )
    assert answer.cited_chunk_ids == ["chunk-edu"]


def test_extractive_fallback_can_list_topical_sections_for_broad_queries() -> None:
    hits = [
        make_named_hit(
            "chunk-10",
            document_title="Candidate Resume",
            section_title="Semantic Question Similarity System",
            raw_text="Built a retrieval and similarity-ranking pipeline for large question datasets.",
            semantic_score=0.52,
            score=0.52,
        ),
        make_named_hit(
            "chunk-11",
            document_title="Candidate Resume",
            section_title="Traffic Analysis System",
            raw_text="Designed and deployed a pedestrian safety monitoring solution using computer vision.",
            semantic_score=0.50,
            score=0.50,
        ),
    ]

    answer = build_extractive_fallback_answer("What projects has this candidate worked on?", hits)

    assert answer.status == "answered"
    assert answer.answer == "The document mentions these projects: Semantic Question Similarity System, Traffic Analysis System."
    assert answer.cited_chunk_ids == ["chunk-10", "chunk-11"]


def test_extractive_fallback_can_extract_projects_from_experience_style_narrative() -> None:
    hits = [
        make_named_hit(
            "chunk-18",
            document_title="Candidate Resume",
            section_title="API & Deployment:",
            raw_text=(
                "Designed a Traffic Analysis System using computer vision for real-time pedestrians behavior detection. "
                "Developed MedicosReport, an LLM-based medical report generation system from speech to medical report."
            ),
            semantic_score=0.49,
            score=0.54,
        )
    ]

    answer = build_extractive_fallback_answer("What project this candidate has in the experience?", hits)

    assert answer.status == "answered"
    assert answer.answer == "The document mentions these projects: Traffic Analysis System, MedicosReport."
    assert answer.cited_chunk_ids == ["chunk-18"]


def test_align_grounded_answer_rewrites_extractive_project_dump_to_project_list() -> None:
    hits = [
        make_named_hit(
            "chunk-19",
            document_title="Candidate Resume",
            section_title="API & Deployment:",
            raw_text=(
                "Designed a Traffic Analysis System using computer vision for real-time pedestrians behavior detection. "
                "Developed MedicosReport, an LLM-based medical report generation system from speech to medical report."
            ),
            semantic_score=0.49,
            score=0.54,
        )
    ]
    grounded = GroundedAnswer(
        answer=(
            "Designed a Traffic Analysis System using computer vision for real-time pedestrians behavior detection. "
            "Developed MedicosReport, an LLM-based medical report generation system from speech to medical report."
        ),
        cited_chunk_ids=["chunk-19"],
        status="answered",
    )

    answer = align_grounded_answer_to_query("What project this candidate has in the experience?", grounded, hits)

    assert answer.status == "answered"
    assert answer.answer == "The document mentions these projects: Traffic Analysis System, MedicosReport."
    assert answer.cited_chunk_ids == ["chunk-19"]


def test_prefer_fallback_when_taxonomy_question_matches_label_section_better() -> None:
    hits = [
        make_named_hit(
            "chunk-skills",
            document_title="Candidate Resume",
            section_title="SKILLS",
            raw_text="Programming Languages: Python, C++ • Frameworks: FastAPI, Django",
            semantic_score=0.51,
            score=0.55,
        ),
        make_named_hit(
            "chunk-project",
            document_title="Candidate Resume",
            section_title="Campus Attendance System",
            raw_text="Led the development of a Campus Attendance System for realtime attendance tracking.",
            semantic_score=0.49,
            score=0.52,
        ),
    ]
    grounded = GroundedAnswer(
        answer="The document mentions these skills: Campus Attendance System.",
        cited_chunk_ids=["chunk-project"],
        status="answered",
    )
    fallback = GroundedAnswer(
        answer="The document lists these skills: Programming Languages: Python, C++; Frameworks: FastAPI, Django.",
        cited_chunk_ids=["chunk-skills"],
        status="answered",
    )

    assert should_prefer_fallback_answer("What skill has this candidate?", grounded, fallback, hits) is True


def test_extractive_fallback_filters_non_artifact_names_from_broad_project_lists() -> None:
    hits = [
        make_named_hit(
            "chunk-12",
            document_title="Candidate Resume",
            section_title="Gate Entry Attendance System",
            raw_text="UNIVO Education Pvt Ltd and Ajayvision Education Private Limited are listed in work history.",
            semantic_score=0.52,
            score=0.52,
        ),
        make_named_hit(
            "chunk-13",
            document_title="Candidate Resume",
            section_title="Traffic Analysis System",
            raw_text="Designed and deployed a pedestrian safety monitoring solution.",
            semantic_score=0.50,
            score=0.50,
        ),
    ]

    answer = build_extractive_fallback_answer("What projects has this candidate worked on?", hits)

    assert answer.status == "answered"
    assert "UNIVO Education Pvt Ltd" not in answer.answer
    assert "Traffic Analysis System" in answer.answer


def test_extractive_fallback_prefers_specific_section_topics_over_taxonomy_lists() -> None:
    hits = [
        make_named_hit(
            "chunk-14",
            document_title="Candidate Resume",
            section_title="Gate Entry Attendance System",
            raw_text="Built a face-recognition attendance workflow for enterprise entry control.",
            semantic_score=0.53,
            score=0.53,
        ),
        make_named_hit(
            "chunk-15",
            document_title="Candidate Resume",
            section_title="Traffic Analysis System",
            raw_text="Designed a pedestrian safety monitoring solution using computer vision.",
            semantic_score=0.50,
            score=0.50,
        ),
        make_named_hit(
            "chunk-16",
            document_title="Candidate Resume",
            section_title="SKILLS",
            raw_text="Frameworks: Fast API, Django • Tools: Docker, Postman",
            semantic_score=0.49,
            score=0.51,
        ),
        make_named_hit(
            "chunk-17",
            document_title="Candidate Resume",
            section_title="WORK EXPERIENCE",
            raw_text="UNIVO Education Pvt Ltd and Ajayvision Education Private Limited are listed in work history.",
            semantic_score=0.46,
            score=0.49,
        ),
    ]

    answer = build_extractive_fallback_answer("What projects has this candidate worked on?", hits)

    assert answer.status == "answered"
    assert answer.answer == (
        "The document mentions these projects: Gate Entry Attendance System, Traffic Analysis System."
    )
    assert "Fast API" not in answer.answer
    assert "WORK EXPERIENCE" not in answer.answer
