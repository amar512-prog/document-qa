from types import SimpleNamespace

from app.rag.document_profile import build_document_profile
from app.rag.query_expansion import build_conservative_expansion, infer_query_mode, should_run_hyde
from app.rag.types import SearchHit
from app.rag.types import ChunkDraft, ParsedBlock, ParsedDocument


def test_build_document_profile_extracts_summary_and_sections() -> None:
    parsed_document = ParsedDocument(
        title="Candidate Resume",
        blocks=[
            ParsedBlock(text="SKILLS", block_type="heading", heading_level=1),
            ParsedBlock(text="Programming Languages: Python, C++", block_type="bullet"),
            ParsedBlock(text="Frameworks: Django, FastAPI", block_type="bullet"),
            ParsedBlock(text="MedicosReport:", block_type="heading", heading_level=1),
            ParsedBlock(text="Built an AI-powered medical reporting system.", block_type="paragraph"),
            ParsedBlock(text="Traffic Analysis System:", block_type="heading", heading_level=1),
            ParsedBlock(text="Designed a pedestrian safety monitoring solution.", block_type="paragraph"),
        ],
    )
    chunks = [
        ChunkDraft(
            chunk_index=0,
            raw_text="Programming Languages: Python, C++\nFrameworks: Django, FastAPI",
            contextual_text="Document: Candidate Resume | Section: SKILLS\n\nProgramming Languages: Python, C++\nFrameworks: Django, FastAPI",
            section_title="SKILLS",
            heading_path=["Candidate Resume", "SKILLS"],
            page_number=1,
        ),
        ChunkDraft(
            chunk_index=1,
            raw_text="Built an AI-powered medical reporting system.",
            contextual_text="Document: Candidate Resume | Section: MedicosReport\n\nBuilt an AI-powered medical reporting system.",
            section_title="MedicosReport",
            heading_path=["Candidate Resume", "MedicosReport"],
            page_number=1,
        ),
    ]

    profile = build_document_profile(parsed_document, chunks)

    assert "Candidate Resume" in profile.summary_text
    assert "MedicosReport" in profile.summary_text
    assert "Traffic Analysis System" in profile.summary_text
    assert "Programming Languages" in profile.keyphrases
    assert "FastAPI" in profile.keyphrases or "Django" in profile.keyphrases or "Django" in profile.entities
    assert "SKILLS" in profile.section_titles


def test_conservative_expansion_uses_document_map_generically() -> None:
    document = SimpleNamespace(
        summary_text="Candidate Resume Key sections: MedicosReport, Traffic Analysis System, SKILLS. Key topics: Python, FastAPI, computer vision.",
        keyphrases=["Programming Languages", "FastAPI", "computer vision", "medical reporting"],
        entities=["MedicosReport", "Traffic Analysis System"],
        section_titles=["SKILLS", "MedicosReport", "Traffic Analysis System"],
    )

    expansion = build_conservative_expansion("What projects has this candidate worked on?", [document])

    assert expansion is not None
    assert "Document map:" in expansion
    assert "MedicosReport" in expansion
    assert "Traffic Analysis System" in expansion


def test_conservative_expansion_stays_narrow_for_precise_taxonomy_query() -> None:
    document = SimpleNamespace(
        summary_text="Candidate Resume Key sections: MedicosReport, Traffic Analysis System, SKILLS. Key topics: Python, Databases, computer vision.",
        keyphrases=["Programming Languages", "Databases", "Tools & Automation", "computer vision"],
        entities=["MedicosReport", "Traffic Analysis System"],
        section_titles=["SKILLS", "MedicosReport", "Traffic Analysis System"],
    )

    expansion = build_conservative_expansion("What databases does the candidate mention?", [document])

    assert expansion is not None
    assert "Relevant topics: Databases" in expansion
    assert "Traffic Analysis System" not in expansion
    assert "Document map:" not in expansion


def test_conservative_expansion_stays_narrow_for_precise_role_query() -> None:
    document = SimpleNamespace(
        summary_text="Candidate Resume Key sections: MedicosReport, Traffic Analysis System, SKILLS. Key topics: Python, Databases, computer vision.",
        keyphrases=["Programming Languages", "Databases", "Tools & Automation", "computer vision"],
        entities=["TechCompiler Data Systems", "Traffic Analysis System"],
        section_titles=["SKILLS", "MedicosReport", "Traffic Analysis System"],
    )

    expansion = build_conservative_expansion("What role did the candidate hold at TechCompiler Data Systems?", [document])

    assert expansion is not None
    assert "Relevant entities: TechCompiler Data Systems" in expansion
    assert "Document map:" not in expansion


def test_infer_query_mode_detects_list_and_summary() -> None:
    assert infer_query_mode("List the main technologies used in this document.") == "list"
    assert infer_query_mode("Summarize the main points from this proposal.") == "summary"


def test_should_run_hyde_when_list_query_lacks_structural_coverage() -> None:
    hits = [
        SearchHit(
            "chunk-1",
            "doc-1",
            "Candidate Resume",
            "resume.pdf",
            0,
            0.70,
            0.70,
            "Built a gate entry system for attendance automation.",
            "Built a gate entry system for attendance automation.",
            "Gate Entry Attendance System",
            ["Candidate Resume", "Gate Entry Attendance System"],
            1,
        ),
        SearchHit(
            "chunk-2",
            "doc-1",
            "Candidate Resume",
            "resume.pdf",
            1,
            0.65,
            0.65,
            "Frameworks: Fast API, Django • Tools: Docker, Postman",
            "Frameworks: Fast API, Django • Tools: Docker, Postman",
            "SKILLS",
            ["Candidate Resume", "SKILLS"],
            1,
        ),
        SearchHit(
            "chunk-3",
            "doc-1",
            "Candidate Resume",
            "resume.pdf",
            2,
            0.64,
            0.64,
            "Work history with multiple employers.",
            "Work history with multiple employers.",
            "WORK EXPERIENCE",
            ["Candidate Resume", "WORK EXPERIENCE"],
            1,
        ),
    ]

    assert should_run_hyde("What projects has this candidate worked on?", hits) is True


def test_should_not_run_hyde_when_matching_list_section_already_exists() -> None:
    hits = [
        SearchHit(
            "chunk-4",
            "doc-1",
            "Candidate Resume",
            "resume.pdf",
            0,
            0.66,
            0.66,
            "Programming Languages: Python, C++ • Frameworks: Django, FastAPI",
            "Programming Languages: Python, C++ • Frameworks: Django, FastAPI",
            "SKILLS",
            ["Candidate Resume", "SKILLS"],
            1,
        )
    ]

    assert should_run_hyde("What skills does this candidate have?", hits) is False
