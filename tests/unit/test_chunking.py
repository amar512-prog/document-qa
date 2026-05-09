from app.rag.chunking import build_semantic_chunks
from app.rag.types import ParsedBlock, ParsedDocument


def test_semantic_chunking_keeps_headings_and_context() -> None:
    parsed = ParsedDocument(
        title="Backend Hiring Packet",
        blocks=[
            ParsedBlock(text="Must-have Skills", block_type="heading", page_number=1, heading_level=1),
            ParsedBlock(
                text="Python, FastAPI, PostgreSQL, Redis, Docker, REST APIs, and Celery/background jobs are mandatory.",
                block_type="paragraph",
                page_number=1,
            ),
            ParsedBlock(
                text="Candidates should demonstrate production ownership and asynchronous job handling.",
                block_type="paragraph",
                page_number=1,
            ),
        ],
    )

    chunks = build_semantic_chunks(parsed)

    assert len(chunks) == 1
    assert chunks[0].section_title == "Must-have Skills"
    assert "Section: Must-have Skills" in chunks[0].contextual_text
    assert "Document: Backend Hiring Packet" in chunks[0].contextual_text
    assert "Document: Backend Hiring Packet" not in chunks[0].raw_text
    assert "Python, FastAPI" in chunks[0].raw_text


def test_large_section_splits_with_overlap() -> None:
    paragraph = " ".join(f"production{i}" for i in range(260))
    parsed = ParsedDocument(
        title="Backend Hiring Packet",
        blocks=[
            ParsedBlock(text="Backend Depth", block_type="heading", page_number=1, heading_level=1),
            ParsedBlock(text=paragraph, block_type="paragraph", page_number=1),
        ],
    )

    chunks = build_semantic_chunks(parsed)

    assert len(chunks) >= 2
    assert chunks[0].raw_text != chunks[1].raw_text
    assert chunks[1].raw_text.startswith("production")


def test_semantic_chunking_flushes_at_anchor_paragraphs() -> None:
    parsed = ParsedDocument(
        title="Candidate Resume",
        blocks=[
            ParsedBlock(text="WORK EXPERIENCE", block_type="heading", page_number=1, heading_level=1),
            ParsedBlock(
                text="TechCompiler Data Systems - AI/ML Software Developer Jul 2024 - Sep 2024",
                block_type="paragraph",
                page_number=1,
            ),
            ParsedBlock(
                text="• Developed MedicosReport, an LLM-based medical report generation system from speech to medical report with 82% accuracy.",
                block_type="bullet",
                page_number=1,
            ),
            ParsedBlock(
                text="Nable IT Consultancy Services Private Limited - Software developer (Computer Vision) Jul 2023 - Jun 2024",
                block_type="paragraph",
                page_number=1,
            ),
            ParsedBlock(
                text="• Designed a Traffic Analysis System using computer vision for real-time pedestrians behavior detection and monitoring.",
                block_type="bullet",
                page_number=1,
            ),
        ],
    )

    chunks = build_semantic_chunks(parsed)

    assert len(chunks) == 2
    assert "TechCompiler Data Systems" in chunks[0].raw_text
    assert "MedicosReport" in chunks[0].raw_text
    assert "Nable IT Consultancy Services" not in chunks[0].raw_text
    assert "Nable IT Consultancy Services" in chunks[1].raw_text
    assert "Traffic Analysis System" in chunks[1].raw_text


def test_semantic_chunking_splits_when_bullet_topic_changes() -> None:
    parsed = ParsedDocument(
        title="Candidate Resume",
        blocks=[
            ParsedBlock(text="WORK EXPERIENCE", block_type="heading", page_number=1, heading_level=1),
            ParsedBlock(
                text="Nable IT Consultancy Services Private Limited - Software developer (Computer Vision) Jul 2023 - Jun 2024",
                block_type="paragraph",
                page_number=1,
            ),
            ParsedBlock(
                text="• Designed a Traffic Analysis System using computer vision for real-time pedestrians behavior detection and monitoring.",
                block_type="bullet",
                page_number=1,
            ),
            ParsedBlock(
                text="• Deployed the Traffic Analysis System across multiple locations.",
                block_type="bullet",
                page_number=1,
            ),
            ParsedBlock(
                text="• Led the development of a Campus Attendance System for realtime attendance tracking.",
                block_type="bullet",
                page_number=1,
            ),
            ParsedBlock(
                text="• Improved data processing efficiency through SQL triggers for online/offline synchronization.",
                block_type="bullet",
                page_number=1,
            ),
        ],
    )

    chunks = build_semantic_chunks(parsed)

    assert len(chunks) == 2
    assert "Traffic Analysis System" in chunks[0].raw_text
    assert "Campus Attendance System" not in chunks[0].raw_text
    assert "Campus Attendance System" in chunks[1].raw_text


def test_semantic_chunking_keeps_generic_system_references_with_same_topic() -> None:
    parsed = ParsedDocument(
        title="Project Notes",
        blocks=[
            ParsedBlock(text="PROJECT", block_type="heading", page_number=1, heading_level=1),
            ParsedBlock(text="Campus Attendance System:", block_type="heading", page_number=1, heading_level=2),
            ParsedBlock(
                text="• Designed and implemented a robust attendance system for realtime campus tracking.",
                block_type="bullet",
                page_number=1,
            ),
            ParsedBlock(
                text="• The system used edge devices and a central hub to synchronize attendance events.",
                block_type="bullet",
                page_number=1,
            ),
            ParsedBlock(
                text="• The platform provided role-based access for students, faculty, and administrators.",
                block_type="bullet",
                page_number=1,
            ),
        ],
    )

    chunks = build_semantic_chunks(parsed)

    assert len(chunks) == 1
    assert "attendance system" in chunks[0].raw_text.lower()
    assert "The system used edge devices" in chunks[0].raw_text
    assert "The platform provided role-based access" in chunks[0].raw_text
