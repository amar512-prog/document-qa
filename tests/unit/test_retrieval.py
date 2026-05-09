from app.rag.retrieval import rerank_hits, should_answer_question
from app.rag.types import SearchHit


def test_should_answer_question_requires_good_scores() -> None:
    weak_hits = [
        SearchHit("c1", "doc-1", "Document 1", "doc-1.pdf", 0, 0.1, 0.1, "text", "text", "General", ["General"], 1),
        SearchHit("c2", "doc-1", "Document 1", "doc-1.pdf", 1, 0.08, 0.08, "text", "text", "General", ["General"], 1),
    ]
    strong_hits = [
        SearchHit("c1", "doc-1", "Document 1", "doc-1.pdf", 0, 0.8, 0.8, "text", "text", "General", ["General"], 1),
        SearchHit("c2", "doc-1", "Document 1", "doc-1.pdf", 1, 0.7, 0.7, "text", "text", "General", ["General"], 1),
    ]

    assert should_answer_question(weak_hits) is False
    assert should_answer_question(strong_hits) is True


def test_rerank_hits_penalizes_mismatched_taxonomy_sections_for_list_queries() -> None:
    hits = [
        SearchHit(
            "skills-chunk",
            "doc-1",
            "Candidate Resume",
            "resume.pdf",
            0,
            0.49,
            0.49,
            "Frameworks: Fast API, Django • Tools: Docker, Postman",
            "Frameworks: Fast API, Django • Tools: Docker, Postman",
            "SKILLS",
            ["Candidate Resume", "SKILLS"],
            1,
        ),
        SearchHit(
            "project-chunk",
            "doc-1",
            "Candidate Resume",
            "resume.pdf",
            1,
            0.47,
            0.47,
            "Built a pedestrian safety monitoring solution using computer vision.",
            "Built a pedestrian safety monitoring solution using computer vision.",
            "Traffic Analysis System",
            ["Candidate Resume", "Traffic Analysis System"],
            1,
        ),
    ]

    reranked = rerank_hits("What projects has this candidate worked on?", hits)

    assert reranked[0].chunk_id == "project-chunk"


def test_rerank_hits_treats_singular_skill_queries_as_structured_lookup() -> None:
    hits = [
        SearchHit(
            "skills-chunk",
            "doc-1",
            "Candidate Resume",
            "resume.pdf",
            0,
            0.50,
            0.50,
            "Programming Languages: Python, C++ • Frameworks: FastAPI, Django",
            "Programming Languages: Python, C++ • Frameworks: FastAPI, Django",
            "SKILLS",
            ["Candidate Resume", "SKILLS"],
            1,
        ),
        SearchHit(
            "experience-chunk",
            "doc-1",
            "Candidate Resume",
            "resume.pdf",
            1,
            0.50,
            0.50,
            "Worked on lead quality classification and A/B testing.",
            "Worked on lead quality classification and A/B testing.",
            "WORK EXPERIENCE",
            ["Candidate Resume", "WORK EXPERIENCE"],
            1,
        ),
    ]

    reranked = rerank_hits("What skill has this candidate?", hits)

    assert reranked[0].chunk_id == "skills-chunk"
