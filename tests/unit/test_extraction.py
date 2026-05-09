from app.rag.extraction import classify_text_block, merge_pdf_blocks
from app.rag.types import ParsedBlock


def test_single_word_titlecase_line_is_not_heading() -> None:
    block_type, heading_level = classify_text_block("Manesar.")

    assert block_type == "paragraph"
    assert heading_level is None


def test_merge_pdf_blocks_keeps_wrapped_bullet_as_one_semantic_block() -> None:
    blocks = [
        ParsedBlock(
            text="• Designed a Traffic Analysis System using computer vision for real-time pedestrians behavior detection and monitoring",
            block_type="bullet",
            page_number=1,
            heading_level=None,
        ),
        ParsedBlock(
            text="(using zebra crossing, cellphone usage, hand in pocket while crossing the road and look left, right before crossing the road).",
            block_type="paragraph",
            page_number=1,
            heading_level=None,
        ),
        ParsedBlock(
            text="Nable IT Consultancy Services Private Limited - Software developer (Computer Vision) Jul 2023 - Jun 2024",
            block_type="paragraph",
            page_number=1,
            heading_level=None,
        ),
    ]

    merged = merge_pdf_blocks(blocks)

    assert len(merged) == 2
    assert "Traffic Analysis System" in merged[0].text
    assert "(using zebra crossing" in merged[0].text
    assert merged[1].text.startswith("Nable IT Consultancy Services")
