from __future__ import annotations

from pathlib import Path
from textwrap import wrap
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "sample_docs"


def build_pdf(lines: list[str], destination: Path) -> None:
    pages = paginate(lines, page_size=42)
    objects: list[bytes] = []

    font_id = 3 + len(pages) * 2
    catalog = b"<< /Type /Catalog /Pages 2 0 R >>"
    objects.append(catalog)

    kids = " ".join(f"{3 + idx * 2} 0 R" for idx in range(len(pages)))
    pages_obj = f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode()
    objects.append(pages_obj)

    for idx, page_lines in enumerate(pages):
        page_object_id = 3 + idx * 2
        content_object_id = page_object_id + 1
        page = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> "
            f"/Contents {content_object_id} 0 R >>"
        ).encode()
        objects.append(page)
        stream = build_content_stream(page_lines)
        content = f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream"
        objects.append(content)

    font = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"
    objects.append(font)

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for object_index, object_bytes in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf.extend(f"{object_index} 0 obj\n".encode())
        pdf.extend(object_bytes)
        pdf.extend(b"\nendobj\n")

    xref_start = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode())
    pdf.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode())
    pdf.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_start}\n%%EOF\n"
        ).encode()
    )
    destination.write_bytes(pdf)


def build_content_stream(lines: list[str]) -> bytes:
    y = 760
    commands = [b"BT", b"/F1 11 Tf", b"14 TL", f"50 {y} Td".encode()]
    first_line = True
    for line in lines:
        safe_line = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        if first_line:
            commands.append(f"({safe_line}) Tj".encode())
            first_line = False
        else:
            commands.append(b"T*")
            commands.append(f"({safe_line}) Tj".encode())
    commands.append(b"ET")
    return b"\n".join(commands)


def paginate(lines: list[str], page_size: int) -> list[list[str]]:
    pages: list[list[str]] = []
    for idx in range(0, len(lines), page_size):
        pages.append(lines[idx : idx + page_size])
    return pages


def build_docx(paragraphs: list[tuple[str, str]], destination: Path) -> None:
    document_body = []
    for text, style in paragraphs:
        style_xml = (
            f"<w:pPr><w:pStyle w:val=\"{style}\"/></w:pPr>" if style else ""
        )
        lines = text.split("\n")
        runs = []
        for idx, line in enumerate(lines):
            runs.append(f"<w:r><w:t xml:space=\"preserve\">{escape(line)}</w:t></w:r>")
            if idx < len(lines) - 1:
                runs.append("<w:r><w:br/></w:r>")
        document_body.append(f"<w:p>{style_xml}{''.join(runs)}</w:p>")

    document_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:wpc="http://schemas.microsoft.com/office/word/2010/wordprocessingCanvas"
 xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006"
 xmlns:o="urn:schemas-microsoft-com:office:office"
 xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
 xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"
 xmlns:v="urn:schemas-microsoft-com:vml"
 xmlns:wp14="http://schemas.microsoft.com/office/word/2010/wordprocessingDrawing"
 xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
 xmlns:w10="urn:schemas-microsoft-com:office:word"
 xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
 xmlns:w14="http://schemas.microsoft.com/office/word/2010/wordml"
 xmlns:wpg="http://schemas.microsoft.com/office/word/2010/wordprocessingGroup"
 xmlns:wpi="http://schemas.microsoft.com/office/word/2010/wordprocessingInk"
 xmlns:wne="http://schemas.microsoft.com/office/2006/wordml"
 xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape"
 mc:Ignorable="w14 wp14">
  <w:body>
    {''.join(document_body)}
    <w:sectPr>
      <w:pgSz w:w="12240" w:h="15840"/>
      <w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" w:header="708" w:footer="708" w:gutter="0"/>
    </w:sectPr>
  </w:body>
</w:document>
"""

    styles_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:style w:type="paragraph" w:default="1" w:styleId="Normal">
    <w:name w:val="Normal"/>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading1">
    <w:name w:val="heading 1"/>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading2">
    <w:name w:val="heading 2"/>
  </w:style>
</w:styles>
"""

    content_types_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
  <Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
  <Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>
</Types>
"""

    root_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>
</Relationships>
"""

    document_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
</Relationships>
"""

    core_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
 xmlns:dc="http://purl.org/dc/elements/1.1/"
 xmlns:dcterms="http://purl.org/dc/terms/"
 xmlns:dcmitype="http://purl.org/dc/dcmitype/"
 xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
  <dc:title>Interview Policy And Scorecard</dc:title>
  <dc:creator>Codex</dc:creator>
</cp:coreProperties>
"""

    app_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties"
 xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">
  <Application>Codex</Application>
</Properties>
"""

    with ZipFile(destination, "w", compression=ZIP_DEFLATED) as docx:
        docx.writestr("[Content_Types].xml", content_types_xml)
        docx.writestr("_rels/.rels", root_rels)
        docx.writestr("word/document.xml", document_xml)
        docx.writestr("word/styles.xml", styles_xml)
        docx.writestr("word/_rels/document.xml.rels", document_rels)
        docx.writestr("docProps/core.xml", core_xml)
        docx.writestr("docProps/app.xml", app_xml)


def backend_hiring_packet_lines() -> list[str]:
    sections = [
        ("Backend Hiring Packet", "heading"),
        ("Role Overview", "heading"),
        ("Role: Senior Backend Engineer - Recruitment Automation Platform", "paragraph"),
        ("Location: Bengaluru or Remote India", "paragraph"),
        ("Experience Range: 4 to 7 years", "paragraph"),
        ("Must-have Skills", "heading"),
        ("Python, FastAPI, PostgreSQL, Redis, Docker, REST APIs, and Celery/background jobs are mandatory.", "paragraph"),
        ("Candidates should be comfortable owning production services, tracing incidents, and reviewing schemas and API contracts.", "paragraph"),
        ("Good-to-have Skills", "heading"),
        ("Experience with LLM applications, retrieval-augmented generation, FAISS, Kubernetes, AWS, and observability is helpful but not mandatory.", "paragraph"),
        ("Interview Process", "heading"),
        ("Recruiter screen, coding exercise, system design interview, and hiring manager round.", "paragraph"),
        ("Evaluation Weights", "heading"),
        ("Backend depth: 30 percent. System design: 25 percent. Production ownership: 20 percent. Communication: 15 percent. Culture fit: 10 percent.", "paragraph"),
        ("Decision Notes", "heading"),
        ("Strong candidates should demonstrate careful API design, asynchronous job handling, and evidence-based debugging.", "paragraph"),
    ]
    return expand_sections(sections)


def candidate_profiles_lines() -> list[str]:
    sections = [
        ("Candidate Profiles Packet", "heading"),
        ("Priya Nair", "heading"),
        ("6 years experience. Built Python microservices with FastAPI, Celery, Redis, PostgreSQL, and Docker. Led an incident reduction effort for asynchronous workflows.", "paragraph"),
        ("Strengths: backend platform ownership, queue design, API reliability, production debugging.", "paragraph"),
        ("Raghav Menon", "heading"),
        ("5 years experience. Built semantic search and document question-answering systems using sentence transformers, FAISS, reranking, and evaluation tooling.", "paragraph"),
        ("Strengths: LLM products, retrieval quality tuning, prompt controls, source attribution.", "paragraph"),
        ("Asha Kulkarni", "heading"),
        ("7 years experience. Strong in Kubernetes, AWS, Terraform, CI/CD, and observability. Limited recent Python API work and no direct Celery ownership.", "paragraph"),
        ("Strengths: DevOps depth, platform automation. Risks: weaker application-layer backend fit.", "paragraph"),
        ("Neel Shah", "heading"),
        ("2 years experience. Built internal dashboards and simple Flask APIs. Good communication but below the target experience band.", "paragraph"),
        ("Strengths: learning speed. Risks: limited scale and insufficient backend depth for the role.", "paragraph"),
    ]
    return expand_sections(sections)


def interview_policy_paragraphs() -> list[tuple[str, str]]:
    return [
        ("Interview Policy And Scorecard", "Heading1"),
        ("1. Scoring Scale", "Heading2"),
        ("Each interviewer scores from 1 to 5. A score of 3 means meets expectations for the level.", "Normal"),
        ("2. Decision Rules", "Heading2"),
        ("If system design is below 3, the candidate cannot receive a hire recommendation without a panel review.", "Normal"),
        ("If backend depth is below 3, the recruiter should pause the process and request a debrief within one business day.", "Normal"),
        ("3. Bias Reduction Rules", "Heading2"),
        ("Interviewers must document evidence before discussing culture fit or communication concerns. Comparison to previous candidates is not allowed without written evidence.", "Normal"),
        ("4. Feedback SLA", "Heading2"),
        ("Written feedback is due within 24 hours of the interview. Hiring manager decisions are expected within two business days after the final round.", "Normal"),
        ("5. Panel Review Triggers", "Heading2"),
        ("Panel review is required when there is disagreement across interviewers, when a must-have competency is disputed, or when a candidate has one exceptional score and one failing score.", "Normal"),
        ("6. Written Evidence Requirement", "Heading2"),
        ("Every recommendation must cite concrete observations, candidate statements, or artifacts from the exercise.", "Normal"),
    ]


def expand_sections(sections: list[tuple[str, str]]) -> list[str]:
    output: list[str] = []
    for text, kind in sections:
        if kind == "heading":
            output.append(text)
            output.append("")
            continue
        output.extend(wrap(text, width=92))
        output.append("")
    return output


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    build_pdf(backend_hiring_packet_lines(), OUTPUT_DIR / "complete_backend_hiring_packet.pdf")
    build_pdf(candidate_profiles_lines(), OUTPUT_DIR / "candidate_profiles_packet.pdf")
    build_docx(interview_policy_paragraphs(), OUTPUT_DIR / "interview_policy_and_scorecard.docx")


if __name__ == "__main__":
    main()
