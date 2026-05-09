from __future__ import annotations

from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.session import session_scope
from app.rag.chunking import build_semantic_chunks
from app.rag.chunk_verification import verify_semantic_chunks
from app.rag.document_profile import build_document_profile
from app.rag.embeddings import embed_texts
from app.rag.extraction import extract_document
from app.rag.faiss_store import build_index
from app.repositories.documents import DocumentRepository


def update_progress(document_id: str, *, stage: str, progress_percent: int, error_message: str | None = None, status: str = "processing") -> None:
    with session_scope() as db:
        document = DocumentRepository(db).get_document(document_id)
        if document is None:
            raise ValueError(f"Document {document_id} not found.")
        DocumentRepository(db).update_processing(
            document,
            status=status,
            stage=stage,
            progress_percent=progress_percent,
            error_message=error_message,
        )


def process_document(document_id: str) -> None:
    settings = get_settings()
    with session_scope() as db:
        document = DocumentRepository(db).get_document(document_id)
        if document is None:
            raise ValueError(f"Document {document_id} not found.")
        DocumentRepository(db).update_processing(document, status="processing", stage="extracting", progress_percent=10)
        payload = document.file_bytes
        filename = document.filename
        content_type = document.content_type

    try:
        parsed_document = extract_document(filename=filename, content_type=content_type, payload=payload)
        update_progress(document_id, stage="chunking", progress_percent=35)
        chunks = build_semantic_chunks(parsed_document)
        if not chunks:
            raise ValueError("No readable text found in the uploaded document.")
        update_progress(document_id, stage="verifying_chunks", progress_percent=50)
        chunks = verify_semantic_chunks(parsed_document.title, chunks)
        document_profile = build_document_profile(parsed_document, chunks)

        update_progress(document_id, stage="embedding", progress_percent=65)
        embeddings = embed_texts([chunk.contextual_text for chunk in chunks])

        update_progress(document_id, stage="indexing", progress_percent=85)
        index_bytes, dimension = build_index(embeddings)

        with session_scope() as db:
            repository = DocumentRepository(db)
            document = repository.get_document(document_id)
            if document is None:
                raise ValueError(f"Document {document_id} not found.")
            repository.replace_chunks_and_index(
                document,
                title=parsed_document.title,
                summary_text=document_profile.summary_text,
                keyphrases=document_profile.keyphrases,
                entities=document_profile.entities,
                section_titles=document_profile.section_titles,
                chunks=chunks,
                index_bytes=index_bytes,
                embedding_model=settings.embedding_model,
                dimension=dimension,
            )
    except Exception as exc:
        update_progress(document_id, stage="failed", progress_percent=100, error_message=str(exc), status="failed")
        raise
