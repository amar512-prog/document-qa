from __future__ import annotations

from fastapi import HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.models.entities import Document
from app.repositories.documents import DocumentRepository


def enqueue_document_processing(document_id: str):
    from app.worker.tasks import process_document_task

    return process_document_task.delay(document_id)


def upload_document(db: Session, file: UploadFile, payload: bytes) -> tuple[Document, str]:
    settings = get_settings()
    extension = f".{file.filename.rsplit('.', 1)[-1].lower()}" if file.filename and "." in file.filename else ""
    if extension not in settings.allowed_extensions_set:
        raise HTTPException(status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail="Unsupported file type.")

    if len(payload) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail="File too large.")

    repository = DocumentRepository(db)
    document = repository.create_document(
        filename=file.filename or "uploaded-document",
        content_type=file.content_type or "application/octet-stream",
        file_bytes=payload,
    )
    db.commit()
    db.refresh(document)

    try:
        task = enqueue_document_processing(document.id)
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Queue unavailable.") from exc

    repository.update_queue_task(document, task.id)
    db.commit()
    db.refresh(document)
    return document, task.id


def require_document_ready(document: Document) -> None:
    if document.status == "failed":
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=document.error_message or "Document processing failed.")
    if document.status != "ready":
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Document is still processing.")


def require_document_embedding_compatible(document: Document) -> None:
    index_record = document.index_record
    if index_record is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Document index is missing. Reprocess the document and try again.",
        )

    settings = get_settings()
    if index_record.embedding_model == settings.embedding_model:
        return

    raise HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail=(
            "Document embeddings are out of date for the current server configuration. "
            f"Indexed with {index_record.embedding_model}, expected {settings.embedding_model}. "
            "Reprocess or re-upload the document and try again."
        ),
    )
