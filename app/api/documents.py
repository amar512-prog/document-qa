from __future__ import annotations

from fastapi import APIRouter, Depends, File, HTTPException, Response, UploadFile, status
from sqlalchemy.orm import Session

from app.api.deps import get_db_session
from app.api.schemas import DocumentDetail, DocumentStatusResponse, DocumentSummary, UploadResponse
from app.models.entities import Document
from app.repositories.documents import DocumentRepository
from app.services.document_service import upload_document

router = APIRouter(prefix="/documents", tags=["documents"])


def serialize_document(document: Document) -> DocumentSummary:
    return DocumentSummary(
        id=document.id,
        filename=document.filename,
        title=document.title,
        status=document.status,
        processing_stage=document.processing_stage,
        progress_percent=document.progress_percent,
        chunk_count=document.chunk_count,
        error_message=document.error_message,
        created_at=document.created_at,
        updated_at=document.updated_at,
    )


@router.post("", response_model=UploadResponse, status_code=status.HTTP_202_ACCEPTED)
async def create_document(
    db: Session = Depends(get_db_session),
    file: UploadFile = File(...),
) -> UploadResponse:
    payload = await file.read()
    document, task_id = upload_document(db, file, payload)
    return UploadResponse(document_id=document.id, status=document.status, task_id=task_id)


@router.get("", response_model=list[DocumentSummary])
def list_documents(
    db: Session = Depends(get_db_session),
) -> list[DocumentSummary]:
    repository = DocumentRepository(db)
    return [serialize_document(document) for document in repository.list_documents()]


@router.get("/{document_id}", response_model=DocumentDetail)
def get_document(
    document_id: str,
    db: Session = Depends(get_db_session),
) -> DocumentDetail:
    document = DocumentRepository(db).get_document(document_id)
    if document is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    return DocumentDetail(
        **serialize_document(document).model_dump(),
        content_type=document.content_type,
        file_size=document.file_size,
        started_at=document.started_at,
        completed_at=document.completed_at,
        celery_task_id=document.celery_task_id,
    )


@router.get("/{document_id}/status", response_model=DocumentStatusResponse)
def get_document_status(
    document_id: str,
    db: Session = Depends(get_db_session),
) -> DocumentStatusResponse:
    document = DocumentRepository(db).get_document(document_id)
    if document is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    return DocumentStatusResponse(
        document_id=document.id,
        status=document.status,
        processing_stage=document.processing_stage,
        progress_percent=document.progress_percent,
        chunk_count=document.chunk_count,
        error_message=document.error_message,
        task_id=document.celery_task_id,
        started_at=document.started_at,
        completed_at=document.completed_at,
    )


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT, response_class=Response)
def delete_document(
    document_id: str,
    db: Session = Depends(get_db_session),
) -> Response:
    repository = DocumentRepository(db)
    document = repository.get_document(document_id)
    if document is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    repository.delete_document(document)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
