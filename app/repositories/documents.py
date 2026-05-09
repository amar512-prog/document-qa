from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy.orm import Session

from app.models.entities import Document, DocumentChunk, DocumentIndex
from app.rag.types import ChunkDraft


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class DocumentRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def create_document(self, *, filename: str, content_type: str, file_bytes: bytes) -> Document:
        document = Document(
            filename=filename,
            content_type=content_type or "application/octet-stream",
            file_size=len(file_bytes),
            file_bytes=file_bytes,
            status="queued",
            processing_stage="queued",
            progress_percent=0,
        )
        self.db.add(document)
        self.db.flush()
        return document

    def list_documents(self) -> list[Document]:
        return self.db.query(Document).order_by(Document.created_at.desc()).all()

    def get_document(self, document_id: str) -> Document | None:
        return self.db.get(Document, document_id)

    def list_documents_by_ids(self, document_ids: list[str]) -> list[Document]:
        if not document_ids:
            return []
        rows = self.db.query(Document).filter(Document.id.in_(document_ids)).all()
        by_id = {document.id: document for document in rows}
        return [by_id[document_id] for document_id in document_ids if document_id in by_id]

    def delete_document(self, document: Document) -> None:
        self.db.delete(document)

    def update_queue_task(self, document: Document, task_id: str) -> Document:
        document.celery_task_id = task_id
        document.updated_at = utcnow()
        self.db.add(document)
        return document

    def update_processing(
        self,
        document: Document,
        *,
        status: str,
        stage: str,
        progress_percent: int,
        error_message: str | None = None,
    ) -> Document:
        document.status = status
        document.processing_stage = stage
        document.progress_percent = progress_percent
        document.error_message = error_message
        if document.started_at is None and status == "processing":
            document.started_at = utcnow()
        if status in {"ready", "failed"}:
            document.completed_at = utcnow()
        document.updated_at = utcnow()
        self.db.add(document)
        return document

    def replace_chunks_and_index(
        self,
        document: Document,
        *,
        title: str,
        summary_text: str,
        keyphrases: list[str],
        entities: list[str],
        section_titles: list[str],
        chunks: list[ChunkDraft],
        index_bytes: bytes,
        embedding_model: str,
        dimension: int,
    ) -> None:
        self.db.query(DocumentChunk).filter(DocumentChunk.document_id == document.id).delete()
        self.db.query(DocumentIndex).filter(DocumentIndex.document_id == document.id).delete()

        chunk_models: list[DocumentChunk] = []
        for idx, chunk in enumerate(chunks):
            chunk_model = DocumentChunk(
                document_id=document.id,
                chunk_index=chunk.chunk_index,
                raw_text=chunk.raw_text,
                contextual_text=chunk.contextual_text,
                section_title=chunk.section_title,
                heading_path=chunk.heading_path,
                page_number=chunk.page_number,
                metadata_json=chunk.metadata,
            )
            chunk_models.append(chunk_model)
            self.db.add(chunk_model)
        self.db.flush()

        for idx, chunk_model in enumerate(chunk_models):
            chunk_model.prev_chunk_id = chunk_models[idx - 1].id if idx > 0 else None
            chunk_model.next_chunk_id = chunk_models[idx + 1].id if idx < len(chunk_models) - 1 else None
            self.db.add(chunk_model)

        self.db.add(
            DocumentIndex(
                document_id=document.id,
                faiss_index_bytes=index_bytes,
                embedding_model=embedding_model,
                dimension=dimension,
                chunk_ids=[chunk.id for chunk in chunk_models],
            )
        )

        document.title = title
        document.summary_text = summary_text
        document.keyphrases = keyphrases
        document.entities = entities
        document.section_titles = section_titles
        document.chunk_count = len(chunk_models)
        document.status = "ready"
        document.processing_stage = "ready"
        document.progress_percent = 100
        document.error_message = None
        document.completed_at = utcnow()
        document.updated_at = utcnow()
        self.db.add(document)
