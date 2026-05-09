from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


RetrievalMode = Literal["latency", "quality"]


class SourceSnippet(BaseModel):
    chunk_id: str
    document_id: str | None = None
    document_title: str | None = None
    document_filename: str | None = None
    section_title: str | None = None
    page_number: int | None = None
    score: float
    excerpt: str


class DocumentSummary(BaseModel):
    id: str
    filename: str
    title: str | None
    status: str
    processing_stage: str
    progress_percent: int
    chunk_count: int
    error_message: str | None
    created_at: datetime
    updated_at: datetime


class DocumentDetail(DocumentSummary):
    content_type: str
    file_size: int
    started_at: datetime | None
    completed_at: datetime | None
    celery_task_id: str | None


class UploadResponse(BaseModel):
    document_id: str
    status: str
    task_id: str


class DocumentStatusResponse(BaseModel):
    document_id: str
    status: str
    processing_stage: str
    progress_percent: int
    chunk_count: int
    error_message: str | None
    task_id: str | None
    started_at: datetime | None
    completed_at: datetime | None


class AskQuestionRequest(BaseModel):
    question: str = Field(min_length=3)
    conversation_id: str | None = None
    document_ids: list[str] = Field(default_factory=list)
    retrieval_mode: RetrievalMode = "latency"


class FollowUpQuestionRequest(BaseModel):
    question: str = Field(min_length=3)
    retrieval_mode: RetrievalMode = "latency"


class QuestionResponse(BaseModel):
    answer: str
    conversation_id: str
    rewritten_query: str
    sources: list[SourceSnippet]
    status: Literal["answered", "no_answer"]
    retrieval_mode: RetrievalMode


class MessageResponse(BaseModel):
    id: str
    role: str
    content: str
    rewritten_query: str | None
    sources: list[SourceSnippet]
    created_at: datetime


class ConversationDocumentResponse(BaseModel):
    id: str
    title: str | None
    filename: str
    status: str


class ConversationResponse(BaseModel):
    id: str
    document_id: str
    document_ids: list[str]
    documents: list[ConversationDocumentResponse]
    title: str | None
    messages: list[MessageResponse]
