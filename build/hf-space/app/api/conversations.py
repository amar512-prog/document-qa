from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.api.deps import get_db_session
from app.api.schemas import ConversationDocumentResponse, ConversationResponse, MessageResponse
from app.repositories.conversations import ConversationRepository

router = APIRouter(prefix="/conversations", tags=["conversations"])


@router.get("/{conversation_id}", response_model=ConversationResponse)
def get_conversation(
    conversation_id: str,
    db: Session = Depends(get_db_session),
) -> ConversationResponse:
    repository = ConversationRepository(db)
    conversation = repository.get_conversation(conversation_id)
    if conversation is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")

    documents = repository.list_documents(conversation)
    if not documents and conversation.document is not None:
        documents = [conversation.document]

    return ConversationResponse(
        id=conversation.id,
        document_id=conversation.document_id,
        document_ids=[document.id for document in documents],
        documents=[
            ConversationDocumentResponse(
                id=document.id,
                title=document.title,
                filename=document.filename,
                status=document.status,
            )
            for document in documents
        ],
        title=conversation.title,
        messages=[
            MessageResponse(
                id=message.id,
                role=message.role,
                content=message.content,
                rewritten_query=message.rewritten_query,
                sources=message.sources,
                created_at=message.created_at,
            )
            for message in sorted(conversation.messages, key=lambda item: item.created_at)
        ],
    )
