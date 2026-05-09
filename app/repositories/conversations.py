from __future__ import annotations

from sqlalchemy.orm import Session, selectinload

from app.models.entities import Conversation, ConversationDocument, Document, Message


class ConversationRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def create_conversation(self, document_ids: list[str], title: str | None) -> Conversation:
        if not document_ids:
            raise ValueError("At least one document is required to create a conversation.")

        conversation = Conversation(document_id=document_ids[0], title=title)
        self.db.add(conversation)
        self.db.flush()
        for position, document_id in enumerate(document_ids):
            self.db.add(
                ConversationDocument(
                    conversation_id=conversation.id,
                    document_id=document_id,
                    position=position,
                )
            )
        self.db.flush()
        return conversation

    def get_conversation(self, conversation_id: str) -> Conversation | None:
        return (
            self.db.query(Conversation)
            .options(
                selectinload(Conversation.document),
                selectinload(Conversation.messages),
                selectinload(Conversation.document_links).selectinload(ConversationDocument.document),
            )
            .filter(Conversation.id == conversation_id)
            .one_or_none()
        )

    def list_documents(self, conversation: Conversation) -> list[Document]:
        links = sorted(conversation.document_links, key=lambda item: item.position)
        return [link.document for link in links if link.document is not None]

    def add_message(
        self,
        *,
        conversation_id: str,
        role: str,
        content: str,
        rewritten_query: str | None = None,
        sources: list[dict[str, object]] | None = None,
    ) -> Message:
        message = Message(
            conversation_id=conversation_id,
            role=role,
            content=content,
            rewritten_query=rewritten_query,
            sources=sources or [],
        )
        self.db.add(message)
        self.db.flush()
        return message

    def list_messages(self, conversation_id: str) -> list[Message]:
        return (
            self.db.query(Message)
            .filter(Message.conversation_id == conversation_id)
            .order_by(Message.created_at.asc())
            .all()
        )
