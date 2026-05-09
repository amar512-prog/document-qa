from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import get_db_session
from app.api.schemas import AskQuestionRequest, FollowUpQuestionRequest, QuestionResponse
from app.services.qa_service import ask_question

router = APIRouter(tags=["questions"])


@router.post("/questions", response_model=QuestionResponse)
def ask_multi_document_question(
    request: AskQuestionRequest,
    db: Session = Depends(get_db_session),
) -> QuestionResponse:
    return ask_question(
        db,
        document_ids=request.document_ids,
        question=request.question,
        conversation_id=request.conversation_id,
        retrieval_mode=request.retrieval_mode,
    )


@router.post("/documents/{document_id}/questions", response_model=QuestionResponse)
def ask_document_question(
    document_id: str,
    request: AskQuestionRequest,
    db: Session = Depends(get_db_session),
) -> QuestionResponse:
    return ask_question(
        db,
        document_id=document_id,
        document_ids=request.document_ids,
        question=request.question,
        conversation_id=request.conversation_id,
        retrieval_mode=request.retrieval_mode,
    )


@router.post("/conversations/{conversation_id}/questions", response_model=QuestionResponse)
def ask_follow_up_question(
    conversation_id: str,
    request: FollowUpQuestionRequest,
    db: Session = Depends(get_db_session),
) -> QuestionResponse:
    return ask_question(
        db,
        document_id="",
        question=request.question,
        conversation_id=conversation_id,
        retrieval_mode=request.retrieval_mode,
    )
