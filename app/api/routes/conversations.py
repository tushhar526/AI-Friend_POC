import uuid

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.deps import get_authed_user, get_db_session
from app.api.schemas import (
    ConversationCreate,
    ConversationDetail,
    ConversationOut,
    MessageRequest,
    MessageResponse,
    TurnOut,
)
from app.conversations import service as conversations_service
from app.core.rate_limit import get_limiter
from app.db.models import User

router = APIRouter()


@router.get("", response_model=list[ConversationOut])
async def list_conversations(user: User = Depends(get_authed_user), session=Depends(get_db_session)):
    return await conversations_service.list_conversations(session, user)


@router.post("", response_model=ConversationOut, status_code=status.HTTP_201_CREATED)
async def create_conversation(
    request: ConversationCreate, user: User = Depends(get_authed_user), session=Depends(get_db_session)
):
    return await conversations_service.create_conversation(session, user, request.title)


@router.get("/{conversation_id}", response_model=ConversationDetail)
async def get_conversation(
    conversation_id: uuid.UUID, user: User = Depends(get_authed_user), session=Depends(get_db_session)
):
    detail = await conversations_service.get_conversation_detail(session, user, conversation_id)
    if detail is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found")
    conversation, turns = detail
    return ConversationDetail.model_validate(conversation).model_copy(
        update={"turns": [TurnOut.model_validate(turn) for turn in turns]}
    )


@router.post("/{conversation_id}/messages", response_model=MessageResponse)
async def send_message(
    conversation_id: uuid.UUID,
    request: MessageRequest,
    user: User = Depends(get_authed_user),
    session=Depends(get_db_session),
):
    if not await get_limiter().allow(f"chat:{user.id}"):
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail="Too many requests")
    result = await conversations_service.send_message(session, user, conversation_id, request.content)
    if result is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found")
    user_turn, ai_turn, memory_ids = result
    return MessageResponse(
        conversation_id=conversation_id,
        user_turn=TurnOut.model_validate(user_turn),
        ai_turn=TurnOut.model_validate(ai_turn),
        used_memory_ids=[uuid.UUID(m) for m in memory_ids],
    )