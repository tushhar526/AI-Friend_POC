import uuid

from sqlalchemy.ext.asyncio import AsyncSession

from app.context.service import assemble_context
from app.core.config import get_settings
from app.db import repositories as repo
from app.db.models import Conversation, ConversationTurn, User
from app.llm.gateway import get_gateway
from app.workers.queue import get_worker


async def create_conversation(session: AsyncSession, user: User, title: str | None) -> Conversation:
    conversation = await repo.create_conversation(session, user.id, title)
    await session.commit()
    return conversation


async def list_conversations(session: AsyncSession, user: User) -> list[Conversation]:
    return await repo.list_conversations(session, user.id)


async def get_conversation_detail(
    session: AsyncSession, user: User, conversation_id: uuid.UUID
) -> tuple[Conversation, list[ConversationTurn]] | None:
    conversation = await repo.get_conversation(session, conversation_id)
    if conversation is None or conversation.user_id != user.id:
        return None
    turns = await repo.get_turns(session, conversation_id)
    return conversation, turns


async def send_message(
    session: AsyncSession, user: User, conversation_id: uuid.UUID, content: str
) -> tuple[ConversationTurn, ConversationTurn, list[str]] | None:
    settings = get_settings()
    conversation = await repo.get_conversation(session, conversation_id)
    if conversation is None or conversation.user_id != user.id or conversation.status != "active":
        return None

    turn_index = await repo.next_turn_index(session, conversation_id)
    user_turn = await repo.add_turn(session, conversation_id, "user", content, turn_index)

    if not conversation.title:
        conversation.title = content[:48]

    bundle = await assemble_context(session, user.id, conversation_id, content)
    reply = await get_gateway().complete_chat(bundle.messages, settings.llm_max_tokens)
    ai_turn = await repo.add_turn(session, conversation_id, "ai", reply, turn_index + 1)

    get_worker().enqueue(
        {
            "kind": "memory_extraction",
            "conversation_id": str(conversation_id),
            "turn_ids": [str(user_turn.id), str(ai_turn.id)],
        }
    )

    await session.commit()
    return user_turn, ai_turn, bundle.memory_ids