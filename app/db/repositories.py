import uuid
from datetime import datetime, timezone

from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import (
    Conversation,
    ConversationTurn,
    Memory,
    MemoryEmbedding,
    MemoryVersion,
    User,
    UserPreference,
)


async def create_user(session: AsyncSession, email: str, password_hash: str, display_name: str | None) -> User:
    user = User(email=email, password_hash=password_hash, display_name=display_name)
    session.add(user)
    await session.flush()
    return user


async def get_user_by_email(session: AsyncSession, email: str) -> User | None:
    return await session.scalar(select(User).where(User.email == email))


async def get_user_by_id(session: AsyncSession, user_id: uuid.UUID) -> User | None:
    return await session.get(User, user_id)


async def delete_user(session: AsyncSession, user_id: uuid.UUID) -> None:
    await session.execute(delete(User).where(User.id == user_id))


async def get_preferences(session: AsyncSession, user_id: uuid.UUID) -> dict:
    pref = await session.scalar(select(UserPreference).where(UserPreference.user_id == user_id))
    return pref.preferences if pref else {}


async def upsert_preferences(session: AsyncSession, user_id: uuid.UUID, preferences: dict) -> dict:
    pref = await session.scalar(select(UserPreference).where(UserPreference.user_id == user_id))
    if pref is None:
        pref = UserPreference(user_id=user_id, preferences=preferences)
        session.add(pref)
    else:
        pref.preferences = preferences
    await session.flush()
    return pref.preferences


async def list_conversations(session: AsyncSession, user_id: uuid.UUID) -> list[Conversation]:
    result = await session.execute(
        select(Conversation).where(Conversation.user_id == user_id).order_by(Conversation.created_at.desc())
    )
    return list(result.scalars().all())


async def get_conversation(session: AsyncSession, conversation_id: uuid.UUID) -> Conversation | None:
    return await session.get(Conversation, conversation_id)


async def create_conversation(session: AsyncSession, user_id: uuid.UUID, title: str | None) -> Conversation:
    conversation = Conversation(user_id=user_id, title=title)
    session.add(conversation)
    await session.flush()
    return conversation


async def next_turn_index(session: AsyncSession, conversation_id: uuid.UUID) -> int:
    current = await session.scalar(
        select(func.max(ConversationTurn.turn_index)).where(ConversationTurn.conversation_id == conversation_id)
    )
    return (current if current is not None else -1) + 1


async def add_turn(
    session: AsyncSession,
    conversation_id: uuid.UUID,
    speaker: str,
    content: str,
    turn_index: int,
    metadata_json: dict | None = None,
) -> ConversationTurn:
    turn = ConversationTurn(
        conversation_id=conversation_id,
        speaker=speaker,
        content=content,
        turn_index=turn_index,
        metadata_json=metadata_json,
    )
    session.add(turn)
    await session.flush()
    return turn


async def get_turns(session: AsyncSession, conversation_id: uuid.UUID) -> list[ConversationTurn]:
    result = await session.execute(
        select(ConversationTurn)
        .where(ConversationTurn.conversation_id == conversation_id)
        .order_by(ConversationTurn.turn_index)
    )
    return list(result.scalars().all())


async def get_recent_turns(
    session: AsyncSession, conversation_id: uuid.UUID, limit: int
) -> list[ConversationTurn]:
    result = await session.execute(
        select(ConversationTurn)
        .where(ConversationTurn.conversation_id == conversation_id)
        .order_by(ConversationTurn.turn_index.desc())
        .limit(limit)
    )
    turns = list(result.scalars().all())
    turns.reverse()
    return turns


async def get_turns_by_ids(session: AsyncSession, turn_ids: list[uuid.UUID]) -> list[ConversationTurn]:
    result = await session.execute(
        select(ConversationTurn).where(ConversationTurn.id.in_(turn_ids)).order_by(ConversationTurn.turn_index)
    )
    return list(result.scalars().all())


async def list_memories(
    session: AsyncSession,
    user_id: uuid.UUID,
    status: str | None = None,
    memory_type: str | None = None,
    limit: int = 100,
) -> list[Memory]:
    stmt = select(Memory).where(Memory.user_id == user_id)
    if status:
        stmt = stmt.where(Memory.status == status)
    if memory_type:
        stmt = stmt.where(Memory.type == memory_type)
    stmt = stmt.order_by(Memory.created_at.desc()).limit(limit)
    result = await session.execute(stmt)
    return list(result.scalars().all())


async def get_memory(session: AsyncSession, memory_id: uuid.UUID) -> Memory | None:
    return await session.get(Memory, memory_id)


async def create_memory(
    session: AsyncSession,
    user_id: uuid.UUID,
    memory_type: str,
    content: str,
    structured_data: dict | None,
    confidence: float,
    sensitivity: str,
    status: str = "active",
    valid_from: datetime | None = None,
    valid_until: datetime | None = None,
    source_conversation_id: uuid.UUID | None = None,
    source_turn_id: uuid.UUID | None = None,
) -> Memory:
    memory = Memory(
        user_id=user_id,
        type=memory_type,
        content=content,
        structured_data=structured_data,
        confidence=confidence,
        sensitivity=sensitivity,
        status=status,
        valid_from=valid_from,
        valid_until=valid_until,
        source_conversation_id=source_conversation_id,
        source_turn_id=source_turn_id,
    )
    session.add(memory)
    await session.flush()
    return memory


async def add_memory_version(session: AsyncSession, memory: Memory, reason: str) -> None:
    session.add(
        MemoryVersion(
            memory_id=memory.id,
            content=memory.content,
            type=memory.type,
            structured_data=memory.structured_data,
            confidence=memory.confidence,
            sensitivity=memory.sensitivity,
            status=memory.status,
            reason=reason,
        )
    )


async def delete_memory(session: AsyncSession, memory_id: uuid.UUID) -> None:
    await session.execute(delete(Memory).where(Memory.id == memory_id))


async def upsert_embedding(
    session: AsyncSession, memory_id: uuid.UUID, embedding: list[float], model: str
) -> None:
    current = await session.get(MemoryEmbedding, memory_id)
    if current is None:
        session.add(MemoryEmbedding(memory_id=memory_id, embedding=embedding, model=model))
    else:
        current.embedding = embedding
        current.model = model
    await session.flush()


async def find_similar_memory(
    session: AsyncSession, user_id: uuid.UUID, query_vector: list[float], threshold: float
) -> Memory | None:
    distance = MemoryEmbedding.embedding.cosine_distance(query_vector)
    stmt = (
        select(Memory, distance.label("distance"))
        .join(MemoryEmbedding, MemoryEmbedding.memory_id == Memory.id)
        .where(Memory.user_id == user_id, Memory.status == "active")
        .order_by(distance)
        .limit(1)
    )
    row = (await session.execute(stmt)).first()
    if row is None:
        return None
    memory, dist = row
    if 1 - float(dist) >= threshold:
        return memory
    return None


async def retrieve_similar_memories(
    session: AsyncSession,
    user_id: uuid.UUID,
    query_vector: list[float],
    top_k: int,
    threshold: float,
    include_sensitive: bool = False,
) -> list[tuple[Memory, float]]:
    now = datetime.now(timezone.utc)
    distance = MemoryEmbedding.embedding.cosine_distance(query_vector)
    stmt = (
        select(Memory, distance.label("distance"))
        .join(MemoryEmbedding, MemoryEmbedding.memory_id == Memory.id)
        .where(Memory.user_id == user_id)
        .where(Memory.status == "active")
        .where((Memory.valid_until.is_(None)) | (Memory.valid_until >= now))
        .where((Memory.valid_from.is_(None)) | (Memory.valid_from <= now))
        .order_by(distance)
        .limit(top_k * 3)
    )
    if not include_sensitive:
        stmt = stmt.where(Memory.sensitivity != "sensitive")
    rows = (await session.execute(stmt)).all()
    scored: list[tuple[Memory, float]] = []
    for memory, dist in rows:
        similarity = 1 - float(dist)
        if similarity >= threshold:
            score = 0.7 * similarity + 0.3 * memory.confidence
            scored.append((memory, score))
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored[:top_k]


async def expire_temporary_memories(session: AsyncSession) -> int:
    now = datetime.now(timezone.utc)
    result = await session.execute(
        update(Memory)
        .where(Memory.status == "active", Memory.valid_until.is_not(None), Memory.valid_until < now)
        .values(status="expired")
    )
    return result.rowcount or 0