import logging
import uuid

from sqlalchemy.ext.asyncio import AsyncSession

from app.db import repositories as repo
from app.db.models import Memory

logger = logging.getLogger("app.memory")


async def list_memories(
    session: AsyncSession, user_id: uuid.UUID, status: str | None, memory_type: str | None
) -> list[Memory]:
    return await repo.list_memories(session, user_id, status=status, memory_type=memory_type)


async def get_owned_memory(
    session: AsyncSession, user_id: uuid.UUID, memory_id: uuid.UUID
) -> Memory | None:
    memory = await repo.get_memory(session, memory_id)
    if memory is None or memory.user_id != user_id:
        return None
    return memory


async def patch_memory(
    session: AsyncSession, user_id: uuid.UUID, memory_id: uuid.UUID, updates: dict
) -> Memory:
    from app.llm.embeddings import get_embedder
    from app.vector.base import VectorRecord
    from app.vector.factory import get_vector_store

    memory = await get_owned_memory(session, user_id, memory_id)
    if memory is None:
        return None

    content_changed = "content" in updates and updates["content"] != memory.content
    if content_changed:
        await repo.add_memory_version(session, memory, reason="user_edit")

    for field in ("content", "type", "confidence", "sensitivity", "structured_data", "status"):
        if field in updates and updates[field] is not None:
            setattr(memory, field, updates[field])

    if content_changed:
        embedder = get_embedder()
        embedding = (await embedder.embed([memory.content]))[0]
        await get_vector_store(session).upsert(
            [
                VectorRecord(
                    id=str(memory.id),
                    vector=embedding,
                    metadata={"model": embedder.name, "user_id": str(user_id)},
                )
            ]
        )

    await session.flush()
    await session.refresh(memory)
    return memory


async def delete_memory(session: AsyncSession, user_id: uuid.UUID, memory_id: uuid.UUID) -> bool:
    from app.vector.factory import get_vector_store

    memory = await get_owned_memory(session, user_id, memory_id)
    if memory is None:
        return False
    await repo.delete_memory(session, memory.id)
    await get_vector_store(session).delete([str(memory.id)])
    await session.flush()
    return True