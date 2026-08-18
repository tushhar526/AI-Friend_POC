import uuid

from sqlalchemy.ext.asyncio import AsyncSession

from app.db import repositories as repo


async def get_preferences(session: AsyncSession, user_id: uuid.UUID) -> dict:
    return await repo.get_preferences(session, user_id)


async def update_preferences(session: AsyncSession, user_id: uuid.UUID, preferences: dict) -> dict:
    updated = await repo.upsert_preferences(session, user_id, preferences)
    await session.commit()
    return updated