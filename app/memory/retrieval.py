from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db import repositories as repo
from app.db.models import Memory
from app.llm.embeddings import get_embedder


async def retrieve_memories(
    session: AsyncSession,
    user_id,
    query_text: str,
    top_k: int | None = None,
    include_sensitive: bool = False,
) -> list[Memory]:
    settings = get_settings()
    if not query_text.strip():
        return []
    embedder = get_embedder()
    query_vector = (await embedder.embed([query_text]))[0]
    scored = await repo.retrieve_similar_memories(
        session,
        user_id,
        query_vector,
        top_k=top_k or settings.memory_retrieval_top_k,
        threshold=settings.memory_retrieval_threshold,
        include_sensitive=include_sensitive,
    )
    return [memory for memory, _score in scored]