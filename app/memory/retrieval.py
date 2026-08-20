from datetime import datetime, timezone
import uuid

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db import repositories as repo
from app.db.models import Memory
from app.llm.embeddings import get_embedder
from app.vector.factory import get_vector_store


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

    store = get_vector_store(session)
    results = await store.search(
        query_vector,
        top_k=(top_k or settings.memory_retrieval_top_k) * 3,
        filters={"user_id": str(user_id), "include_sensitive": include_sensitive},
    )
    if not results:
        return []

    result_ids = [uuid.UUID(m.id) for m in results]
    memories = await repo.get_memories_by_ids(session, result_ids)
    by_id = {memory.id: memory for memory in memories}
    now = datetime.now(timezone.utc)

    scored: list[tuple[Memory, float]] = []
    for result in results:
        memory = by_id.get(uuid.UUID(result.id))
        if memory is None:
            continue
        # Defense in depth: re-validate ownership/status/sensitivity/validity on
        # the fetched rows regardless of how the store filtered (or ignored
        # filters).
        if memory.user_id != user_id:
            continue
        if memory.status != "active":
            continue
        if not include_sensitive and memory.sensitivity == "sensitive":
            continue
        if memory.valid_until is not None and memory.valid_until < now:
            continue
        if memory.valid_from is not None and memory.valid_from > now:
            continue
        similarity = result.score
        if similarity < settings.memory_retrieval_threshold:
            continue
        score = 0.7 * similarity + 0.3 * memory.confidence
        scored.append((memory, score))

    scored.sort(key=lambda pair: pair[1], reverse=True)
    return [memory for memory, _score in scored[: (top_k or settings.memory_retrieval_top_k)]]