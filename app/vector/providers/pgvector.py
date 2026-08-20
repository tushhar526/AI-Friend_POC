"""Default vector store: Postgres with pgvector.

Wraps the SQL in `app/db/repositories` behind the `VectorStore` interface. This
is the default (`VECTOR_STORE_PROVIDER=pgvector`) and preserves the original
behavior exactly: embeddings live in the `memory_embeddings` table with the HNSW
cosine index.
"""

import uuid
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.db import repositories as repo
from app.vector.base import VectorRecord, VectorSearchResult, VectorStore


class PostgresVectorStore(VectorStore):
    name = "pgvector"

    def __init__(self, session: AsyncSession, settings: Settings | None = None) -> None:
        self._session = session
        self._settings = settings or get_settings()

    async def upsert(self, records: list[VectorRecord]) -> int:
        for record in records:
            await repo.upsert_embedding(
                self._session,
                uuid.UUID(record.id),
                record.vector,
                record.metadata.get("model", self.name),
            )
        return len(records)

    async def search(
        self,
        query_vector: list[float],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[VectorSearchResult]:
        filters = filters or {}
        user_id = filters.get("user_id")
        if not user_id:
            raise ValueError("PostgresVectorStore.search requires a 'user_id' filter")
        rows = await repo.vector_search_ids(
            self._session,
            uuid.UUID(str(user_id)),
            query_vector,
            top_k=top_k,
            include_sensitive=bool(filters.get("include_sensitive", False)),
        )
        return [
            VectorSearchResult(id=str(memory_id), score=score, metadata={"model": self.name})
            for memory_id, score in rows
        ]

    async def delete(self, ids: list[str]) -> int:
        return await repo.delete_embeddings(self._session, [uuid.UUID(i) for i in ids])