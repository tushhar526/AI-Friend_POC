"""In-memory deterministic vector store for tests and small-scale demos.

Stores vectors in a process-local dict keyed by id. `search` computes cosine
similarity directly (matching pgvector's cosine semantics: score in roughly
[-1, 1], higher is more similar) and applies owner filtering via the
`user_id` metadata field when a filter is supplied.
"""

import math
from typing import Any

from app.core.config import Settings, get_settings
from app.vector.base import VectorRecord, VectorSearchResult, VectorStore


def _cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"dimension mismatch: {len(a)} != {len(b)}")
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a)) or 1.0
    norm_b = math.sqrt(sum(x * x for x in b)) or 1.0
    return dot / (norm_a * norm_b)


class MockVectorStore(VectorStore):
    name = "mock"

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._items: dict[str, tuple[list[float], dict[str, Any]]] = {}

    def clear(self) -> None:
        self._items.clear()

    def __len__(self) -> int:
        return len(self._items)

    async def upsert(self, records: list[VectorRecord]) -> int:
        for record in records:
            self._items[record.id] = (record.vector, dict(record.metadata))
        return len(records)

    async def search(
        self,
        query_vector: list[float],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[VectorSearchResult]:
        filters = filters or {}
        owner = filters.get("user_id")
        scored: list[VectorSearchResult] = []
        for record_id, (vector, metadata) in self._items.items():
            if owner is not None and metadata.get("user_id") != str(owner):
                continue
            scored.append(
                VectorSearchResult(
                    id=record_id,
                    score=_cosine(query_vector, vector),
                    metadata=metadata,
                )
            )
        scored.sort(key=lambda r: (-r.score, r.id))
        return scored[:top_k]

    async def delete(self, ids: list[str]) -> int:
        removed = 0
        for record_id in ids:
            if record_id in self._items:
                del self._items[record_id]
                removed += 1
        return removed