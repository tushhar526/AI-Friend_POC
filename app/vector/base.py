"""Vector store abstraction.

The memory layer depends only on this interface plus the record/result types.
Providers (`app/vector/providers`) own the actual index (Postgres/pgvector by
default, Milvus optionally, or an in-memory mock). Postgres stays the source of
truth for memory rows; the vector store is the semantic index that maps a query
vector back to candidate memory ids.

Score semantics: `search()` returns *similarity* scores in [0, 1] (higher is
more similar), never provider-specific distance values.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from app.core.errors import VectorStoreError  # noqa: F401 - re-exported for providers


@dataclass(frozen=True)
class VectorRecord:
    """A vector to index. `id` is the owning row id (e.g. a memory UUID)."""

    id: str
    vector: list[float]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class VectorSearchResult:
    """A hit returned by `search` with its similarity score in [0, 1]."""

    id: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


class VectorStore(ABC):
    """Project-facing interface over a vector index.

    `filters` is a provider-agnostic dict (e.g. `{"user_id": "..."}`). Providers
    apply what they can server-side; the memory layer always re-validates
    ownership/status/sensitivity on the fetched rows, so a provider that ignores
    a filter can never leak data.
    """

    name: str

    @abstractmethod
    async def upsert(self, records: list[VectorRecord]) -> int:
        """Insert or replace vectors. Returns the number of records written."""
        raise NotImplementedError

    @abstractmethod
    async def search(
        self,
        query_vector: list[float],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[VectorSearchResult]:
        """Return up to `top_k` hits sorted by similarity descending."""
        raise NotImplementedError

    @abstractmethod
    async def delete(self, ids: list[str]) -> int:
        """Remove vectors by id. Returns the number of records deleted."""
        raise NotImplementedError