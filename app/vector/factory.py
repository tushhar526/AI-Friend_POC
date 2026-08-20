"""Vector store registry and composition root.

Selection is driven by `settings.vector_store_provider`
(`pgvector` default | `mock` | `milvus`). The store is built per call with the
current DB session (the pgvector backend needs it); the singleton override in
`set_vector_store` exists for tests and dependency injection.
"""

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.vector.providers.milvus import MilvusVectorStore
from app.vector.providers.mock import MockVectorStore
from app.vector.providers.pgvector import PostgresVectorStore
from app.vector.base import VectorStore

_VECTOR_STORES: dict[str, type] = {
    "pgvector": PostgresVectorStore,
    "mock": MockVectorStore,
    "milvus": MilvusVectorStore,
}

_override: VectorStore | None = None


def init_vector_store(
    session: AsyncSession,
    provider: str | None = None,
    settings: Settings | None = None,
) -> VectorStore:
    """Instantiate the configured (or named) vector store."""
    settings = settings or get_settings()
    provider = provider or settings.vector_store_provider
    store_class = _VECTOR_STORES.get(provider)
    if store_class is None:
        raise ValueError(
            f"Unknown VECTOR_STORE_PROVIDER {provider!r}; choose from {sorted(_VECTOR_STORES)}"
        )
    return store_class(session, settings) if provider == "pgvector" else store_class(settings)


def get_vector_store(session: AsyncSession) -> VectorStore:
    """Return the vector store for this session, honoring test overrides."""
    if _override is not None:
        return _override
    return init_vector_store(session)


def set_vector_store(store: VectorStore | None) -> None:
    """Override the store used by `get_vector_store` (tests / DI). None resets."""
    global _override
    _override = store