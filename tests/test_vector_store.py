"""Vector-store provider tests (no real Milvus required)."""

import sys
import uuid

import pytest

from app.core.config import Settings
from app.core.errors import VectorStoreError
from app.db import repositories as repo
from app.vector.base import VectorRecord, VectorSearchResult
from app.vector.factory import get_vector_store, init_vector_store, set_vector_store
from app.vector.providers.mock import MockVectorStore
from app.vector.providers.pgvector import PostgresVectorStore


def _settings(**overrides) -> Settings:
    base = {
        "vector_store_provider": "pgvector",
        "embedding_dim": 768,
        "milvus_dim": 768,
    }
    base.update(overrides)
    return Settings(_env_file=None, **base)


# --- MockVectorStore ---------------------------------------------------------


async def test_mock_store_upsert_search_delete():
    store = MockVectorStore(_settings())
    vectors = [
        VectorRecord(id="a", vector=[1.0, 0.0, 0.0], metadata={"user_id": "u1"}),
        VectorRecord(id="b", vector=[0.0, 1.0, 0.0], metadata={"user_id": "u2"}),
    ]
    assert await store.upsert(vectors) == 2
    assert len(store) == 2

    hits = await store.search([1.0, 0.0, 0.0], top_k=5)
    assert hits[0].id == "a"
    assert abs(hits[0].score - 1.0) < 1e-9

    hits = await store.search([1.0, 0.0, 0.0], top_k=5, filters={"user_id": "u2"})
    assert [h.id for h in hits] == ["b"]

    assert await store.delete(["a"]) == 1
    assert (await store.search([1.0, 0.0, 0.0], top_k=5))[0].id == "b"

    assert await store.delete(["missing"]) == 0


async def test_mock_store_deterministic_tiebreak():
    store = MockVectorStore(_settings())
    records = [
        VectorRecord(id="z", vector=[1.0, 0.0], metadata={}),
        VectorRecord(id="a", vector=[1.0, 0.0], metadata={}),
    ]
    await store.upsert(records)
    async def search():
        return await store.search([1.0, 0.0], top_k=2)  # noqa: B023
    assert (await search())[0].id == "a"
    assert [h.id for h in await search()] == ["a", "z"]


# --- factory / DI ------------------------------------------------------------


def test_init_vector_store_provider_selection():
    session = object()
    assert isinstance(init_vector_store(session, "pgvector"), PostgresVectorStore)
    assert isinstance(init_vector_store(session, "mock"), MockVectorStore)


def test_init_vector_store_unknown_raises():
    with pytest.raises(ValueError, match="Unknown VECTOR_STORE_PROVIDER"):
        init_vector_store(object(), "nope")


def test_get_vector_store_override(db_session):
    override = MockVectorStore(_settings())
    set_vector_store(override)
    try:
        assert get_vector_store(db_session) is override
    finally:
        set_vector_store(None)


# --- Milvus without the SDK --------------------------------------------------


async def test_milvus_missing_dependency_raises_actionable_error(monkeypatch):
    import app.vector.providers.milvus as milvus

    store = milvus.MilvusVectorStore(_settings())

    monkeypatch.setitem(sys.modules, "pymilvus", None)
    with pytest.raises(VectorStoreError) as exc_info:
        await store.upsert([VectorRecord(id="x", vector=[1.0, 0.0], metadata={})])
    assert "pymilvus" in str(exc_info.value)
    assert exc_info.value.status_code == 502


# --- end-to-end memory retrieval with the Mock store --------------------------

async def test_retrieval_swaps_to_mock_store(db_session, monkeypatch):
    from app.memory.retrieval import retrieve_memories

    user = await repo.create_user(
        db_session, "vec@example.com", "hash", "Vec Tester"
    )
    memory = await repo.create_memory(
        db_session,
        user_id=user.id,
        memory_type="semantic",
        content="My favorite color is blue",
        structured_data=None,
        confidence=0.9,
        sensitivity="normal",
        valid_until=None,
        source_conversation_id=None,
        source_turn_id=None,
    )
    await db_session.flush()

    from app.llm.embeddings import HashEmbedder

    embedder = HashEmbedder(_settings())
    vector = (await embedder.embed(["my favorite color is blue"]))[0]

    store = MockVectorStore(_settings())
    await store.upsert(
        [
            VectorRecord(
                id=str(memory.id),
                vector=vector,
                metadata={"model": "hash", "user_id": str(user.id)},
            )
        ]
    )
    set_vector_store(store)
    try:
        results = await retrieve_memories(
            db_session, user.id, "what is my favorite color?", top_k=5
        )
        assert [m.id for m in results] == [memory.id]

        other = await repo.create_user(db_session, "other@example.com", "hash", "Other")
        await db_session.flush()
        results = await retrieve_memories(db_session, other.id, "favorite color", top_k=5)
        assert results == []
    finally:
        set_vector_store(None)


async def test_pgvector_store_uses_db(db_session):
    user = await repo.create_user(db_session, "pg@example.com", "hash", "PG Tester")
    memory = await repo.create_memory(
        db_session,
        user_id=user.id,
        memory_type="semantic",
        content="I love hiking in the mountains",
        structured_data=None,
        confidence=0.8,
        sensitivity="normal",
        valid_until=None,
        source_conversation_id=None,
        source_turn_id=None,
    )
    await db_session.flush()

    from app.llm.embeddings import HashEmbedder

    embedder = HashEmbedder(_settings())
    vector = (await embedder.embed(["I love hiking in the mountains"]))[0]

    store = get_vector_store(db_session)
    assert isinstance(store, PostgresVectorStore)
    await store.upsert(
        [VectorRecord(id=str(memory.id), vector=vector, metadata={"model": "hash"})]
    )

    hits = await store.search(vector, top_k=5, filters={"user_id": str(user.id)})
    assert hits[0].id == str(memory.id)

    assert await store.delete([str(memory.id)]) == 1
    assert await store.search(vector, top_k=5, filters={"user_id": str(user.id)}) == []