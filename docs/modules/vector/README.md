# Module: `app/vector`

The semantic index behind memory retrieval, behind a provider-agnostic
interface. **Postgres stays the source of truth for memory rows** — the vector
store only maps a query vector back to candidate memory ids.

| File | Responsibility |
|---|---|
| `base.py` | `VectorStore` ABC + `VectorRecord` / `VectorSearchResult` |
| `providers/pgvector.py` | `PostgresVectorStore` — default; wraps pgvector SQL in `app/db/repositories` |
| `providers/mock.py` | `MockVectorStore` — in-memory, deterministic, offline |
| `providers/milvus.py` | `MilvusVectorStore` — optional, requires `pymilvus` (`uv sync --extra milvus`) |
| `factory.py` | Registry + `init_vector_store()` / `get_vector_store()` / `set_vector_store()` |

---

## Interface (`base.py`)

```python
class VectorStore(ABC):
    name: str
    async def upsert(records: list[VectorRecord]) -> int
    async def search(query_vector, top_k, filters: dict | None = None) -> list[VectorSearchResult]
    async def delete(ids: list[str]) -> int
```

- `VectorRecord(id, vector, metadata)` — `id` is the owning row id (a memory
  UUID string). Metadata is provider-specific (e.g. `model`, `user_id`).
- `VectorSearchResult(id, score, metadata)` — **similarity scores in [0, 1]**
  (higher = more similar), never provider distance values.
- `filters` is a plain dict (e.g. `{"user_id": "...", "include_sensitive":
  True}`). Providers apply what they can server-side; the memory layer
  **always re-validates ownership/status/sensitivity/validity** on the fetched
  rows, so a provider that ignores a filter can never leak data.

## Providers

| Provider | `VECTOR_STORE_PROVIDER` | Notes |
|---|---|---|
| `pgvector` (default) | `pgvector` | Embeddings live in `memory_embeddings` (vector(768), HNSW cosine). Security-relevant SQL filters (user, active status, temporal validity, sensitivity) applied in the query. |
| `mock` | `mock` | Process-local dict + cosine similarity; owner filtering via the `user_id` metadata field. Deterministic (id tiebreak). |
| `milvus` | `milvus` | Lazy `pymilvus` import; auto-creates the collection (`MILVUS_COLLECTION`, `MILVUS_DIM`, COSINE metric). Missing SDK → `VectorStoreError` with install hint, not an ImportError. |

## Selection (`factory.py`)

- `get_vector_store(session)` — the single consumer entry point; builds the
  configured provider (pgvector needs the current DB session).
- `init_vector_store(session, provider=None, settings=None)` — explicit
  construction for any provider by name (`ValueError` for unknown names).
- `set_vector_store(store)` / `None` to reset — test/DI override (e.g. run
  retrieval against `MockVectorStore` without a DB).

## Where the memory layer uses it

- **Write** (`app/memory/extraction.py`): dedup by searching the candidate's
  embedding (`top_k=1`, skip when `score >= MEMORY_DEDUP_THRESHOLD`), then
  `upsert` the new memory's vector (metadata carries the embedding model and
  user id).
- **Read** (`app/memory/retrieval.py`): embed the query → `search(top_k*3,
  filters={user_id, include_sensitive})` → fetch `Memory` rows by id
  (`repo.get_memories_by_ids`) → re-validate ownership/status/sensitivity/
  validity → threshold (`MEMORY_RETRIEVAL_THRESHOLD`) → rerank
  `0.7 × similarity + 0.3 × confidence` → top-k. This pipeline is identical
  for every provider.
- **Edit/delete** (`app/memory/service.py`): content patches re-embed and
  `upsert`; deletes also `delete` the vector (Postgres cascades as
  defense-in-depth).

## Configuration

```
VECTOR_STORE_PROVIDER=pgvector   # pgvector | mock | milvus
MILVUS_URI=http://localhost:19530
MILVUS_TOKEN=
MILVUS_COLLECTION=memories
MILVUS_DIM=768                   # must match EMBEDDING_DIM
```

## How to add a provider (e.g. Qdrant)

1. `app/vector/providers/qdrant.py`:
   ```python
   from app.vector.base import VectorRecord, VectorSearchResult, VectorStore
   from app.core.errors import VectorStoreError

   class QdrantVectorStore(VectorStore):
       name = "qdrant"

       def __init__(self, settings):
           self._settings = settings
           self._client = None  # lazy import qdrant_client here

       async def upsert(self, records):
           # self._client.upsert(collection, points=[...])
           return len(records)

       async def search(self, query_vector, top_k, filters=None):
           # hits -> [VectorSearchResult(id=..., score=cosine_similarity, metadata={...})]
           return [...]

       async def delete(self, ids):
           # self._client.delete(collection, points_selector=ids)
           return len(ids)
   ```
   Score contract: return **similarity** (0..1), not distance.
2. Register in `_VECTOR_STORES` in `app/vector/factory.py`.
3. Add `QDRANT_*` settings to `app/core/config.py` + `.env.example`.
4. Add unit tests with a fake client: upsert/search/delete round-trip and the
   memory-layer swap test pattern from `tests/test_vector_store.py`.
5. No changes anywhere else — `extraction.py`, `retrieval.py`, and
   `service.py` already depend only on `VectorStore`.