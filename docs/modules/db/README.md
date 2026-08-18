# Module: `app/db`

Persistence foundation: SQLAlchemy async engine/session, ORM models, and the
repository functions that every service uses.

| File | Responsibility |
|---|---|
| `base.py` | `Base` (`DeclarativeBase`) for all models |
| `session.py` | Async engine, `AsyncSessionLocal`, `get_session` dependency |
| `models.py` | All 7 tables (below) |
| `repositories.py` | Pure data-access functions per aggregate |

---

## `session.py`

- `create_async_engine(settings.database_url, pool_pre_ping=True)` — asyncpg
  driver.
- `AsyncSessionLocal` — `expire_on_commit=False` so ORM attributes survive
  commit (important when serializing after commit).
- `get_session()` — async generator used by FastAPI dependencies.

## Models (`models.py`)

| Model | Table | Notes |
|---|---|---|
| `User` | `users` | UUID PK (`gen_random_uuid()`), unique email, `password_hash` |
| `Conversation` | `conversations` | `user_id` FK cascade, `status`, index on `(user_id, created_at)` |
| `ConversationTurn` | `conversation_turns` | `turn_index` + `speaker` CHECK (`user`/`ai`), unique `(conversation_id, turn_index)`, JSONB `metadata` |
| `Memory` | `memories` | `type`, `content`, JSONB `structured_data`, `confidence`, `sensitivity`, `status`, temporal bounds, provenance FKs (`SET NULL`), indexes on `(user_id, status)` / `(user_id, type)` |
| `MemoryEmbedding` | `memory_embeddings` | PK = `memory_id` (1:1, cascade), `Vector(768)`, `model`, **HNSW cosine index** |
| `MemoryVersion` | `memory_versions` | Superseded copies on edit; `memory_id` cascade, `reason` |
| `UserPreference` | `user_preferences` | One row per user (unique `user_id`), JSONB `preferences` |

Design notes:

- UUIDs are generated **in the database** (`gen_random_uuid()`), no Python
  UUID generation.
- No ORM relationships — queries are explicit; avoids async lazy-loading
  landmines and keeps data access in one place.
- Cascade rules are declared at the DB level, so `DELETE FROM users WHERE id=…`
  cleans up the entire user graph.

## Repositories (`repositories.py`)

Organized by aggregate; every function takes an `AsyncSession`:

- **users/preferences**: `create_user`, `get_user_by_email`, `get_user_by_id`,
  `delete_user`, `get_preferences`, `upsert_preferences`.
- **conversations/turns**: `list_conversations`, `get_conversation`,
  `create_conversation`, `next_turn_index` (max+1), `add_turn`,
  `get_turns`, `get_recent_turns` (last N, chronological), `get_turns_by_ids`.
- **memories**: `list_memories` (status/type filters), `get_memory`,
  `create_memory`, `add_memory_version`, `delete_memory`,
  `upsert_embedding`, `expire_temporary_memories`.
- **vector search**:
  - `find_similar_memory` — top-1 active memory by cosine distance for
    **deduplication**.
  - `retrieve_similar_memories` — top-k with metadata filters (status,
    temporal validity, sensitivity), returns `(memory, score)` pairs after
    reranking `0.7·similarity + 0.3·confidence`.

Implementation detail: distance is computed **in SQL**
(`MemoryEmbedding.embedding.cosine_distance(query)` selected as a label);
the returned pgvector value is a plain list, so `.cosine_distance()` is never
called on loaded values.

## Migrations

`alembic/versions/0001_initial.py` mirrors these models exactly (including the
HNSW index and both extensions). `alembic/env.py` wires the async engine so
`alembic upgrade head` works against the same `DATABASE_URL`.