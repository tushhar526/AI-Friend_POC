# Module: `app/memory`

The heart of the product: selective long-term memory. Extraction from
conversations, deduplication, vector retrieval, and user-facing edit/delete
with version history.

| File | Responsibility |
|---|---|
| `extraction.py` | Async write pipeline: LLM extraction → parse → filter → dedup → store |
| `retrieval.py` | Query-time pipeline: embed → vector store + re-validation → rerank |
| `service.py` | HTTP-facing operations: list, patch (versioned), delete, ownership |

---

## Memory taxonomy (values of `memories.type`)

`working`, `short_term`, `episodic`, `semantic`, `behavioral`,
`entity_relationship`, `temporary`, `sensitive` — validated in
`VALID_TYPES`; extraction coerces unknown types to `semantic`.
Sensitivity levels: `normal`, `personal`, `sensitive` (`VALID_SENSITIVITY`).

---

## Write pipeline (`extraction.py`)

```
turns (user+ai) → LLM extraction prompt → JSON parse (_parse_candidates)
→ confidence filter (MIN_CONFIDENCE = 0.4)
→ embed candidate → vector-store dedup (score ≥ MEMORY_DEDUP_THRESHOLD = 0.92)
→ temporary expiry (valid_until or now+30d for type='temporary')
→ insert memories row + vector-store upsert (provenance FKs)
```

Key functions:

- `process_memory_job(session, conversation_id, turn_ids) -> {created, skipped}`
  — the job entry point executed by the worker. Loads the conversation (for
  `user_id`), fetches the turns, calls the LLM, then writes memories with
  provenance (`source_conversation_id`, `source_turn_id`) and embeddings.
  Never raises on LLM failure — logs and returns zero counts (memory must not
  break chat).
- `_parse_candidates(raw)` — robust JSON parsing: strips markdown fences,
  extracts the first `[…]` block, tolerates a single object or an array,
  validates types/sensitivity/confidence bounds.
- `_temporary_expiry(valid_until)` — parses ISO 8601, falls back to 30 days
  so temporary facts never linger forever.

The pipeline is **selective by design**: dedup skips near-duplicates, low
confidence is dropped, and extraction errors degrade silently.

---

## Retrieval pipeline (`retrieval.py`)

`retrieve_memories(session, user_id, query_text, top_k=None, include_sensitive=False)`

1. Empty query → `[]`.
2. Embed the query (`app/llm/embeddings`).
3. `vector_store.search(...)` (see `app/vector`): candidate ids + similarity
   scores, filters `{user_id, include_sensitive}`.
4. Fetch `Memory` rows by id (`repo.get_memories_by_ids`) and re-validate on
   the rows (defense in depth):
   - ownership matches `user_id`, `status = 'active'`,
   - temporal validity (`valid_from ≤ now`, `valid_until ≥ now` or null),
   - `sensitivity != 'sensitive'` unless `include_sensitive=True`
     (sensitive memories are stored but never casually surfaced).
5. Keep `similarity ≥ MEMORY_RETRIEVAL_THRESHOLD` (0.35), rerank
   `score = 0.7 × similarity + 0.3 × confidence`, return the top-k.
6. Returns the `Memory` list; caller (`app/context`) injects them into the
   system message.

The default provider is Postgres/pgvector (embeddings in `memory_embeddings`,
HNSW cosine index), but the pipeline is identical for `mock` or `milvus` —
see `docs/modules/vector/README.md`.

Policy notes: retrieval is *not* "dump the memory store" — if nothing clears
the threshold, nothing is retrieved; memory existing in the DB does not mean
it gets mentioned.

---

## Service (`service.py`)

- `list_memories(session, user_id, status, memory_type)` — filters via repo.
- `get_owned_memory(session, user_id, memory_id)` — **ownership check**;
  returns `None` for other users' memories → routes map to 404.
- `patch_memory(session, user_id, memory_id, updates)`:
  - if `content` changes → snapshot the old state into `memory_versions`
    (`reason='user_edit'`) first, then apply fields,
  - re-embeds the new content and `upsert`s the vector (vector-store
    singleton),
  - flushes + refreshes (refresh matters: `updated_at` is DB-generated and
    reading it outside the greenlet context otherwise errors).
- `delete_memory(session, user_id, memory_id) -> bool` — hard delete;
  removes the vector too (`store.delete`; Postgres cascades as backstop).

---

## Interaction with other modules

- **`app/workers`** runs `process_memory_job` on an async queue (non-blocking).
- **`app/context`** consumes `retrieve_memories`.
- **`app/api/routes/memories.py`** exposes list/patch/delete via
  `MemoryOut`/`MemoryUpdate` schemas.

## Configuration

`MEMORY_RETRIEVAL_TOP_K`, `MEMORY_RETRIEVAL_THRESHOLD`,
`MEMORY_DEDUP_THRESHOLD` (see `app/core/config.py`). Tune thresholds per
embedder — the offline `hash` embedder needs more lexical overlap than a real
model.
