# Module: `app/memory`

The heart of the product: selective long-term memory. Extraction from
conversations, deduplication, vector retrieval, and user-facing edit/delete
with version history.

| File | Responsibility |
|---|---|
| `extraction.py` | Async write pipeline: LLM extraction → parse → filter → dedup → store |
| `retrieval.py` | Query-time pipeline: embed → pgvector + metadata → top-k |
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
→ embed candidate → find_similar_memory (dedup ≥ MEMORY_DEDUP_THRESHOLD = 0.92)
→ temporary expiry (valid_until or now+30d for type='temporary')
→ insert memories row + memory_embeddings row (provenance FKs)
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
3. `repo.retrieve_similar_memories`:
   - SQL: HNSW cosine distance, ordered, limit `top_k × 3`,
   - filters: `status = 'active'`, temporal validity
     (`valid_from ≤ now`, `valid_until ≥ now` or null),
   - `sensitivity != 'sensitive'` unless `include_sensitive=True`
     (sensitive memories are stored but never casually surfaced),
   - rerank `score = 0.7 × similarity + 0.3 × confidence`, keep
     `similarity ≥ MEMORY_RETRIEVAL_THRESHOLD` (0.35), return top-k.
4. Returns the `Memory` list; caller (`app/context`) injects them into the
   system message.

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
  - re-embeds the new content (embedder singleton),
  - flushes + refreshes (refresh matters: `updated_at` is DB-generated and
    reading it outside the greenlet context otherwise errors).
- `delete_memory(session, user_id, memory_id) -> bool` — hard delete;
  embeddings/versions cascade.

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
