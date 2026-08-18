# Module: `app/workers`

Asynchronous background processing: an in-process job queue plus a periodic
maintenance loop. Keeps expensive memory work out of the chat request path.

File: `queue.py`

---

## The `Worker` class

```
Worker
├── asyncio.Queue[dict]      # job queue
├── _process_loop()          # consumer task: run jobs one at a time
└── _cleanup_loop()          # periodic maintenance task (every 600 s)
```

### Lifecycle

- `start()` — spawned by the FastAPI lifespan in `app/main.py` when
  `WORKER_ENABLED=true`. Starts both loops as asyncio tasks.
- `stop()` — cancels both tasks and awaits them (lifespan shutdown).
- `enqueue(job)` — `put_nowait`; **no-op while not running**, so tests (and
  deployments with `WORKER_ENABLED=false`) can call the pipeline functions
  directly.

### Jobs

`kind: "memory_extraction"` with `conversation_id` and `turn_ids`:
opens a fresh `AsyncSession`, runs `app/memory/extraction.process_memory_job`,
commits, and logs failures without killing the loop (each job is
try/except-guarded; `logger.exception` on failure).

### Cleanup loop

Every 10 minutes: `repo.expire_temporary_memories` marks
`status = 'active'` memories with `valid_until < now` as `expired`, commits,
and logs the count. This is what guarantees `temporary` memories don't
survive forever.

---

## Why in-process?

The architecture explicitly says: *"The POC should not begin with a
distributed event architecture unless there is a concrete need."* An asyncio
queue inside the app process is enough for memory extraction today and can be
replaced by a real broker (Redis/SQS + separate worker service) without
changing job payloads.

## Extension points

- Summarization jobs (`conversation_summaries`) — same `kind` pattern.
- Retention/cleanup policies beyond temporary expiry.
- Out-of-process workers: keep the `process_memory_job` contract, move the
  queue to a broker.

## Testing

`WORKER_ENABLED=false` in `tests/conftest.py`; tests invoke
`process_memory_job` directly against a test session — deterministic and
fast.
