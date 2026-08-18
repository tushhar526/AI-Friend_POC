# AI Friend — Persistent Companion Backend

A production-grade FastAPI backend that powers an AI companion with **long-term memory**.
Users chat with a persona-driven assistant that stores what it learns (facts, preferences,
events, ideas), retrieves the right memories in every conversation, and evolves with the user
over time.

Implemented features are marked **[Implemented]** throughout this document; ideas that are not
yet built are marked **[Planned]**.

---

## Quick Start

```powershell
# 1. Configure the environment
Copy-Item .env.example .env        # then edit as needed (see Configuration)

# 2. Build & start the full stack (API + PostgreSQL with pgvector)
.\start.ps1                        # Linux/macOS: ./start.sh

# 3. Open the running system
#    API docs     -> http://localhost:8010/docs
#    Demo UI      -> http://localhost:8010/demo
#    Admin/health -> http://localhost:8010/api/v1/health

# 4. Chat from the terminal
python scripts/chat_cli.py
```

Requirements: Docker Engine with the Compose plugin, Python 3.12+ for the CLI tool.

---

## Overview

- **API**: FastAPI (async) on port `8000` in the container, published as `8010` on the host.
- **Database**: PostgreSQL 16 with the `pgvector` extension for semantic memory search
  (`vector(768)`), accessed via SQLAlchemy 2.x async and Alembic migrations.
- **LLM layer**: Provider-agnostic chat models through LangChain 1.x `init_chat_model`
  (`google_genai`, `openai`, `anthropic`, plus a built-in `echo` mock), with a pluggable
  embedder abstraction (hash-based mock, OpenAI, Google).
- **Memory system**: per-message extraction of candidate memories (with confidence scoring,
  deduplication, versioning, and RAG retrieval when generating replies).
- **Background work**: in-process `asyncio` worker tasks for memory extraction and temporary
  memory expiry — no Redis, Celery, or external queue required.
- **Auth**: JWT bearer tokens + bcrypt password hashing; every query is scoped to the current
  user.
- **Demo mode**: a fixed demo identity and conversation so the demo UI works in one click
  without registration.

---

## Core Concept

One conversation is not enough — a companion needs persistence across sessions:

1. The user says something that contains a durable fact ("my favorite color is blue").
2. The backend extracts a candidate memory, scores its confidence, and stores it.
3. Later, when the user returns, the backend embeds the newest message, retrieves the most
   relevant memories with pgvector, and feeds them to the model so the reply actually
   remembers.

Each memory is owned by a user, can be patched (creating a visible version history),
deleted, or allowed to expire if classified as temporary.

---

## Technology Stack

| Area             | Choice                                                              |
| ---------------- | ------------------------------------------------------------------- |
| Language         | Python 3.12                                                         |
| Web framework    | FastAPI + uvicorn                                                   |
| ORM              | SQLAlchemy 2.x (async) + Alembic                                    |
| Database         | PostgreSQL 16 + `pgvector` (HNSW index)                             |
| LLM access       | LangChain 1.x `init_chat_model` (Google, OpenAI, Anthropic, echo)   |
| Embeddings       | pgvector + pluggable embedders (Hash, OpenAI, Google)               |
| Auth             | JWT (access token) + bcrypt                                         |
| Background       | In-process `asyncio` worker (memory extraction, cleanup)            |
| Rate limiting    | In-memory sliding-window limiter per client                         |
| Packaging        | `pyproject.toml`, Dockerfile, docker-compose                        |
| Tests            | pytest + pytest-asyncio + httpx ASGI transport                      |

---

## Architecture

```
                         ┌──────────────────────────────────────────────┐
                         │                 Client                       │
                         │  chat_cli.py · /demo UI · curl / API clients │
                         └──────────────────────┬───────────────────────┘
                                                │ HTTP :8010 (host) / :8000 (container)
                                                ▼
                         ┌──────────────────────────────────────────────┐
                         │                 FastAPI app                  │
                         │  middleware: memory/age data, CORS, logging  │
                         │  routers: health, auth, users, memories,     │
                         │            preferences, conversations, demo  │
                         ├──────────────────────┬───────────────────────┤
                         │  API layer           │  Auth layer           │
                         │  schemas · deps      │  JWT + bcrypt,        │
                         │  rate limiting       │  get_current_user     │
                         ├──────────────────────┴───────────────────────┤
                         │              Service layer                   │
                         │  conversations.service · users.service       │
                         │  context.service (assembles system prompt)   │
                         ├──────────────────────┬───────────────────────┤
                         │      Memory system   │      LLM layer        │
                         │  extraction (JSON    │  gateway: echo /      │
                         │  candidates, dedup)  │  LangChain providers, │
                         │  retrieval (RAG,     │  key mapping, JSON    │
                         │  reranking) · patch  │  cleaning             │
                         │  (versioned)         │  embeddings: hash /   │
                         │                      │  OpenAI / Google      │
                         ├──────────────────────┴───────────────────────┤
                         │           Persistence (SQLAlchemy)           │
                         │  models: users, conversations, turns,        │
                         │  memories, memory_embeddings, memory_versions,│
                         │  preferences · repositories: typed CRUD      │
                         ├──────────────────────────────────────────────┤
                         │            Background worker                 │
                         │  memory-worker (extraction from turns)       │
                         │  cleanup-worker (expire temporary memories)  │
                         └──────────────────────┬───────────────────────┘
                                                │ asyncpg
                                                ▼
                         ┌──────────────────────────────────────────────┐
                         │   PostgreSQL 16 + pgvector (HNSW index)      │
                         └──────────────────────────────────────────────┘
```

### Request lifecycle

```
POST /api/v1/conversations/{id}/send
  1. get_current_user                       JWT -> user row (bcrypt not re-checked per request)
  2. Load user preferences + child-channel safety check
  3. Embed the newest user message          (hash / OpenAI / Google embedder)
  4. Retrieve relevant memories             pgvector similarity search + rerank
  5. Assemble context                       recent turns (budgeted) + memories + preferences
  6. Build system message                   persona + guardrails + memory-use rules + timestamp
  7. Generate reply                         LLMGateway (echo | LangChain providers)
  8. Record both turns                      ConversationTurn rows (user + assistant)
  9. Enqueue memory extraction              async worker extracts candidates & stores memories
 10. Return reply + memory ids used
```

---

## Project Structure

```text
AI-Friend/P.O.C/
├── app/
│   ├── main.py                     # app factory, lifespan, CORS, middleware
│   ├── api/
│   │   ├── router.py               # central route registration
│   │   ├── deps.py                 # shared dependencies (auth, rate limit)
│   │   ├── schemas.py              # pydantic request/response models
│   │   └── routes/
│   │       ├── auth.py             # register / login / me
│   │       ├── users.py            # me profile, delete all user data
│   │       ├── preferences.py      # get / patch preferences
│   │       ├── memories.py         # list / patch / delete memories
│   │       ├── conversations.py    # CRUD + send message
│   │       ├── demo.py             # one-click demo bootstrap
│   │       └── health.py           # service health
│   ├── core/
│   │   ├── config.py               # pydantic-settings, .env
│   │   ├── personality.py          # persona, guardrails, memory-use rules
│   │   ├── security.py             # jwt encode/decode, password hashing
│   │   ├── rate_limit.py           # sliding-window in-memory limiter
│   │   ├── logging_setup.py        # structured console logging
│   │   ├── time.py                 # app timezone helpers
│   │   └── retry.py                # with_retry + is_transient_error
│   ├── auth/
│   │   ├── service.py              # registration, login, token creation
│   │   └── dependencies.py         # get_current_user
│   ├── users/
│   │   └── service.py              # user profile CRUD, data wipe
│   ├── conversations/
│   │   └── service.py              # send-message orchestration
│   ├── context/
│   │   └── service.py              # context assembly, system prompt
│   ├── memory/
│   │   ├── extraction.py           # LLM-driven memory extraction
│   │   ├── retrieval.py            # RAG retrieval helpers
│   │   └── service.py              # memory list/patch/delete
│   ├── llm/
│   │   ├── gateway.py              # LLMGateway: echo + LangChain
│   │   └── embeddings.py           # Hash/OpenAI/Google embedders
│   ├── db/
│   │   ├── base.py                 # DeclarativeBase + naming conventions
│   │   ├── models.py               # ORM models + HNSW index
│   │   ├── session.py              # async engine/session factory
│   │   └── repositories.py         # typed data-access functions
│   └── workers/
│       └── queue.py                # asyncio worker: memory + cleanup
├── tests/                          # pytest suite (48 tests)
├── scripts/
│   └── chat_cli.py                 # interactive terminal client
├── docker/
│   ├── entrypoint.sh               # wait -> migrate -> verify -> uvicorn
│   └── check_tables.py             # schema sanity check
├── alembic/
│   ├── env.py                      # async migration environment
│   └── versions/0001_initial.py    # initial schema incl. vector ext + HNSW
├── Dockerfile
├── docker-compose.yml
├── start.ps1 / start.sh            # compose wrappers
├── .env.example                    # documented configuration template
├── pyproject.toml
├── .dockerignore                   # keep images lean
└── README.md
```

---

## API Layer

### Server bootstrap (`app/main.py`)

- `create_app()` builds the FastAPI app, mounts middleware (client data, CORS with
  `allow_origins=["*"]`, request logging), includes route prefixes, and registers a
  **lifespan** that starts the background worker when `worker_enabled=true`.
- Static `GET /demo` serves an HTML page that calls the demo bootstrap API.

### Endpoints

| Method | Path                                    | Auth  | Description                                    |
| ------ | --------------------------------------- | ----- | ---------------------------------------------- |
| GET    | `/api/v1/health`                        | no    | Service health probe                           |
| POST   | `/api/v1/auth/register`                 | no    | Create account (name, email, password)         |
| POST   | `/api/v1/auth/login`                    | no    | Login -> `access_token`                        |
| GET    | `/api/v1/auth/me`                       | yes   | Current user profile                           |
| GET    | `/api/v1/users/me`                      | yes   | Current user profile (preferences incl.)       |
| DELETE | `/api/v1/users/me/data`                 | yes   | Wipe all user data (GDPR-style)                |
| POST   | `/api/v1/conversations`                 | yes   | Create conversation                            |
| GET    | `/api/v1/conversations`                 | yes   | List conversations (newest first)              |
| GET    | `/api/v1/conversations/{id}`            | yes   | Conversation detail + turns                    |
| POST   | `/api/v1/conversations/{id}/send`       | yes   | Send a message, get an AI reply                |
| GET    | `/api/v1/memories`                      | yes   | List user memories (active only)               |
| PATCH  | `/api/v1/memories/{memory_id}`          | yes   | Update memory (creates a version)              |
| DELETE | `/api/v1/memories/{memory_id}`          | yes   | Delete memory (soft delete)                    |
| GET    | `/api/v1/preferences`                   | yes   | Get preferences (channels, model, ...)         |
| PATCH  | `/api/v1/preferences`                   | yes   | Update preferences (partial)                   |
| POST   | `/api/v1/demo/start`                    | no    | Bootstrap demo identity + fixed conversation   |
| GET    | `/demo`                                 | no    | Browser demo UI (static HTML)                  |

- All endpoints live under the `/api/v1` prefix; interactive docs are served at `/docs` and
  OpenAPI JSON at `/openapi.json`.
- **Error style**: HTTP 401 for invalid/expired credentials, 400 for validation failures,
  409 for conflicting email registration, 404 for missing resources, 429 when rate-limited.

---

## Conversation System

### Data model

- `Conversation` — id, owner user, title, created/updated timestamps.
- `ConversationTurn` — conversation id, `turn_index` (monotonic per conversation via
  `next_turn_index`), speaker (`user` | `ai`, enforced by a DB check constraint), content,
  timestamps.
- Conversations are owned by a user; all repository queries filter by `user_id`, so users
  never see each other's chat history.

### Sending a message (`app/conversations/service.py`)

`send_message` validates ownership, then:

1. Loads user preferences (channel config, model selection, child-channel flag).
2. **Child-channel guard**: if the conversation is flagged as a child/parent-facing channel,
   messages hitting protected topics are answered with a fixed refusal turn instead of being
   sent to the model.
3. Embeds the newest user message and retrieves top relevant memories (see Memory System).
4. Assembles the conversation context (budgeted recent turns + retrieved memories +
   preferences) and builds the persona-driven system message (see Context Assembly).
5. Calls the configured `LLMGateway` to generate the assistant reply.
6. Stores both turns with consecutive `turn_index` values.
7. Enqueues a background extraction job for the new turn pair; the replay of extraction
   happens on the worker, so the API response stays fast.
8. Returns the reply plus the ids of memories that were used in generation.

A final safety desync guard: if the model returned no usable content, a generic fallback
reply is returned so the user never sees an empty turn.

---

## Context Assembly (`app/context/service.py`)

Before every generation the backend assembles a compact, token-aware context:

1. **Inputs**: user preferences, retrieved memories (sensitive ones filtered out — defense in
   depth on top of retrieval), the memory-block timestamps resolved from each memory's
   source turn, and the last `context_recent_turns` (default 20) conversation turns.
2. **System prompt**: `build_system_message` composes — in order — the current moment
   (`Current date and time: <ISO-8601 with offset> (<TZ name>)`, e.g.
   `2026-08-17T14:32:00+00:00 (UTC)`) so the model always knows what "now" is, the core
   personality (SYSTEM_PROMPT), a one-line voice profile from `PERSONA_PROFILE`, the
   behavioral guardrails, the user's preferences as JSON, the potentially relevant memories
   (each rendered as `- (type) content (from YYYY-MM-DD, N ago)` under `MEMORY_USE_RULES`),
   and a conversation-state block (see below).
3. **Budget pruning** against one total budget, `context_max_tokens` (default 6000):
   `estimate_tokens` counts 1 token per 4 characters (`max(1, len // 4)`).
   - Priority 1–2: keep the system block and the newest turns; pop the **oldest** turns
     until the budget fits (the newest messages always win).
   - Priority 3: if still over, drop the **preferences block**.
   - Priority 4: trim the **least-relevant memories** from the tail; the current user
     message is never dropped.
4. **Conversation state**: `infer_conversation_state` classifies the latest utterance via
   `_looks_like_question` (trailing `?`/`？` or a leading question-starter word), marks short
   messages (≤ 30 chars), detects whether the previous AI reply ended with a question, and
   derives the conversation stage (`first message of the conversation` / `early
   conversation` / `ongoing conversation`). These signals feed the memory-use rules — e.g.,
   in a follow-up question turn, the model is steered to lean on stored facts instead of
   guessing.

### Persona & guardrails (`app/core/personality.py`)

The companion identity is defined in `PERSONA_PROFILE` (traits, values, communication style),
`SYSTEM_PROMPT`, `BEHAVIORAL_GUARDRAILS` (stay supportive, respect boundaries, protect
privacy), and `MEMORY_USE_RULES` (when to prefer stored facts over guesses, when to stop and
ask). These constants are intended to be tunable without touching code.

---

## Time Handling (`app/core/time.py`)

- `app_timezone` (default `Asia/Kolkata` in code; `.env.example` documents `APP_TIMEZONE=UTC`
  — pick one for the deployment, they are mutually exclusive by configuration alone) drives
  `app_tzinfo()`.
- `now_local()` returns the current time in the app timezone; `format_datetime` renders it as
  ISO-8601 with the UTC offset (used for the system-prompt timestamp and memory extraction
  transcripts).

---

## Memory System

### Storage model

- `Memory` — user, `content`, `memory_type` (`working` | `short_term` | `episodic` |
  `semantic` | `behavioral` | `entity_relationship` | `temporary` | `sensitive`),
  `confidence` (0.0–1.0), `sensitivity` (`normal` | `personal` | `sensitive`),
  `status` (`active` | `expired` | `deleted`), `source_turn_id` (the turn where the memory
  was extracted from), `valid_until` (expiry for temporary memories, else null),
  timestamps.
- `MemoryEmbedding` — one-to-one with `Memory`, holds the `vector(768)` embedding row.
- `MemoryVersion` — append-only history of every patch (old content, old type, changed by,
  changed at), visible to the user as a change log.

### Extraction (`app/memory/extraction.py`)

1. After each user-assistant turn pair, the worker asks the LLM to extract candidate
   memories from the **timestamped transcript** (`[{iso}] {speaker}: {content}` per turn).
2. The model returns a JSON list of `MemoryCandidate` objects (`content`, `type`,
   `confidence`, `sensitivity`, `valid_until`, `source_speaker`); parsing is lenient
   (JSON code fences stripped, array slice extracted, partial rows dropped).
3. **Normalization**: invalid `type` values fall back to `semantic`; invalid `sensitivity`
   to `normal`; `source_speaker` restricted to `user`/`ai`.
4. **Filtering**: candidates below `MIN_CONFIDENCE = 0.4` are skipped.
5. **Deduplication**: each candidate is embedded first; if an active memory with cosine
   similarity ≥ `memory_dedup_threshold` (0.92) exists, the candidate is skipped (the
   existing memory is not overwritten by extraction).
6. `temporary` candidates get `valid_until` parsed from the model (or `+30 days` by
   default); other types never expire.
7. `source_speaker` maps to the matching turn id (falling back to the user's turn, then the
   last turn). Extraction failures are logged and the job exits gracefully, never failing
   the API request that enqueued it.

### Retrieval (RAG, `app/memory/retrieval.py` + `repositories.retrieve_similar_memories`)

1. The user's newest message is embedded with the configured embedder (hash / OpenAI /
   Google).
2. pgvector nearest-neighbor search pulls `top_k * 3` candidate memories (HNSW index),
   excluding `deleted`/`expired` states, temporary memories past `valid_until`, and
   `sensitive`-sensitivity memories (`include_sensitive=False` by default).
3. Candidates are filtered to `similarity >= memory_retrieval_threshold` (0.35), then
   **reranked** with `score = 0.7 * similarity + 0.3 * confidence`.
4. The top `memory_retrieval_top_k` (default 8) memories are returned for context assembly;
   `app/context/service.py` re-filters sensitive entries as defense in depth.

### Patching & versioning (`app/memory/service.py`)

`PATCH /api/v1/memories/{id}` validates ownership, applies partial updates (content, type,
confidence, status), **recomputes and upserts the embedding** when content changes, and
writes a `MemoryVersion` entry describing before/after. `DELETE` is a soft delete;
deleting a conversation answers to `DELETE /api/v1/users/me/data` as a full user wipe.

### List behavior

`GET /api/v1/memories` returns only `active` memories (and supports `memory_type` /
`include_inactive` filters), sorted newest first.

---

## Embeddings (`app/llm/embeddings.py`)

- The embedder is chosen by `EMBEDDING_PROVIDER`:
  - `hash` **[implemented, default]** — deterministic local hashing-based embeddings, no
    external API needed (for development and CI).
  - `openai` — `text-embedding-3-small` via OpenAI, requires `LLM_API_KEY`.
  - `google` — Google `gemini-embedding` models via `google_genai`.
- `embedding_dim` (default `768`) must match the `vector(768)` column and the HNSW index.
- Each embedder holds configured `retry_attempts` / `retry_base_delay` and wraps its network
  calls with `with_retry` (see Reliability).

---

## LLM Gateway (`app/llm/gateway.py`)

`LLMGateway` is the single seam between the app and model providers:

- **EchoGateway** — deterministic mock that answers from the context (used in tests, demo,
  and as a no-network fallback). The demo and test suites pair it with the hash embedder.
- **LangChainGateway** — wraps LangChain 1.x `init_chat_model(model_provider=...,
  model=...)` with `LLM_PROVIDER` passed verbatim as the provider name (`google_genai`,
  `openai`, `anthropic`). Provider-specific output-token field names are mapped
  (`google_genai -> max_output_tokens`); other providers use their native key.
- Every gateway call goes through the shared retry helper, and model output is normalized
  (`messages_to_langchain`, `content_to_text`, `clean_json_output`) before parsing.
- `MEMORY_EXTRACTION_SYSTEM_PROMPT` in this module drives the structured memory extraction
  prompt used by the worker.

---

## Database Architecture

- **PostgreSQL 16 + pgvector**; the initial Alembic revision (`0001_initial`) creates the
  `vector` and `pgcrypto` extensions, all tables, indexes, and the HNSW index
  (`vector_cosine_ops`) on `memory_embeddings.embedding` (HNSW to keep similarity search fast
  even at scale).
- **Alembic `env.py`** is async (uses the app's async engine and settings), so migrations
  work without a sync driver.
- Sessions are async (`AsyncSession`); repositories in `app/db/repositories.py` provide
  typed functions (user CRUD, conversation + turn management, memory CRUD, embedding
  upserts, similarity search, memory versioning, temporary expiry, preference CRUD).

---

## Background Jobs (`app/workers/queue.py`)

An in-process `asyncio` worker (started in the app lifespan when `worker_enabled=true`)
runs two jobs:

| Job              | Trigger                             | Work                                                    |
| ---------------- | ----------------------------------- | ------------------------------------------------------- |
| memory-worker    | Per extracted turn pair             | Runs LLM extraction, stores candidate memories         |
| cleanup-worker   | Every 600 seconds                   | Bulk-expires temporary memories past `valid_until` |

No external broker: the queue lives inside the API process. This keeps deployment trivial
(one container) and is the deliberate trade-off discussed in Limitations.

---

## Configuration (`app/core/config.py`, `.env.example`)

All settings are read from environment variables (`.env`), with sensible defaults. The
environment variable name is the upper-cased field name (pydantic-settings):

| Variable                  | Default                                            | Purpose                                   |
| ------------------------- | -------------------------------------------------- | ----------------------------------------- |
| `APP_NAME`                | `AI Friend Backend`                                | API branding                              |
| `ENVIRONMENT`             | `development`                                      | Runtime environment label                 |
| `DEBUG`                   | `false`                                            | FastAPI debug mode                        |
| `APP_TIMEZONE`            | `Asia/Kolkata` (code) / `UTC` (`.env.example`)     | App-local "now" for prompts/extraction    |
| `DATABASE_URL`            | `postgresql+asyncpg://postgres:postgres@localhost:5434/aifriend` | Async Postgres DSN          |
| `JWT_SECRET`              | dev-only default                                   | Token signing — set a long random value   |
| `JWT_ALGORITHM`           | `HS256`                                            | Token signing algorithm                   |
| `JWT_EXPIRE_MINUTES`      | `10080` (7 days)                                   | Access-token lifetime                     |
| `RATE_LIMIT_PER_MINUTE`   | `60`                                               | Requests per client per minute            |
| `LLM_PROVIDER`            | `echo`                                             | `google_genai` \| `openai` \| `anthropic` |
| `LLM_MODEL`               | `gpt-4o-mini`                                      | Model name passed to `init_chat_model`    |
| `LLM_MAX_TOKENS`          | `512`                                              | Max output tokens per reply               |
| `LLM_TEMPERATURE`         | `0.7`                                              | Generation temperature                    |
| `LLM_BASE_URL`            | `https://api.openai.com/v1`                        | OpenAI-compatible base URL                |
| `EMBEDDING_PROVIDER`      | `hash`                                             | `hash` \| `openai` \| `google`            |
| `EMBEDDING_MODEL`         | `text-embedding-3-small`                           | Embedding model name                      |
| `EMBEDDING_DIM`           | `768`                                              | Must match `vector(768)`                  |
| `CONTEXT_RECENT_TURNS`    | `20`                                               | Turns loaded for context assembly         |
| `CONTEXT_MAX_TOKENS`      | `6000`                                             | Total context budget (pruning)            |
| `MEMORY_RETRIEVAL_TOP_K`  | `8`                                                | Memories injected into context            |
| `MEMORY_RETRIEVAL_THRESHOLD` | `0.35`                                           | Min cosine similarity for RAG             |
| `MEMORY_DEDUP_THRESHOLD`  | `0.92`                                             | Extraction dedup similarity               |
| `RETRY_ATTEMPTS`          | `3`                                                | Retry policy (see Reliability)            |
| `RETRY_BASE_DELAY`        | `0.5`                                              | Initial backoff seconds                   |
| `WORKER_ENABLED`          | `true`                                             | Start background worker in lifespan       |
| `DEMO_MODE`               | `true`                                             | Enable one-click demo bootstrap           |
| `DEMO_USER_EMAIL`         | `demo@aifriend-demo.dev`                           | Demo identity                             |

Provider secrets live in the same `.env`: `LLM_API_KEY`, `ANTHROPIC_BASE_URL`,
`ANTHROPIC_API_KEY`, `GOOGLE_BASE_URL`, `GOOGLE_API_KEY`.

---

## Reliability (`app/core/retry.py`)

- `with_retry(operation, *, name, attempts, base_delay, max_delay=8.0)` runs an async
  operation with exponential backoff; `attempts` and `base_delay` come from configuration.
- `is_transient_error(exc)` classifies failures as retryable: HTTP status codes
  `{408, 425, 429, 500, 502, 503, 504}`, httpx transport/timeout errors, and raw
  `OSError` subclasses (network). It inspects exception objects duck-typed (`status_code` /
  `status` / `code` / `response`) so it works across httpx and provider SDKs without
  importing provider-internal exception classes.
- The LLM gateway and every embedder are wrapped with `with_retry`; the CLI client
  (`scripts/chat_cli.py`) additionally re-asks before resending a message that failed with a
  transient error, so a flaky network never silently loses a user message.

---

## Security

- Passwords: bcrypt hashing at registration; login compares with constant-time-aware
  verification.
- Tokens: JWT `HS256` signed with `JWT_SECRET`; every protected route resolves the user via
  `get_current_user` (decodes + validates expiry, loads the user row).
- **Per-user isolation**: conversation, memory, preference, and user-data repositories all
  filter by the authenticated user id — no cross-user data access paths.
- Ownership checks: conversation endpoints 404 for foreign ids; memory patch/delete enforce
  ownership; data-wipe deletes only the caller's rows.
- Rate limiting: per-client sliding window (in-memory) over all API endpoints.
- Child-channel guardrails in `send_message` for protected topics.
- Passwords are never returned; tokens are bearer-only; no secrets exist in the repository
  (`.env.example` only).

---

## Design Decisions

- **One container, one process**: migrations, API, and worker share the container and the
  lifespan; operations are trivial (`docker compose up`). Worker scale-out is a planned
  evolution, not today's constraint.
- **Echo + hash defaults**: out of the box the stack runs fully offline — `LLM_PROVIDER=echo`
  and `EMBEDDING_PROVIDER=hash` — which powers the demo and the test suite without API keys.
- **Versioned memories**: patches create `MemoryVersion` rows instead of silently mutating
  history, because a companion's memory is user-facing data.
- **Lenient extraction parsing**: candidate memories are parsed defensively (fenced JSON,
  partial rows) since LLM output is not guaranteed; low-confidence rows are dropped before
  they reach the database.
- **Retry classification duck-tied, not import-tied**: transient-error detection works
  across SDK versions without fragile imports of library exception classes (langchain-core
  1.5 removed/relocated several exceptions; the retry layer is immune to that).
- **Sensitive memories are never used in RAG context**, only stored metadata.

---

## Limitations (Known, Deliberate)

- In-memory rate limiting and in-process worker queue are per-instance, not multi-instance:
  a horizontal scale-out (multiple API replicas) would fragment rate limits and memory
  extraction jobs. Supported today by design for single-instance deployments.
- `EMBEDDING_PROVIDER=hash` is for development/testing only — it does not carry semantic
  meaning; switch to `openai` or `google` for production semantics.
- `JWT_SECRET` needs a strong random value in production; a short dev secret triggers a
  startup warning.
- Vector index is HNSW on `vector(768)`; reindexing after large bulk imports is a manual
  maintenance step.
- Temporary-memory expiry is a background job (up to 600s granularity), not an exact
  time-based trigger.

---

## Planned / Future Work

- Background queue extraction **fault tolerance** — retry payload storage (the current
  in-process queue loses queued extractions on restart).
- Scaling out worker/API processes (external queue broker, shared rate-limit store).
- Image/attachment handling in conversations.
- Fine-grained memory read/write permissions and per-memory visibility controls.
- Conversation export; search across all memories; semantic de-duplication sweep.
- Multi-language persona/guardrail configuration.

---

## Development Guidelines

- **Environment**: copy `.env.example` to `.env`; never commit `.env`.
- **Adding a dependency**: declare it in `pyproject.toml`; the Docker image installs from it.
- **Schema changes**: always via Alembic — `alembic revision --autogenerate`, then review the
  generated revision before applying.
- **Code conventions**: async-first, typed (`pyright`/mypy-friendly signatures),
  repositories for data access, services for business logic, no ORM usage inside route
  handlers.
- **Worker jobs**: new background work goes into `app/workers/queue.py` jobs (or the planned
  external queue).

---

## Running

### Docker (recommended)

```powershell
Copy-Item .env.example .env
docker compose up -d --build
```

- API: `http://localhost:8010` (docs `/docs`, demo `/demo`)
- Postgres: `localhost:5434` (inside the compose network the API uses
  `postgresql+asyncpg://postgres:postgres@db:5432/aifriend`)
- Health: `http://localhost:8010/api/v1/health`
- Logs: `docker compose logs -f api`
- Stop: `docker compose down` (add `-v` to also drop volumes)

The container entrypoint waits for Postgres (30 × 1s ping attempts), runs
`alembic upgrade head`, verifies tables exist, and only then starts uvicorn — so a fresh
`up` boots cleanly with no manual steps.

### Local (no Docker)

```bash
# create DB (Postgres + pgvector) and point DATABASE_URL at it
alembic upgrade head
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### Chat CLI

```bash
python scripts/chat_cli.py            # interactive REPL, uses http://localhost:8010
```

---

## Testing

```bash
docker compose up -d db               # tests need a live Postgres
python -m pytest                      # 48 tests
```

Design notes:

- `tests/conftest.py` pins a hermetic configuration: `LLM_PROVIDER=echo`,
  `EMBEDDING_PROVIDER=hash`, `WORKER_ENABLED=false`, high rate limits, and a dedicated
  `aifriend_test` database (created automatically if missing via `ensure_test_db`).
- Tests drive the app through `httpx` ASGI transport (no sockets) and register real users
  per test via the register/login helpers; third-party SDKs are mocked (see
  `test_providers.py`).
- Coverage spans auth, conversations (incl. the send-message pipeline, ownership, budget
  pruning), memory CRUD/versioning/expiry, context assembly, demo bootstrap, providers,
  and the retry machinery.

---

## Troubleshooting

| Symptom                                        | Fix                                                                          |
| ---------------------------------------------- | --------------------------------------------------------------------------- |
| API won't start; entrypoint retries DB         | Postgres not up yet — entrypoint already waits 30s; check `docker compose logs db` |
| `vector` extension errors                      | Confirm image `pgvector/pgvector:pg16`; ensure migrations ran (`alembic upgrade head`) |
| 768-dimension mismatch                         | Keep `EMBEDDING_DIM` aligned with the `vector(768)` column                    |
| `agent did not produce output`                 | Switch `LLM_PROVIDER` to a real provider; verify API keys in `.env`           |
| JWT warning at startup                         | Set a strong `JWT_SECRET` (e.g. `python -c "import secrets; print(secrets.token_urlsafe(48))"`) |
| 429s during tests                              | Tests already raise limits; for manual testing raise `RATE_LIMIT_PER_MINUTE` |
| Memory search returns nothing                  | Verify embeddings: retrieve memories via API, check `memory_embeddings` rows; raise similarity threshold only if needed |

---

*Companion for the long run — memory you can see, patch, and trust.*