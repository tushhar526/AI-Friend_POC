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
- **LLM layer**: Provider-agnostic chat models behind a two-layer seam: the
  `LLMManager` composition root (`app/llm/manager.py`, the only module importing
  langchain vendor SDKs: openai / anthropic / google / ollama) and a
  prompting/parsing gateway (`app/llm/gateway.py`), with a pluggable embedder
  abstraction (hash-based mock, OpenAI, Google).
- **Audio modalities**: pluggable Speech-to-Text and Text-to-Speech providers
  (`app/audio/`) — STT turns audio into text for the existing conversation pipeline,
  TTS turns replies back into audio. Voice is an input/output layer, never a separate
  conversation system.
- **Memory system**: per-message extraction of candidate memories (with confidence scoring,
  deduplication, versioning, and RAG retrieval — pgvector by default, Milvus or an
  in-memory mock behind the `VectorStore` interface).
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
| LLM access       | Pluggable providers (Gemini, OpenAI, Anthropic, echo) via `app/llm`  |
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
│      Memory system      │      LLM layer        │
                         │  extraction (JSON      │  providers: echo /    │
                         │  candidates, dedup)    │  openai / anthropic /  │
                         │  retrieval (RAG,       │  gemini (no SDKs in   │
                         │  reranking) · patch    │  business logic)      │
                         │  (versioned)           │  gateway: prompts,    │
                         │  vector store:         │  parsing, key mapping │
                         │  pgvector / mock/      │  embeddings: hash /   │
                         │  milvus                │  OpenAI / Google      │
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
POST /api/v1/conversations/{id}/messages
  1. get_current_user                       JWT -> user row (bcrypt not re-checked per request)
  2. Load user preferences + child-channel safety check
  3. Embed the newest user message          (hash / OpenAI / Google embedder)
  4. Retrieve relevant memories             vector store (pgvector | mock | milvus) + rerank
  5. Assemble context                       recent turns (budgeted) + memories + preferences
  6. Build system message                   persona + guardrails + memory-use rules + timestamp
  7. Generate reply                         LLM gateway (echo | openai | anthropic | gemini)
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
│   │   ├── errors.py               # ProviderError hierarchy (LLM/embeddings/vector/queue/audio)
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
│   ├── audio/
│   │   ├── base.py                 # STTProvider / TTSProvider + result types
│   │   ├── stt.py                  # STT registry + get_stt_provider()
│   │   ├── tts.py                  # TTS registry + get_tts_provider()
│   │   ├── service.py              # transcribe_audio / synthesize_speech
│   │   ├── validation.py           # upload validation + format sniffing
│   │   ├── exceptions.py           # audio error hierarchy
│   │   └── providers/              # mock | openai STT, mock | coqui TTS
│   ├── memory/
│   │   ├── extraction.py           # LLM-driven memory extraction
│   │   ├── retrieval.py            # RAG retrieval helpers
│   │   └── service.py              # memory list/patch/delete
│   ├── llm/
│   │   ├── manager.py              # LLMManager (langchain-backed) + invoke_llm + llm_semaphore
│   │   ├── gateway.py              # LLMGateway + ProviderGateway + get_gateway
│   │   └── embeddings.py           # Hash/OpenAI/Google embedders + get_embedder()
│   ├── vector/
│   │   ├── base.py                 # VectorStore ABC + records/results
│   │   ├── factory.py              # store registry + get_vector_store()
│   │   └── providers/              # pgvector | mock | milvus
│   ├── db/
│   │   ├── base.py                 # DeclarativeBase + naming conventions
│   │   ├── models.py               # ORM models + HNSW index
│   │   ├── session.py              # async engine/session factory
│   │   └── repositories.py         # typed data-access functions
│   └── workers/
│       └── queue.py                # asyncio worker: memory + cleanup
├── tests/                          # pytest suite (123 tests)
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
| POST   | `/api/v1/conversations/{id}/messages`  | yes   | Send a message, get an AI reply                |
| POST   | `/api/v1/audio/transcribe`             | yes   | STT: upload audio (multipart) -> transcript    |
| POST   | `/api/v1/audio/synthesize`             | yes   | TTS: JSON `{text}` -> audio response           |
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

`send_message` validates ownership and active status, then:

1. Persists the user turn via `next_turn_index`; a conversation without a title inherits one
   from the first message prefix.
2. `assemble_context` loads preferences, retrieves relevant memories for the newest user
   message (embedding it via the configured embedder), loads the recent-turn window, infers
   conversation state, and budgets the system block (see Context Assembly).
3. The configured `LLMGateway` generates the assistant reply.
4. The AI turn is persisted with the next `turn_index`.
5. Memory extraction for the turn pair is enqueued on the background worker — the API
   response does not wait for it.
6. Both turns plus the ids of the memories used in generation are returned to the client.

Because voice flows through the same entry point (`STT -> text -> send_message`), text and
voice conversations share the identical context, memory, personality, and LLM pipeline.

---

## Context Assembly (`app/context/service.py`)

Before every generation the backend assembles a compact, token-aware context:

1. **Inputs**: user preferences, retrieved memories (sensitive ones filtered out — defense in
   depth on top of retrieval), the memory-block timestamps resolved from each memory's
   source turn, and the last `context_recent_turns` (default 20) conversation turns.
2. **System prompt**: `build_system_message` composes — in order — the current moment
   (`Current date and time: <ISO-8601 with offset> (<TZ name>)`, e.g.
   `2026-08-17T14:32:00+00:00 (UTC)`) so the model always knows what "now" is, the
   all-in-one persona and behavioral contract (`SYSTEM_PROMPT`), the user's preferences as
   JSON, the potentially relevant memories (each rendered as
   `- (type) content (from YYYY-MM-DD, N ago)`), and a conversation-state block (see
   below).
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

### Persona (`app/core/personality.py`)

`SYSTEM_PROMPT` is the single behavioral contract: core identity, conversational style
(follow the user's lead, natural presence over engagement), knowledge display discipline,
helpfulness, memory behavior (use memory implicitly, never announce it, never invent), and
uncertainty handling. Earlier separate constants (`PERSONA_PROFILE`, `BEHAVIORAL_GUARDRAILS`,
`MEMORY_USE_RULES`) were merged into this one prompt; it is tunable without touching code.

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

### Retrieval (RAG, `app/memory/retrieval.py` + `app/vector`)

1. The user's newest message is embedded with the configured embedder (hash /
   OpenAI / Google).
2. The configured vector store (`pgvector` by default, or `mock`/`milvus`)
   pulls `top_k * 3` candidate ids by cosine similarity, applying ownership and
   validity filters server-side where it can.
3. The `Memory` rows are fetched by id and re-validated (ownership, active
   status, temporal validity, `sensitivity != 'sensitive'` unless
   `include_sensitive=True`) — defense in depth.
4. Candidates are filtered to `similarity >= memory_retrieval_threshold`
   (0.35), then **reranked** with `score = 0.7 * similarity + 0.3 * confidence`.
5. The top `memory_retrieval_top_k` (default 8) memories are returned for
   context assembly; `app/context/service.py` re-filters sensitive entries as
   defense in depth.

### Patching & versioning (`app/memory/service.py`)

`PATCH /api/v1/memories/{id}` validates ownership, applies partial updates (content, type,
confidence, status), **recomputes and upserts the embedding** when content changes, and
writes a `MemoryVersion` entry describing before/after. `DELETE /api/v1/memories/{id}` is a
soft delete; `DELETE /api/v1/users/me/data` performs the full per-user data wipe.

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

Two seams isolate business logic from model vendors:

- **`LLMManager`** (`app/llm/manager.py`) — the composition root that builds
  langchain chat models (openai / anthropic / google / ollama). It is the only
  module that imports third-party LLM SDKs.
- **`LLMGateway`** (`gateway.py`) — holds all prompting/parsing business
  logic: the `MEMORY_EXTRACTION_SYSTEM_PROMPT`, `clean_json_output`, and
  `ProviderGateway`, which delegates to `llm_manager` and runs extraction at
  temperature 0.2 with output validation (invalid JSON degrades to `"[]"`).
- `get_gateway()` returns a `ProviderGateway` over `llm_manager` (the cached
  `LLMManager` composition root in `app/llm/manager.py`). Third-party LLM SDKs
  are confined to `manager.py`; `gateway.py` holds only prompt/parsing logic.
- Every outbound LLM call goes through `invoke_llm` (`asyncio.Semaphore`
  bounded by `LLM_CONCURRENCY_LIMIT`) and the embedders use the shared retry
  helper (`app/core/retry.py`).

---

## Audio Modalities (STT / TTS)

**Voice is a modality, not a separate conversation system.** STT produces text, the existing
conversation system processes that text (same context, memory, personality, and LLM), and
TTS converts the reply back into audio:

```
Voice Input -> STT -> Text -> Conversation -> Context -> Memory -> LLM -> Text -> TTS -> Voice Output
```

### Provider abstractions (`app/audio/base.py`)

The application depends only on two interfaces:

- `STTProvider.transcribe(audio: bytes, *, content_type, language) -> STTResult`
  (`transcript`, `language`, optional `duration`/`confidence`)
- `TTSProvider.synthesize(text: str, *, language) -> TTSResult`
  (`audio` bytes, `content_type`, optional `format`/`duration`)

No provider-specific objects, request formats, or SDK types cross these boundaries.

### Providers (`app/audio/providers/`)

One registry per modality (mirroring `app/llm/embeddings.py`), selected via configuration:

| Modality | Provider | Notes                                                        |
| -------- | -------- | ------------------------------------------------------------ |
| STT      | `mock`   | Deterministic offline stub (`STT_PROVIDER=mock`, default)    |
| STT      | `openai` | OpenAI-compatible `POST {STT_BASE_URL}/audio/transcriptions` (multipart), retried via `with_retry`; 401 -> authentication error |
| STT      | `google` | Gemini `:generateContent` with inline audio; model from `STT_MODEL`, key from `GOOGLE_API_KEY`; 401/403 -> authentication error |
| TTS      | `mock`   | Deterministic offline stub                                    |
| TTS      | `coqui`  | Local Coqui neural TTS (no API key, no internet at runtime); model from `TTS_MODEL`, device from `TTS_DEVICE` |

- The Coqui provider is the only module that imports `TTS`. Its synchronous
  load/inference runs via `asyncio.to_thread` (never blocking the event loop), the
  model is loaded lazily on first use and reused afterwards, and the waveform is
  encoded in-memory as WAV — **no audio is ever written to disk**. Concurrent
  synthesis is serialized behind an `asyncio.Lock` so a local model is not thrashed.
- `get_stt_provider()` / `get_tts_provider()` are the single factory points; unknown
  providers raise `ValueError` listing the valid names, exactly like the LLM/embedding
  registries.
- Error translation happens in `app/audio/service.py`: provider failures become
  `AudioError` subclasses (400/413/415/502), the real cause is logged, and raw provider
  stack traces or credentials never reach API clients.

### Endpoints

| Method | Path                          | Request                        | Response                              |
| ------ | ----------------------------- | ------------------------------ | ------------------------------------- |
| POST   | `/api/v1/audio/transcribe`    | multipart: `audio` file (+ optional `language` form field) | JSON `TranscribeResponse` |
| POST   | `/api/v1/audio/synthesize`    | JSON `{"text": ..., "language": ...}` | audio bytes with correct `Content-Type` (e.g. `audio/wav` from Coqui, `audio/mpeg` from mock) |

Upload validation (`app/audio/validation.py`): empty payloads (400), size over
`AUDIO_MAX_UPLOAD_BYTES` (413, enforced while reading), and unknown formats (415) are
rejected *before* any provider is contacted. The client MIME type is not trusted blindly —
magic bytes (RIFF/WAVE, OggS, ID3/MPEG frames, EBML, ftyp) are sniffed first, with the
declared type used only as a fallback. Both endpoints require auth and are rate-limited per
user.

### Coqui TTS setup

`TTS_PROVIDER=coqui` (default) synthesizes fully locally — no API key and no internet at
runtime. One-time setup:

```
pip install ".[coqui]"        # or: uv sync --extra coqui
```

This installs the maintained `coqui-tts` fork (import name stays `TTS`) including torch —
expect roughly 2 GB of disk with CPU wheels. On first synthesis the model named by
`TTS_MODEL` (default `tts_models/en/vits/vits`) is downloaded from the Coqui model zoo and
cached on disk; afterwards everything runs offline.

Configuration:

- `TTS_MODEL` — any model-zoo name; switching models is a `.env` edit only. Multilingual
  models receive `TTS_LANGUAGE` / per-request `language`; single-language models ignore it.
- `TTS_DEVICE` — `cpu` (safe default), `cuda`, or `auto` (CUDA when torch reports it,
  otherwise CPU; GPU is never a hard requirement).
- `TTS_SPEAKER` — optional speaker id for multi-speaker models.
- `TTS_OUTPUT_FORMAT` — only `wav` (16-bit mono PCM) is produced today; validated at
  provider construction.

The model loads lazily on the first request (not at app startup) and is reused forever;
synthesis runs on a worker thread and concurrent requests queue behind a lock rather than
overloading the local model. First-request latency includes model load + potential
download; later requests are inference-only. Because audio (both uploads and synthesized
output) is user data, nothing is persisted, transcripts are not logged, and the privacy
note below applies.

### Mock TTS

`TTS_PROVIDER=mock` returns deterministic fake bytes with zero dependencies — used for
tests, CI, and offline development (it is what `tests/conftest.py` pins).

### Google Gemini STT setup

`STT_PROVIDER=google` transcribes via the Gemini API (httpx against `GOOGLE_BASE_URL`,
same conventions as the Google embedding provider — no extra dependency). Example:

```
STT_PROVIDER=google
STT_MODEL=gemini-3.1-flash-lite
GOOGLE_API_KEY=...
```

The model name is never hardcoded in code — it is read from `STT_MODEL`, and the key is
shared with the Gemini LLM/embeddings (`GOOGLE_API_KEY`). Switching models is a `.env`
edit only; any Gemini model with audio input support works. Invalid keys return a
`ProviderAuthenticationError` (not retried); transient failures (429/5xx) are retried via
`with_retry`, and errors surface as 502 `SpeechToTextError` from the API.

### Replacing Coqui (or adding another TTS) later

Add a class implementing `TTSProvider` in `app/audio/providers/`, register it in
`_TTS_PROVIDERS` in `app/audio/tts.py`, and set `TTS_PROVIDER` — nothing else changes.
The conversation layer only ever calls `synthesize(text)`. The same applies to STT
providers via `_STT_PROVIDERS`. [Planned: a voice orchestration endpoint that composes
`transcribe -> conversation -> synthesize` in one call, and streaming audio output.]

### Privacy

Audio uploads and generated speech may leave the application's infrastructure whenever a
cloud STT provider is configured (`STT_PROVIDER=openai` sends audio to the configured
endpoint; `STT_PROVIDER=google` sends audio to the Gemini API). Both default TTS providers
are fully local: `mock` produces fake bytes and `coqui` runs a local model. No audio is
retained server-side in any case.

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
| `LLM_PROVIDER`            | `ollama`                                           | `openai` \| `anthropic` \| `google` \| `ollama` |
| `LLM_MODEL`               | `gpt-4o-mini`                                      | Model name passed to the chosen provider |
| `LLM_MAX_TOKENS`          | `512`                                              | Max output tokens per reply               |
| `LLM_TEMPERATURE`         | `0.7`                                              | Generation temperature                    |
| `LLM_CONCURRENCY_LIMIT`   | `8`                                               | Max concurrent LLM calls (`asyncio.Semaphore`) |
| `OLLAMA_MODEL`            | `llama3.1`                                         | Model for `LLM_PROVIDER=ollama`           |
| `OLLAMA_BASE_URL`         | `http://localhost:11434`                           | Ollama base URL                           |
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
| `STT_PROVIDER`            | `mock`                                             | `mock` \| `openai` \| `google` (see Audio Modalities) |
| `STT_MODEL`               | `whisper-1`                                        | STT model name (e.g. `gemini-3.1-flash-lite` for `google`) |
| `STT_BASE_URL`            | `https://api.openai.com/v1`                        | OpenAI-compatible transcriptions URL     |
| `STT_API_KEY`             | ``                                                 | OpenAI-compatible STT key (not stored anywhere) |
| `TTS_PROVIDER`            | `coqui`                                            | `coqui` \| `mock` (see Audio Modalities) |
| `TTS_MODEL`               | `tts_models/en/vits/vits`                          | Coqui model-zoo name (`TTS_PROVIDER=coqui`) |
| `TTS_LANGUAGE`            | `en`                                               | Default synthesis language (used by multilingual models) |
| `TTS_DEVICE`              | `cpu`                                              | `cpu` \| `cuda` \| `auto`                |
| `TTS_OUTPUT_FORMAT`       | `wav`                                              | Only `wav` is supported today            |
| `TTS_SPEAKER`             | ``                                                 | Optional speaker id (multi-speaker models) |
| `AUDIO_MAX_UPLOAD_BYTES`  | `10485760` (10 MB)                                 | STT upload size limit                    |
| `VECTOR_STORE_PROVIDER`   | `pgvector`                                         | `pgvector` \| `mock` \| `milvus` (see Vector Store) |
| `MILVUS_URI`              | `http://localhost:19530`                           | Milvus endpoint (when provider = milvus) |
| `MILVUS_TOKEN`            | ``                                                 | Milvus API token                         |
| `MILVUS_COLLECTION`       | `memories`                                         | Milvus collection name                   |
| `MILVUS_DIM`              | `768`                                              | Must match `EMBEDDING_DIM`               |
| `WORKER_ENABLED`          | `true`                                             | Start background worker in lifespan       |
| `DEMO_MODE`               | `true`                                             | Enable one-click demo bootstrap           |
| `DEMO_USER_EMAIL`         | `demo@aifriend-demo.dev`                           | Demo identity                             |

Provider secrets live in the same `.env`: `LLM_API_KEY`, `ANTHROPIC_BASE_URL`,
`ANTHROPIC_API_KEY`, `GOOGLE_BASE_URL`, `GOOGLE_API_KEY` (also used by
`STT_PROVIDER=google`), `STT_API_KEY`.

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
- Audio privacy: audio is user data — uploads are size/format-limited before reaching any
  provider, nothing is persisted, audio contents and transcripts are never logged, and no
  filesystem paths are exposed.
- Passwords are never returned; tokens are bearer-only; no secrets exist in the repository
  (`.env.example` only).

---

## Design Decisions

- **One container, one process**: migrations, API, and worker share the container and the
  lifespan; operations are trivial (`docker compose up`). Worker scale-out is a planned
  evolution, not today's constraint.
- **Hash + offline defaults**: the embedder defaults to the deterministic local `hash`
  provider (`EMBEDDING_PROVIDER=hash`) so the stack runs with no keys; the LLM defaults to
  `ollama` (or any configured provider) and tests inject a fake model via `llm_manager.set_override`.
- **Provider seam convention**: every third-party integration (chat, embeddings, vector
  store, STT, TTS, queue) is a small ABC + registry/factory + mock provider, selected by
  configuration and injected via `get_*` composition roots — one pattern everywhere, so
  swapping a provider is a `.env` change plus a provider class (see
  `docs/modules/vector/README.md#how-to-add-a-provider-e.g.-qdrant` for the recipe).
- **Versioned memories**: patches create `MemoryVersion` rows instead of silently mutating
  history, because a companion's memory is user-facing data.
- **Lenient extraction parsing**: candidate memories are parsed defensively (fenced JSON,
  partial rows) since LLM output is not guaranteed; low-confidence rows are dropped before
  they reach the database.
- **Retry classification duck-tied, not import-tied**: transient-error detection works
  across SDK versions without fragile imports of library exception classes (langchain-core
  1.5 removed/relocated several exceptions; the retry layer is immune to that).
- **Providers own their SDKs; business logic owns nothing**: the only modules that import
  third-party SDKs (langchain in `app/llm/manager.py`, Coqui TTS, pymilvus when
  installed) are the provider implementations. Everything else goes through the
  factory-selected interfaces (`LLMManager`/`LLMGateway`, `EmbeddingProvider`,
  `VectorStore`, `STTProvider`, `TTSProvider`) and the shared `ProviderError`
  hierarchy (`app/core/errors.py`).
- **Sensitive memories are never used in RAG context**, only stored metadata.
- **Voice as a modality**: STT and TTS are pure input/output wrappers around the existing
  conversation pipeline (`app/audio/`); the conversation layer never sees provider types.
  The Coqui provider offloads model load/inference via `asyncio.to_thread`, serializes
  concurrent synthesis behind an `asyncio.Lock`, and encodes into `BytesIO`, so synthesis
  neither blocks the event loop nor touches disk.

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
- Audio: `STT_PROVIDER=openai` requires `STT_API_KEY`; `STT_PROVIDER=google` requires
  `GOOGLE_API_KEY` and sends uploads to Gemini; `coqui` TTS needs the `coqui` extra
  installed plus a one-time model download, and CPU inference can take seconds per
  sentence; `mock` providers are fully offline. No streaming recognition, VAD,
  barge-in, or diarization — deliberately out of scope for the POC.

---

## Planned / Future Work

- Background queue extraction **fault tolerance** — retry payload storage (the current
  in-process queue loses queued extractions on restart).
- Scaling out worker/API processes (external queue broker, shared rate-limit store).
- Image/attachment handling in conversations.
- Fine-grained memory read/write permissions and per-memory visibility controls.
- Conversation export; search across all memories; semantic de-duplication sweep.
- Multi-language persona/guardrail configuration.
- Voice orchestration endpoint composing `transcribe -> conversation -> synthesize` in one
  call (returns `{text, audio}`), plus streaming audio playback.
- Additional TTS/STT providers (e.g. Google Cloud TTS, OpenAI TTS, local Piper) via the
  existing `_TTS_PROVIDERS` / `_STT_PROVIDERS` registries.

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
python -m pytest                      # 160 tests
```

Design notes:

- `tests/conftest.py` pins a hermetic configuration: `EMBEDDING_PROVIDER=hash`,
  `STT_PROVIDER=mock`, `TTS_PROVIDER=mock`, `WORKER_ENABLED=false`, high rate
  limits, and a dedicated `aifriend_test` database (created automatically if
  missing via `ensure_test_db`). The LLM is kept offline by injecting a fake model
  through `llm_manager.set_override(...)`.
- Tests drive the app through `httpx` ASGI transport (no sockets) and register real users
  per test via the register/login helpers; third-party SDKs are mocked (see
  `test_providers.py`, `test_vector_store.py`,
  `test_audio_providers.py`, `test_audio_api.py`).
- Coverage spans auth, conversations (incl. the send-message pipeline, ownership, budget
  pruning), memory CRUD/versioning/expiry, context assembly, demo bootstrap, providers
  (LLM manager/gateway parsing via a fake model, vector stores incl. a Milvus
  missing-dependency path and a mock-store swap end-to-end), and the retry machinery.
- **Audio tests** never touch external speech APIs: the Coqui model is replaced by a fake
  `TTS.api` module injected into `sys.modules` inside the provider test (no download, no
  install; a real-model integration test lives under the `integration` marker), the OpenAI
  STT provider is exercised against `httpx.MockTransport`, and the API tests run against
  the offline `mock` providers. `test_audio_flow.py` proves the architecture end-to-end:
  fake audio -> mocked STT -> existing conversation pipeline (echo LLM) -> mocked TTS ->
  audio bytes.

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
| TTS returns 502 in dev but works in tests      | Coqui needs the `coqui` extra (`pip install ".[coqui]"`) and a one-time `TTS_MODEL` download; first request includes load time. Or switch to `TTS_PROVIDER=mock` |
| TTS 502 "model could not be loaded"            | Bad `TTS_MODEL` name or failed download — verify the model-zoo name and internet on first run |
| STT returns 502                                | Set `STT_API_KEY` and `STT_BASE_URL` (OpenAI-compatible) — or for `STT_PROVIDER=google` set `GOOGLE_API_KEY` and an audio-capable `STT_MODEL`; 401 = rejected credentials |
| STT 404 from Google                            | `STT_MODEL` not found or not audio-capable — pick a Gemini audio model (e.g. `gemini-3.1-flash-lite`) |

---

*Companion for the long run — memory you can see, patch, and trust.*