# Module: `app/llm`

Chat generation is delegated to **LangChain** (`init_chat_model()`): LangChain owns
provider-specific HTTP APIs, message roles, and authentication. The project keeps a
thin adapter gateway so services depend on one interface. Embeddings remain a
separate, project-owned layer (offline-capable).

| File | Responsibility |
|---|---|
| `gateway.py` | `LLMGateway` adapter + `EchoGateway` (offline) + `LangChainGateway` + `get_gateway()` |
| `embeddings.py` | `EmbeddingProvider` ABC + `HashEmbedder` + `OpenAIEmbedder` + `GoogleEmbedder` + `get_embedder()` |

---

## Chat gateway (`gateway.py`)

`LLMGateway` exposes two async methods:

- `complete_chat(messages, max_tokens) -> str` — the conversational reply.
- `extract_memories(conversation_text, max_tokens) -> str` — raw JSON for the
  memory extraction prompt (parsed by `app/memory/extraction.py`).

### `get_gateway()` — cached singleton

```
settings.llm_provider == "echo"  ->  EchoGateway (offline stub, no LangChain)
otherwise                        ->  LangChainGateway(init_chat_model(...))
```

`init_chat_model` is called with the project config:

```python
init_chat_model(
    model=settings.llm_model,
    model_provider=settings.llm_provider,   # LangChain identifier, passed through unchanged
    api_key=<per-provider key from settings>,
    temperature=settings.llm_temperature,
    max_tokens=settings.llm_max_tokens,
    base_url=<provider base URL if configured>,
)
```

`LLM_PROVIDER` **is** a LangChain provider identifier (`google_genai` for the
Google Gemini integration, `openai`, `anthropic`) — there is no project-level
alias mapping; the value is passed straight to `init_chat_model`. The **model
name is passed through unchanged** — `LLM_MODEL` is the actual Gemini model ID
(e.g. `gemini-3.1-flash-lite`), never concatenated with the provider prefix.
A missing API key raises a `RuntimeError` naming the env var to set.

### `EchoGateway` (default, offline)

- `complete_chat` → `"You said: <last user message>"` — deterministic, for
  tests and demos.
- `extract_memories` → returns one semantic memory
  (`"My favorite color is blue"`) whenever the text contains the word
  "remember", else an empty array. Keeps the memory pipeline testable with
  zero network.

### `LangChainGateway`

- Converts project message dicts (`role`/`content`) to LangChain messages:
  `system -> SystemMessage`, `user -> HumanMessage`, `ai`/`assistant -> AIMessage`
  (`messages_to_langchain`).
- Calls `await model.ainvoke(...)`; `max_tokens` and the extraction temperature
  (0.2) are applied via `model.bind(...)`.
- Memory extraction strips markdown fences / commentary (`clean_json_output`)
  and validates the result parses as JSON before returning; invalid output
  degrades to `"[]"` with a warning. The extraction system prompt
  (`MEMORY_EXTRACTION_SYSTEM_PROMPT`) is unchanged.

### Configuration (`LLM_*` in `.env`)

```
LLM_PROVIDER=google_genai        # echo | google_genai | openai | anthropic
LLM_MODEL=gemini-3.1-flash-lite
LLM_TEMPERATURE=0.7
LLM_MAX_TOKENS=512
GOOGLE_API_KEY=...               # used when provider is google_genai
LLM_API_KEY=...                  # openai / OpenAI-compatible endpoints
ANTHROPIC_API_KEY=...            # anthropic
```

`LLM_BASE_URL` / `ANTHROPIC_BASE_URL` are forwarded to LangChain as `base_url`
(OpenAI-compatible servers). No API keys are hardcoded or logged; model errors
are logged with provider/model/operation context only.

### Resilience

All outbound calls (`ainvoke`, embedding HTTP requests) run through
`app/core/retry.py`: transient failures (DNS hiccups, dropped connections,
timeouts, 429/5xx) are retried with exponential backoff + jitter
(`RETRY_ATTEMPTS`, `RETRY_BASE_DELAY`). Configuration errors are never retried.

---

## Embeddings (`embeddings.py`)

`EmbeddingProvider.embed(texts: list[str]) -> list[list[float]]` — independent
of chat, unchanged by the LangChain migration.

### `HashEmbedder` (default, offline, deterministic)

- 768-dimensional (must match the `vector(768)` column).
- Features: word tokens (weight 3) + character bigrams/trigrams (weight 1),
  each SHA-256-hashed into ±1 contributions at 4 positions, L2-normalized.
- Deterministic across runs/processes → deduplication and tests are stable.
- Lexical, not semantic: synonym/paraphrase queries need a real embedder
  (`openai`/`google`) or a tuned `MEMORY_RETRIEVAL_THRESHOLD`.

### `OpenAIEmbedder` / `GoogleEmbedder`

- OpenAI: `POST ${LLM_BASE_URL}/embeddings`, model `EMBEDDING_MODEL`,
  `dimensions = EMBEDDING_DIM`.
- Google: `models/{model}:batchEmbedContents` with
  `outputDimensionality = EMBEDDING_DIM`, key via `GOOGLE_API_KEY`.

### Singleton

`get_embedder()` selects via `EMBEDDING_PROVIDER` (`hash` | `openai` | `google`).

---

## Extension notes

- Streaming, provider failover, and tool calls come from LangChain for free on
  the chat side.
- Voice phases reuse the same gateway interface ("same LLM abstraction" per the
  original architecture).
