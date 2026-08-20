# Module: `app/llm`

Chat generation and memory extraction sit behind two seams:

- **`LLMManager`** (`app/llm/manager.py`) — the composition root that builds
  langchain chat models. This is the **only** module allowed to import
  third-party LLM SDKs (`langchain-openai`, `langchain-anthropic`,
  `langchain-google-genai`, `langchain-ollama`).
- **`LLMGateway`** (`app/llm/gateway.py`) — the business-logic seam: prompt
  composition (memory-extraction system prompt), message shaping
  (`messages_to_langchain`), and output parsing (`clean_json_output`).
  It never imports a third-party SDK directly.

| File | Responsibility |
|---|---|
| `manager.py` | `LLMManager` (provider → langchain model), `invoke_llm`, `llm_semaphore`, `llm_manager` |
| `gateway.py` | `LLMGateway` / `ProviderGateway`, `get_gateway()`, `MEMORY_EXTRACTION_SYSTEM_PROMPT`, `messages_to_langchain`, `content_to_text`, `clean_json_output` |
| `embeddings.py` | `EmbeddingProvider` ABC + `HashEmbedder` + `OpenAIEmbedder` + `GoogleEmbedder` + `get_embedder()` |

---

## Provider selection (`LLMManager`)

`LLM_PROVIDER` accepts: **`openai` | `anthropic` | `google` | `ollama`**.
The legacy LangChain identifier `google_genai` is no longer supported — use
`google`. Unknown names raise `ValueError` listing the valid ones.

`LLMManager.get_model(provider=None, api_key=None)`:

- `openai` → `ChatOpenAI(model, temperature, openai_api_key, openai_api_base)`
- `anthropic` → `ChatAnthropic(model, temperature, anthropic_api_key, anthropic_api_base)`
- `google` → `ChatGoogleGenerativeAI(model, temperature, google_api_key)`
- `ollama` → `ChatOllama(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL)` (no key)

`provider=None` falls back to `settings.llm_provider`. `api_key` overrides the
setting when provided (used by per-user key injection).

### Concurrency

All LLM invocations flow through `invoke_llm(chain, payload, max_tokens=None)`,
which acquires the process-wide `asyncio.Semaphore` (`llm_semaphore`, sized by
`LLM_CONCURRENCY_LIMIT`). `max_tokens` is applied via `model.bind(...)`, mapped
to the vendor-specific keyword (OpenAI/Anthropic `max_tokens`, Google
`max_output_tokens`, Ollama `num_predict`) so the value is owned by the caller,
not a vendor default.

### Override (tests / DI)

`llm_manager.set_override(model)` injects a fake model; `get_model` returns it
for any provider, and `clear_override()` resets to real providers. Tests use
this — there is no production "echo" provider anymore.

## Gateway (`gateway.py`)

`LLMGateway` exposes two async methods:

- `complete_chat(messages, max_tokens) -> str` — the conversational reply.
- `extract_memories(conversation_text, max_tokens) -> str` — raw JSON for the
  memory extraction prompt (parsed by `app/memory/extraction.py`).

`get_gateway()` (cached) returns `ProviderGateway()` which delegates to
`llm_manager`. `ProviderGateway` owns all prompting/parsing:

- `complete_chat` → `invoke_llm(model, messages, max_tokens=<caller>)` at
  temperature `llm_temperature`.
- `extract_memories` → calls `invoke_llm` at temperature 0.2 with the
  `MEMORY_EXTRACTION_SYSTEM_PROMPT`, then strips markdown fences/commentary
  (`clean_json_output`); invalid output degrades to `"[]"` with a warning.

## Configuration (`LLM_*` in `.env`)

```
LLM_PROVIDER=ollama        # openai | anthropic | google | ollama
LLM_MODEL=gemini-3.1-flash-lite
LLM_TEMPERATURE=0.7
LLM_MAX_TOKENS=512
LLM_CONCURRENCY_LIMIT=8
GOOGLE_API_KEY=...         # google (+ google embeddings/STT)
GOOGLE_BASE_URL=...        # optional google base URL
LLM_API_KEY=...            # openai / OpenAI-compatible endpoints
LLM_BASE_URL=...           # OpenAI-compatible base URL
ANTHROPIC_API_KEY=...      # anthropic
ANTHROPIC_BASE_URL=...     # anthropic
OLLAMA_MODEL=llama3.1      # ollama
OLLAMA_BASE_URL=http://localhost:11434
```

## Embeddings (`embeddings.py`)

`EmbeddingProvider.embed(texts) -> list[list[float]]` — unchanged by this
refactor, already abstract (ABC + `HashEmbedder`/`OpenAIEmbedder`/
`GoogleEmbedder` + `get_embedder`). HTTP failures map to `EmbeddingError`
(a `ProviderError`).

## Why no SDK-free providers anymore

The earlier per-vendor httpx providers and the `echo` stub were removed in
favor of langchain's maintained vendor integrations. The SDK boundary is still
enforced (confined to `app/llm/manager.py`); the rest of the codebase depends
only on `LLMManager` / `LLMGateway`.

## Extension notes

- The only entry points are `get_gateway()` and `llm_manager`, mirroring
  `app/audio` and `app/vector` — one pattern across the codebase.
- Streaming, failover, and tool calls are langchain concerns; the gateway
  interface stays string-in/string-out.
