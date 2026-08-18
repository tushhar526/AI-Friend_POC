# Module: `app/core`

Cross-cutting foundation: configuration, logging, security, rate limiting,
and the product personality.

| File | Responsibility |
|---|---|
| `config.py` | `Settings` (pydantic-settings) + cached `get_settings()` |
| `logging_setup.py` | `setup_logging()` — stdout handler at INFO |
| `security.py` | bcrypt hashing, JWT create/decode (HS256) |
| `rate_limit.py` | In-memory sliding-window `RateLimiter` + `get_limiter()` singleton |
| `retry.py` | `with_retry()` — exponential-backoff retries for transient outbound failures |
| `personality.py` | `SYSTEM_PROMPT` — the "friend" behavioral contract |

---

## `config.py`

A single `Settings` dataclass read from environment variables / `.env`
(pydantic-settings). Groups: app metadata, database, JWT, rate limit, LLM
provider, embedding provider, memory tuning, context budget, worker toggle.

`get_settings()` is `lru_cache`d — first call wins, so tests must set
environment variables **before** importing anything that touches settings
(see `tests/conftest.py`).

All consumers inject `settings` via `from app.core.config import get_settings`.

## `logging_setup.py`

`setup_logging()` adds a single stdout handler at INFO (idempotent). Called
from the FastAPI lifespan in `app/main.py`. By design, conversation content is
never logged.

## `security.py`

- `hash_password` / `verify_password` — bcrypt, per-password salt.
- `create_access_token(user_id)` — JWT with `sub` = user UUID, `iat`, `exp`
  (lifetime from `JWT_EXPIRE_MINUTES`), signed HS256 with `JWT_SECRET`.
- `decode_access_token(token)` — returns the user UUID; raises on invalid or
  expired tokens (caught by `app/auth/dependencies.py` → 401).

## `rate_limit.py`

`RateLimiter` keeps per-key timestamps for a 60-second window behind an
`asyncio.Lock`; `allow(key)` returns False once the limit is hit. Usage:

- `chat:{user_id}` on the send-message endpoint,
- `login:{client_ip}` on the login endpoint.

In-memory only — fine for a single-process POC; swap for Redis when scaling.

## `retry.py`

`is_transient_error(exc)` classifies a failure: retryable are transport-level
problems (`httpx.TransportError` — DNS failures, dropped connections, timeouts),
`OSError` leaks, and HTTP 408/429/5xx; configuration and client errors
(missing keys, 4xx) are not.

`with_retry(operation, name=..., attempts=..., base_delay=...)` runs an async
call, retrying only transient failures with exponential backoff + jitter
(`RETRY_ATTEMPTS`, `RETRY_BASE_DELAY`). Used by the LLM gateway (chat +
memory extraction) and the HTTP embedders so a momentary network blip never
surfaces as a 500 to the user.

## `personality.py`

`SYSTEM_PROMPT` encodes the product principles: warm but not over-helpful,
low-moderate conversational initiative, selective memory use, no guilt or
emotional manipulation, short answers allowed, natural stopping points.
Injected as the `system` message by `app/context/service.py`.