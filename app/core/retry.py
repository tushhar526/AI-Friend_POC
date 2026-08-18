"""Retry manager for transient failures (network hiccups, provider 429/5xx).

The project talks to external HTTP services — embeddings and the chat model.
Both go through `with_retry()`, so a transient blip (e.g. Docker's embedded
DNS losing upstream resolution for a few seconds, an LLM provider
rate-limit, a dropped connection) is absorbed internally instead of surfacing
as a 500 to the client or killing a CLI session.
"""

import asyncio
import logging
import random
from collections.abc import Awaitable, Callable
from typing import TypeVar

import httpx

logger = logging.getLogger("app.retry")

RETRYABLE_HTTP_STATUS = {408, 425, 429, 500, 502, 503, 504}

DEFAULT_ATTEMPTS = 3
BASE_DELAY_SECONDS = 0.5
MAX_DELAY_SECONDS = 8.0

T = TypeVar("T")


def _status_code(exc: BaseException) -> int | None:
    """Best-effort HTTP status from any provider/SDK error shape."""
    for attr in ("status_code", "status", "code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    response = getattr(exc, "response", None)
    if response is not None:
        for attr in ("status_code", "status", "code"):
            value = getattr(response, attr, None)
            if isinstance(value, int):
                return value
    return None


def is_transient_error(exc: BaseException) -> bool:
    """True when an exception is transient and a retry may succeed.

    Retried: transport/connection/timeout errors (httpx and raw OSErrors from
    the socket layer), and provider status codes 408/425/429/5xx (whether raised
    as httpx errors or wrapped by an SDK such as openai/anthropic/google-genai).
    Not retried: 4xx client errors, validation/parse errors, and anything
    raised by our own code (deterministic, no recovery).
    """
    if isinstance(exc, (httpx.TransportError, httpx.TimeoutException, httpx.RequestError)):
        return True
    if isinstance(exc, OSError):
        return True
    status = _status_code(exc)
    return status is not None and status in RETRYABLE_HTTP_STATUS


async def with_retry(
    operation: Callable[[], Awaitable[T]],
    *,
    name: str = "operation",
    attempts: int = DEFAULT_ATTEMPTS,
    base_delay: float = BASE_DELAY_SECONDS,
    max_delay: float = MAX_DELAY_SECONDS,
) -> T:
    """Run an async operation, transparently retrying transient failures.

    `operation` must be a zero-arg callable returning a **fresh** coroutine on
    each call (e.g. `lambda: client.post(...)`), because a coroutine object can
    only be awaited once.

    Backoff is exponential with jitter; the original exception is re-raised
    once attempts are exhausted or a non-transient error occurs.
    """
    delay = base_delay
    last_error: BaseException | None = None
    for attempt in range(1, attempts + 1):
        try:
            return await operation()
        except Exception as exc:  # noqa: BLE001 - classification is is_transient_error's job
            last_error = exc
            if not is_transient_error(exc) or attempt == attempts:
                break
            jitter = random.uniform(0.5, 1.5) * delay
            logger.warning(
                "%s failed on attempt %d/%d (%s); retrying in %.1fs",
                name,
                attempt,
                attempts,
                exc,
                jitter,
            )
            await asyncio.sleep(jitter)
            delay = min(max_delay, delay * 2)
    assert last_error is not None
    raise last_error