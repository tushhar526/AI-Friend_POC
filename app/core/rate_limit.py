import asyncio
from time import monotonic

from app.core.config import get_settings

_WINDOW_SECONDS = 60.0


class RateLimiter:
    def __init__(self, limit: int) -> None:
        self.limit = limit
        self._hits: dict[str, list[float]] = {}
        self._lock = asyncio.Lock()

    async def allow(self, key: str) -> bool:
        now = monotonic()
        async with self._lock:
            bucket = self._hits.setdefault(key, [])
            bucket[:] = [t for t in bucket if now - t < _WINDOW_SECONDS]
            if len(bucket) >= self.limit:
                return False
            bucket.append(now)
            return True


_limiter: RateLimiter | None = None


def get_limiter() -> RateLimiter:
    global _limiter
    if _limiter is None:
        _limiter = RateLimiter(get_settings().rate_limit_per_minute)
    return _limiter