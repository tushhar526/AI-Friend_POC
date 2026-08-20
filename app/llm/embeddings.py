import hashlib
import math
import re
from abc import ABC, abstractmethod
from typing import Any

import httpx

from app.core.config import Settings, get_settings
from app.core.errors import EmbeddingError
from app.core.retry import with_retry

_TOKEN_RE = re.compile(r"[a-z0-9']+")


class EmbeddingProvider(ABC):
    name: str

    @abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError


class HashEmbedder(EmbeddingProvider):
    name = "hash"

    def __init__(
        self,
        settings: Settings,
        transport: httpx.AsyncBaseTransport | None = None,
        model: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.dim = settings.embedding_dim

    def _grams(self, text: str) -> list[tuple[str, float]]:
        grams: list[tuple[str, float]] = []
        for token in _TOKEN_RE.findall(text):
            grams.append((token, 3.0))
        for i in range(len(text) - 1):
            grams.append((text[i : i + 2], 1.0))
        for i in range(len(text) - 2):
            grams.append((text[i : i + 3], 1.0))
        return grams

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for gram, weight in self._grams(text.lower()):
            digest = hashlib.sha256(gram.encode("utf-8")).digest()
            for offset in range(4):
                idx = int.from_bytes(digest[offset * 4 : offset * 4 + 4], "big") % self.dim
                sign = 1.0 if digest[15 - offset] & 1 else -1.0
                vec[idx] += sign * weight
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]


class OpenAIEmbedder(EmbeddingProvider):
    name = "openai"

    def __init__(
        self,
        settings: Settings,
        transport: httpx.AsyncBaseTransport | None = None,
        model: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.base_url = settings.llm_base_url.rstrip("/")
        self.api_key = api_key if api_key is not None else settings.llm_api_key
        self.model = model or settings.embedding_model
        self.dim = settings.embedding_dim
        self.transport = transport
        self.retry_attempts = settings.retry_attempts
        self.retry_base_delay = settings.retry_base_delay

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not self.api_key:
            raise EmbeddingError(
                "OpenAI API key is not configured; set LLM_API_KEY in .env",
                provider="openai",
                operation="embed",
            )
        payload: dict[str, Any] = {"model": self.model, "input": texts}
        if self.dim:
            payload["dimensions"] = self.dim

        async def _call() -> httpx.Response:
            async with httpx.AsyncClient(timeout=60, transport=self.transport) as client:
                response = await client.post(
                    f"{self.base_url}/embeddings",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json=payload,
                )
                response.raise_for_status()
                return response

        try:
            response = await with_retry(
                _call,
                name=f"OpenAIEmbedder({self.model})",
                attempts=self.retry_attempts,
                base_delay=self.retry_base_delay,
            )
            data = response.json()["data"]
            data.sort(key=lambda item: item["index"])
            return [item["embedding"] for item in data]
        except EmbeddingError:
            raise
        except httpx.HTTPStatusError as exc:
            raise EmbeddingError(
                f"OpenAI embedding request failed (HTTP {exc.response.status_code})",
                provider="openai",
                operation="embed",
            ) from exc
        except httpx.HTTPError as exc:
            raise EmbeddingError(
                "OpenAI embedding request failed (network error)",
                provider="openai",
                operation="embed",
            ) from exc


class GoogleEmbedder(EmbeddingProvider):
    name = "google"

    def __init__(
        self,
        settings: Settings,
        transport: httpx.AsyncBaseTransport | None = None,
        model: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.base_url = settings.google_base_url.rstrip("/")
        self.api_key = api_key if api_key is not None else settings.google_api_key
        self.model = model or settings.embedding_model
        self.dim = settings.embedding_dim
        self.transport = transport
        self.retry_attempts = settings.retry_attempts
        self.retry_base_delay = settings.retry_base_delay

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not self.api_key:
            raise EmbeddingError(
                "Google API key is not configured; set GOOGLE_API_KEY in .env",
                provider="google",
                operation="embed",
            )
        requests = [
            {
                "model": f"models/{self.model}",
                "content": {"parts": [{"text": text}]},
                **({"outputDimensionality": self.dim} if self.dim else {}),
            }
            for text in texts
        ]

        async def _call() -> httpx.Response:
            async with httpx.AsyncClient(timeout=60, transport=self.transport) as client:
                response = await client.post(
                    f"{self.base_url}/models/{self.model}:batchEmbedContents",
                    params={"key": self.api_key},
                    json={"requests": requests},
                )
                response.raise_for_status()
                return response

        try:
            response = await with_retry(
                _call,
                name=f"GoogleEmbedder({self.model})",
                attempts=self.retry_attempts,
                base_delay=self.retry_base_delay,
            )
            data = response.json()["embeddings"]
            return [item["values"] for item in data]
        except EmbeddingError:
            raise
        except httpx.HTTPStatusError as exc:
            raise EmbeddingError(
                f"Google embedding request failed (HTTP {exc.response.status_code})",
                provider="google",
                operation="embed",
            ) from exc
        except httpx.HTTPError as exc:
            raise EmbeddingError(
                "Google embedding request failed (network error)",
                provider="google",
                operation="embed",
            ) from exc


_EMBEDDERS: dict[str, type[EmbeddingProvider]] = {
    "hash": HashEmbedder,
    "openai": OpenAIEmbedder,
    "google": GoogleEmbedder,
}

_embedder: EmbeddingProvider | None = None


def init_embedding_model(
    model: str | None = None,
    provider: str | None = None,
    api_key: str | None = None,
    settings: Settings | None = None,
) -> EmbeddingProvider:
    """One entry point to instantiate any embedding provider by name."""
    settings = settings or get_settings()
    provider = provider or settings.embedding_provider
    embedder_class = _EMBEDDERS.get(provider)
    if embedder_class is None:
        raise ValueError(
            f"Unknown EMBEDDING_PROVIDER {provider!r}; choose from {sorted(_EMBEDDERS)}"
        )
    return embedder_class(settings, model=model, api_key=api_key)


def get_embedder() -> EmbeddingProvider:
    global _embedder
    if _embedder is None:
        settings = get_settings()
        _embedder = init_embedding_model(
            model=settings.embedding_model,
            provider=settings.embedding_provider,
            settings=settings,
        )
    return _embedder