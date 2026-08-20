"""Unified provider-error hierarchy.

Every failure of an external service (chat model, embeddings, vector store,
speech providers, queue backend) surfaces as a `ProviderError` subclass with an
HTTP status code and a safe, user-facing message. Provider implementations
raise these; the API layer translates them into HTTP responses. Raw SDK/HTTP
exceptions never escape the provider modules.
"""


class ProviderError(Exception):
    """Base class for all upstream provider failures.

    Attributes:
        status_code: HTTP status this error category maps to (502 by default).
        user_message: safe message suitable for the API response body.
        provider: name of the provider that failed (e.g. "openai", "pgvector").
        operation: what was being done ("chat.complete", "memory.search", ...).
    """

    status_code = 502
    user_message = "An upstream provider failed"

    def __init__(
        self,
        message: str | None = None,
        *,
        provider: str | None = None,
        operation: str | None = None,
    ) -> None:
        self.provider = provider
        self.operation = operation
        super().__init__(message or self.user_message)

    @property
    def safe_message(self) -> str:
        return self.user_message


class LLMProviderError(ProviderError):
    """The configured chat-model provider failed (request, auth, or response)."""

    user_message = "The AI provider could not process the request."


class EmbeddingError(ProviderError):
    """The configured embedding provider failed to produce vectors."""

    user_message = "Could not generate text embeddings."


class VectorStoreError(ProviderError):
    """The configured vector store failed to index or search vectors."""

    user_message = "The memory search service is unavailable."


class QueueError(ProviderError):
    """The job queue failed to accept or process background work."""

    user_message = "Background processing is unavailable."


class ProviderConfigurationError(ProviderError):
    """A provider is misconfigured (missing key, bad URL, unknown name)."""

    status_code = 500
    user_message = "A service is misconfigured. Check the server logs."