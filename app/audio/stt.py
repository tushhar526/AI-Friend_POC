"""Speech-to-text provider registry (mirrors app/llm/embeddings.py)."""

from app.audio.base import STTProvider
from app.audio.providers.google_stt import GoogleSTTProvider
from app.audio.providers.mock_stt import MockSTTProvider
from app.audio.providers.openai_stt import OpenAISTTProvider
from app.core.config import Settings, get_settings

_STT_PROVIDERS: dict[str, type[STTProvider]] = {
    "mock": MockSTTProvider,
    "openai": OpenAISTTProvider,
    "google": GoogleSTTProvider,
}

_stt_provider: STTProvider | None = None


def init_stt_provider(
    provider: str | None = None,
    settings: Settings | None = None,
) -> STTProvider:
    """Instantiate the configured (or named) STT provider."""
    settings = settings or get_settings()
    provider = provider or settings.stt_provider
    provider_class = _STT_PROVIDERS.get(provider)
    if provider_class is None:
        raise ValueError(
            f"Unknown STT_PROVIDER {provider!r}; choose from {sorted(_STT_PROVIDERS)}"
        )
    return provider_class(settings)


def get_stt_provider() -> STTProvider:
    global _stt_provider
    if _stt_provider is None:
        _stt_provider = init_stt_provider()
    return _stt_provider