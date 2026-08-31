"""Text-to-speech provider registry (mirrors app/llm/embeddings.py)."""

from app.audio.base import TTSProvider
from app.audio.providers.coqui_tts import CoquiTTSProvider
from app.audio.providers.elevenlabs_tts import ElevenLabsTTSProvider
from app.audio.providers.kyutai_tts import KyutaiTTSProvider
from app.audio.providers.mock_tts import MockTTSProvider
from app.core.config import Settings, get_settings

_TTS_PROVIDERS: dict[str, type[TTSProvider]] = {
    "mock": MockTTSProvider,
    "coqui": CoquiTTSProvider,
    "11labs": ElevenLabsTTSProvider,
    "kyutai": KyutaiTTSProvider,
}

_tts_provider: TTSProvider | None = None


def init_tts_provider(
    provider: str | None = None,
    settings: Settings | None = None,
) -> TTSProvider:
    """Instantiate the configured (or named) TTS provider."""
    settings = settings or get_settings()
    provider = provider or settings.tts_provider
    provider_class = _TTS_PROVIDERS.get(provider)
    if provider_class is None:
        raise ValueError(
            f"Unknown TTS_PROVIDER {provider!r}; choose from {sorted(_TTS_PROVIDERS)}"
        )
    return provider_class(settings)


def get_tts_provider() -> TTSProvider:
    global _tts_provider
    if _tts_provider is None:
        _tts_provider = init_tts_provider()
    return _tts_provider