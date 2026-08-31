"""Deterministic offline TTS stub (pairs with MockSTTProvider)."""

from app.audio.base import TTSProvider, TTSResult
from app.core.config import Settings

MOCK_AUDIO_PREFIX = b"\xff\xfbmock-tts-"


class MockTTSProvider(TTSProvider):
    name = "mock"

    def __init__(self, settings: Settings) -> None:
        pass

    async def synthesize(
        self,
        text: str,
        *,
        language: str | None = None,
        voice: str | None = None,
        voice_reference: bytes | None = None,
    ) -> TTSResult:
        return TTSResult(
            audio=MOCK_AUDIO_PREFIX + text.encode("utf-8"),
            content_type="audio/mpeg",
            format="mp3",
        )