"""Deterministic offline STT stub (mirrors HashEmbedder)."""

from app.audio.base import STTProvider, STTResult
from app.core.config import Settings

MOCK_TRANSCRIPT = "This is a mocked transcription."


class MockSTTProvider(STTProvider):
    name = "mock"

    def __init__(
        self,
        settings: Settings,
        transcript: str | None = None,
    ) -> None:
        self._transcript = transcript or MOCK_TRANSCRIPT

    async def transcribe(
        self,
        audio: bytes,
        *,
        content_type: str,
        language: str | None = None,
    ) -> STTResult:
        return STTResult(transcript=self._transcript, language=language)