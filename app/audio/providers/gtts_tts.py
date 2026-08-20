"""gTTS-based text-to-speech provider.

All gTTS-specific code lives in this module. The synchronous gTTS call is
offloaded to a worker thread via `asyncio.to_thread` so the event loop is
never blocked; audio is produced into an in-memory buffer, never written to
disk.
"""

import asyncio
import logging
from io import BytesIO

from app.audio.base import TTSProvider, TTSResult
from app.audio.exceptions import (
    TextToSpeechError,
    UnsupportedLanguageError,
)
from app.core.config import Settings

logger = logging.getLogger("app.audio.tts")


class GTTSProvider(TTSProvider):
    name = "gtts"

    def __init__(
        self,
        settings: Settings,
        language: str | None = None,
    ) -> None:
        self.default_language = language or settings.tts_language

    def _synthesize_sync(self, text: str, language: str) -> TTSResult:
        try:
            from gtts import gTTS
        except ImportError as exc:  # pragma: no cover - environment guard
            raise TextToSpeechError(
                "TTS dependency gTTS is not installed"
            ) from exc

        buffer = BytesIO()
        try:
            gTTS(text=text, lang=language).write_to_fp(buffer)
        except ValueError as exc:
            raise UnsupportedLanguageError(
                f"Language not supported by gTTS: {language}"
            ) from exc
        except Exception as exc:  # noqa: BLE001 - gTTS raises provider-specific errors
            logger.warning("gTTS synthesis failed: %s", exc)
            raise TextToSpeechError("Text-to-speech synthesis failed") from exc

        return TTSResult(
            audio=buffer.getvalue(),
            content_type="audio/mpeg",
            format="mp3",
        )

    async def synthesize(
        self,
        text: str,
        *,
        language: str | None = None,
    ) -> TTSResult:
        lang = language or self.default_language
        return await asyncio.to_thread(self._synthesize_sync, text, lang)