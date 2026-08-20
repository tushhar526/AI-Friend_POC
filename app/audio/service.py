"""Application-level audio operations.

The single seam between the API layer and the speech providers: validation,
error translation, and logging live here. Provider-specific exceptions never
escape this module — callers only ever see `app.audio.exceptions.AudioError`
subclasses or the result types.
"""

import logging

from app.audio.base import STTResult, TTSResult
from app.audio.exceptions import (
    EmptyAudioError,
    SpeechToTextError,
    TextToSpeechError,
)
from app.audio.stt import get_stt_provider
from app.audio.tts import get_tts_provider
from app.audio.validation import validate_audio_upload

logger = logging.getLogger("app.audio")


async def transcribe_audio(
    audio: bytes,
    *,
    content_type: str | None,
    language: str | None = None,
) -> STTResult:
    """Validate raw upload bytes and transcribe them with the STT provider."""
    effective_type = validate_audio_upload(audio, content_type=content_type)
    try:
        return await get_stt_provider().transcribe(
            audio,
            content_type=effective_type,
            language=language,
        )
    except SpeechToTextError:
        raise
    except Exception as exc:  # noqa: BLE001 - provider contract violation
        logger.exception("STT provider raised an unexpected error")
        raise SpeechToTextError("Speech-to-text provider failed") from exc


async def synthesize_speech(
    text: str,
    *,
    language: str | None = None,
) -> TTSResult:
    """Synthesize speech for valid text with the TTS provider."""
    if not text.strip():
        raise EmptyAudioError("Cannot synthesize speech for empty text")
    try:
        return await get_tts_provider().synthesize(text, language=language)
    except TextToSpeechError:
        raise
    except Exception as exc:  # noqa: BLE001 - provider contract violation
        logger.exception("TTS provider raised an unexpected error")
        raise TextToSpeechError("Text-to-speech synthesis failed") from exc