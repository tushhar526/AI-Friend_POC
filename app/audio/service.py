"""Application-level audio operations.

The single seam between the API layer and the speech providers: validation,
error translation, and logging live here. Provider-specific exceptions never
escape this module — callers only ever see `app.audio.exceptions.AudioError`
subclasses or the result types.
"""

import logging
import os
import re

from app.audio.base import STTResult, TTSResult
from app.audio.exceptions import (
    EmptyAudioError,
    InvalidVoiceReferenceError,
    SpeechToTextError,
    TextToSpeechError,
)
from app.audio.stt import get_stt_provider
from app.audio.tts import get_tts_provider
from app.audio.validation import (
    SUPPORTED_AUDIO_CONTENT_TYPES,
    validate_audio_upload,
    validate_voice_reference,
)
from app.core.config import Settings, get_settings

logger = logging.getLogger("app.audio")

# Map a sniffed audio content type to a safe file extension for stored voices.
_CONTENT_TYPE_EXTENSIONS = {
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/ogg": "ogg",
    "audio/opus": "ogg",
    "audio/webm": "webm",
    "audio/mp4": "m4a",
    "audio/aac": "aac",
}

# Safest voice-name pattern: lowercase letters, digits, `-`, `_`.
_VOICE_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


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
    voice: str | None = None,
    voice_reference: bytes | None = None,
) -> TTSResult:
    """Synthesize speech for valid text with the TTS provider.

    Optionally accepts `voice` to select a specific voice (predefined or cloned)
    and `voice_reference` audio bytes for voice cloning (e.g., Coqui XTTS-v2,
    Kyutai Pocket TTS).
    """
    if not text.strip():
        raise EmptyAudioError("Cannot synthesize speech for empty text")
    try:
        return await get_tts_provider().synthesize(
            text, language=language, voice=voice, voice_reference=voice_reference
        )
    except TextToSpeechError:
        raise
    except Exception as exc:  # noqa: BLE001 - provider contract violation
        logger.exception("TTS provider raised an unexpected error")
        raise TextToSpeechError("Text-to-speech synthesis failed") from exc


def list_available_voices() -> list[dict]:
    """Return available TTS voices (predefined + stored clones)."""
    try:
        return get_tts_provider().get_available_voices()
    except Exception as exc:  # noqa: BLE001 - provider contract violation
        logger.exception("TTS provider failed to list available voices")
        raise TextToSpeechError("Failed to enumerate available voices") from exc


def _remove_sibling_voice_refs(ref_dir: str, name: str, keep_filename: str) -> None:
    """Remove other audio files sharing the same voice stem.

    Prevents stale duplicates (e.g. `tushar.m4a`) from lingering next to a
    freshly-uploaded `tushar.wav`, which would make later clone selection
    ambiguous. Best-effort: failures are logged, not raised.
    """
    try:
        for entry in os.listdir(ref_dir):
            stem, _ = os.path.splitext(entry)
            if entry == keep_filename or stem.lower() != name:
                continue
            try:
                os.remove(os.path.join(ref_dir, entry))
                logger.info("Removed stale voice reference: %s", entry)
            except OSError as exc:  # pragma: no cover - best effort cleanup
                logger.warning("Could not remove stale voice reference %s: %s", entry, exc)
    except OSError:  # pragma: no cover - directory disappears mid-scan
        pass


def save_voice_reference(
    name: str,
    data: bytes,
    *,
    content_type: str | None,
    settings: Settings | None = None,
) -> dict:
    """Validate and store a reusable voice-clone reference audio file.

    The file is written to the configured voice-reference directory as
    `<name>.<ext>` so it can be selected by name in later /synthesize calls.
    Returns metadata describing the stored voice.
    """
    settings = settings or get_settings()

    name = (name or "").strip().lower()
    if not name or not _VOICE_NAME_RE.match(name):
        raise InvalidVoiceReferenceError(
            "Invalid voice name: use lowercase letters, digits, '-' or '_' "
            "(e.g. 'amy')"
        )

    effective_type = validate_voice_reference(
        data, content_type=content_type, settings=settings
    )
    ext = _CONTENT_TYPE_EXTENSIONS.get(effective_type)
    if ext is None:
        raise InvalidVoiceReferenceError(
            f"Unsupported voice reference format: {effective_type}"
        )

    ref_dir = settings.kyutai_voice_ref_dir
    os.makedirs(ref_dir, exist_ok=True)
    filename = f"{name}.{ext}"
    path = os.path.join(ref_dir, filename)
    try:
        with open(path, "wb") as f:
            f.write(data)
        _remove_sibling_voice_refs(ref_dir, name, filename)
    except OSError as exc:  # noqa: BLE001 - filesystem write may fail
        logger.warning("Failed to write voice reference to %s: %s", path, exc)
        raise InvalidVoiceReferenceError(
            "Could not store voice reference audio"
        ) from exc

    logger.info("Stored voice reference: %s", filename)
    return {
        "id": name,
        "name": name.capitalize(),
        "type": "clone",
        "ref_file": filename,
    }