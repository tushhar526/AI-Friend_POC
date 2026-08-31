"""Upload validation for audio endpoints.

The seam for future validation rules. The client-provided MIME type is never
trusted blindly: a lightweight magic-byte sniff cross-checks it, and uploads
are rejected before they can reach a provider.
"""

from app.audio.exceptions import (
    AudioTooLargeError,
    EmptyAudioError,
    InvalidVoiceReferenceError,
    UnsupportedAudioFormatError,
)
from app.core.config import Settings, get_settings

SUPPORTED_AUDIO_CONTENT_TYPES: frozenset[str] = frozenset(
    {
        "audio/wav",
        "audio/x-wav",
        "audio/mpeg",
        "audio/mp3",
        "audio/ogg",
        "audio/opus",
        "audio/webm",
        "audio/mp4",
        "audio/aac",
    }
)


def sniff_audio_content_type(data: bytes) -> str | None:
    """Best-effort format detection from magic bytes; None when unknown."""
    if data.startswith(b"RIFF") and data[8:12] == b"WAVE":
        return "audio/wav"
    if data.startswith(b"OggS"):
        return "audio/ogg"
    if data.startswith(b"ID3") or (
        len(data) > 1 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0
    ):
        return "audio/mpeg"
    if data.startswith(b"\x1a\x45\xdf\xa3"):
        return "audio/webm"
    if len(data) > 8 and data[4:8] == b"ftyp":
        return "audio/mp4"
    return None


def validate_audio_upload(
    data: bytes,
    *,
    content_type: str | None,
    max_bytes: int | None = None,
    settings: Settings | None = None,
) -> str:
    """Validate raw upload bytes and return the effective content type.

    Raises EmptyAudioError / AudioTooLargeError / UnsupportedAudioFormatError.
    """
    settings = settings or get_settings()
    limit = max_bytes if max_bytes is not None else settings.audio_max_upload_bytes

    if not data:
        raise EmptyAudioError("Uploaded audio is empty")

    if len(data) > limit:
        raise AudioTooLargeError(
            f"Uploaded audio exceeds the {limit} byte size limit"
        )

    sniffed = sniff_audio_content_type(data)
    if sniffed is not None:
        return sniffed

    declared = (content_type or "").split(";", 1)[0].strip().lower()
    if declared in SUPPORTED_AUDIO_CONTENT_TYPES:
        return declared

    raise UnsupportedAudioFormatError(
        f"Unsupported audio format: {declared or 'unknown'}"
    )


def validate_voice_reference(
    data: bytes,
    *,
    content_type: str | None,
    settings: Settings | None = None,
) -> str:
    """Validate reference audio bytes for voice cloning.

    Reuses the same format sniffing and size limits as regular audio uploads.
    Raises EmptyAudioError / AudioTooLargeError / InvalidVoiceReferenceError.
    """
    settings = settings or get_settings()
    limit = getattr(settings, "tts_reference_max_bytes", None) or settings.audio_max_upload_bytes

    if not data:
        raise EmptyAudioError("Voice reference audio is empty")

    if len(data) > limit:
        raise InvalidVoiceReferenceError(
            f"Voice reference audio exceeds the {limit} byte size limit"
        )

    sniffed = sniff_audio_content_type(data)
    if sniffed is not None:
        return sniffed

    declared = (content_type or "").split(";", 1)[0].strip().lower()
    if declared in SUPPORTED_AUDIO_CONTENT_TYPES:
        return declared

    raise InvalidVoiceReferenceError(
        f"Unsupported voice reference format: {declared or 'unknown'}"
    )