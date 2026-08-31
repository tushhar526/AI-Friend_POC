"""Audio domain exceptions.

The API layer translates these into HTTP responses; provider internals never
leak outside the audio domain. Each exception carries the HTTP status its
category maps to. All are `ProviderError` subclasses so the global provider
error handler can render them uniformly.
"""

from app.core.errors import ProviderError


class AudioError(ProviderError):
    """Base class for all audio-domain failures."""

    status_code = 400

    def __init__(self, message: str = "Audio request failed") -> None:
        super().__init__(message)


class EmptyAudioError(AudioError):
    """The uploaded audio payload contained no data."""

    status_code = 400


class AudioTooLargeError(AudioError):
    """Uploaded audio exceeds the configured size limit."""

    status_code = 413


class UnsupportedAudioFormatError(AudioError):
    """The uploaded audio format is not supported."""

    status_code = 415


class UnsupportedLanguageError(AudioError):
    """The requested language is not supported by the provider."""

    status_code = 400


class SpeechToTextError(AudioError):
    """The STT provider failed to transcribe (request or response failure)."""

    status_code = 502


class TextToSpeechError(AudioError):
    """The TTS provider failed to synthesize (request or response failure)."""

    status_code = 502


class ProviderAuthenticationError(AudioError):
    """The provider rejected the configured credentials."""

    status_code = 502


class InvalidVoiceReferenceError(AudioError):
    """The provided voice reference audio is invalid or unsupported."""

    status_code = 400


class UnsupportedVoiceError(AudioError):
    """The requested voice is not supported by the TTS provider."""

    status_code = 400