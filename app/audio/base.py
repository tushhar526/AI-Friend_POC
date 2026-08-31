"""Audio provider abstractions.

The application depends only on these interfaces plus the result types below.
Concrete providers (Coqui, OpenAI-compatible STT, mocks) live in
`app.audio.providers` and are selected through configuration.

Application-level operations:
    audio -> text   :  STTProvider.transcribe()
    text  -> audio  :  TTSProvider.synthesize()
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class STTResult:
    """Application-level transcription result.

    Only contains what the application needs; provider-specific response
    structures never cross this boundary.
    """

    transcript: str
    language: str | None = None
    duration: float | None = None
    confidence: float | None = None


@dataclass(frozen=True)
class TTSResult:
    """Application-level synthesis result, ready for the API layer to return."""

    audio: bytes
    content_type: str
    format: str | None = None
    duration: float | None = None


class STTProvider(ABC):
    name: str

    @abstractmethod
    async def transcribe(
        self,
        audio: bytes,
        *,
        content_type: str,
        language: str | None = None,
    ) -> STTResult:
        """Turn raw audio bytes into text.

        `content_type` is the (sniffed) MIME type of the upload; providers use
        it for format-specific request details. `language` optionally hints at
        the spoken language (e.g. an ISO 639-1 code).
        """
        raise NotImplementedError


class TTSProvider(ABC):
    name: str

    @abstractmethod
    async def synthesize(
        self,
        text: str,
        *,
        language: str | None = None,
        voice: str | None = None,
        voice_reference: bytes | None = None,
    ) -> TTSResult:
        """Turn text into audio bytes.

        `language` optionally overrides the configured default language.
        `voice` optionally selects a specific voice (predefined or cloned).
        `voice_reference` optionally provides a reference audio sample for
        voice cloning (e.g., XTTS-v2, Kyutai Pocket TTS). When provided, the
        provider should use it to condition the synthesized voice.
        """
        raise NotImplementedError