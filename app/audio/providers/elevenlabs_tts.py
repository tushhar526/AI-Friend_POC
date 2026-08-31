"""ElevenLabs TTS provider.

All ElevenLabs-specific code lives in this module — nothing else in the
application imports the ElevenLabs SDK or knows which engine backs `TTSProvider`.

The provider uses the official `elevenlabs` Python SDK. The synchronous
`client.text_to_speech.convert` call runs via `asyncio.to_thread` so the
event loop is never blocked. The ElevenLabs client is initialized once and
cached on the provider instance.

Audio output: ElevenLabs returns audio bytes (potentially as an iterable of
chunks depending on SDK version). The provider normalizes this into a single
`bytes` object and returns a `TTSResult` with the appropriate MIME type
derived from the configured output format.
"""

import asyncio
import logging

from app.audio.base import TTSProvider, TTSResult
from app.audio.exceptions import (
    ProviderAuthenticationError,
    TextToSpeechError,
)
from app.core.config import Settings

logger = logging.getLogger("app.audio.tts")


class ElevenLabsTTSProvider(TTSProvider):
    name = "11labs"

    def __init__(self, settings: Settings) -> None:
        api_key = settings.elevenlabs_api_key
        if not api_key:
            raise TextToSpeechError(
                "ELEVENLABS_API_KEY is not configured"
            )
        self.api_key = api_key
        self.default_voice_id = settings.elevenlabs_voice_id
        if not self.default_voice_id:
            raise TextToSpeechError(
                "ELEVENLABS_VOICE_ID is not configured"
            )
        self.model_id = settings.elevenlabs_model_id
        self.output_format = settings.elevenlabs_output_format
        self._client = None  # lazily initialized ElevenLabs client

    # --- client lifecycle -----------------------------------------------------

    def _get_client(self):
        """Get or create the ElevenLabs client (cached)."""
        if self._client is None:
            try:
                from elevenlabs.client import ElevenLabs
            except ImportError as exc:  # pragma: no cover - environment guard
                raise TextToSpeechError(
                    "TTS dependency ElevenLabs SDK is not installed"
                ) from exc
            self._client = ElevenLabs(api_key=self.api_key)
            logger.info("ElevenLabs client initialized")
        return self._client

    # --- synthesis ------------------------------------------------------------

    def _synthesize_sync(
        self,
        text: str,
        *,
        language: str | None = None,
        voice_id: str | None = None,
    ) -> tuple[bytes, str]:
        """Run synthesis on a worker thread; returns (audio_bytes, content_type)."""
        client = self._get_client()
        voice = voice_id or self.default_voice_id

        try:
            # Build the request parameters
            params = {
                "text": text,
                "voice_id": voice,
                "model_id": self.model_id,
                "output_format": self.output_format,
            }
            # ElevenLabs supports language_code for multilingual models
            # Map common language codes to ElevenLabs format
            if language:
                params["language_code"] = language

            # Call the synchronous SDK method
            response = client.text_to_speech.convert(**params)

            # Normalize the response to bytes (SDK may return iterable of chunks)
            if isinstance(response, bytes):
                audio_bytes = response
            else:
                # SDK may return an iterable of chunks
                audio_bytes = b"".join(response)

            # Determine content type from output format
            content_type = self._get_content_type(self.output_format)

            return audio_bytes, content_type

        except Exception as exc:  # noqa: BLE001 - ElevenLabs raises provider-specific errors
            error_msg = str(exc).lower()
            logger.warning("ElevenLabs synthesis failed: %s", exc)
            if "unauthorized" in error_msg or "invalid api key" in error_msg or "authentication" in error_msg:
                raise ProviderAuthenticationError(
                    "ElevenLabs authentication failed"
                ) from exc
            if "voice" in error_msg and "not found" in error_msg:
                raise TextToSpeechError(
                    "ElevenLabs voice not found or access denied"
                ) from exc
            if "quota" in error_msg or "rate limit" in error_msg or "429" in error_msg:
                raise TextToSpeechError(
                    "ElevenLabs rate limit or quota exceeded"
                ) from exc
            raise TextToSpeechError("ElevenLabs text-to-speech synthesis failed") from exc

    def _get_content_type(self, output_format: str) -> str:
        """Map ElevenLabs output format to MIME content type."""
        fmt = output_format.lower()
        if fmt.startswith("mp3"):
            return "audio/mpeg"
        if fmt.startswith("pcm"):
            return "audio/pcm"
        if fmt.startswith("wav"):
            return "audio/wav"
        if fmt.startswith("ogg"):
            return "audio/ogg"
        if fmt.startswith("flac"):
            return "audio/flac"
        # Default fallback
        return "audio/mpeg"

    async def synthesize(
        self,
        text: str,
        *,
        language: str | None = None,
        voice: str | None = None,
        voice_reference: bytes | None = None,
    ) -> TTSResult:
        """Synthesize speech using ElevenLabs API."""
        # ElevenLabs doesn't use voice_reference (that's for Coqui XTTS-v2)
        # voice_reference is ignored for this provider
        if voice_reference is not None:
            logger.debug("ElevenLabs provider ignoring voice_reference (not supported)")

        # Use voice parameter to override default voice_id
        voice_id = voice or self.default_voice_id

        lang = language or "en"
        started = asyncio.get_running_loop().time()
        audio_bytes, content_type = await asyncio.to_thread(
            self._synthesize_sync, text, language=lang, voice_id=voice_id
        )
        elapsed = asyncio.get_running_loop().time() - started
        logger.info(
            "ElevenLabs TTS synthesis completed in %.2fs (%d bytes out, format=%s, voice=%s)",
            elapsed,
            len(audio_bytes),
            self.output_format,
            voice_id,
        )
        # Extract format from output_format (e.g., mp3_44100_128 -> mp3)
        fmt = self.output_format.split("_")[0] if "_" in self.output_format else self.output_format
        return TTSResult(
            audio=audio_bytes,
            content_type=content_type,
            format=fmt,
            duration=None,  # Duration not directly available from ElevenLabs response
        )