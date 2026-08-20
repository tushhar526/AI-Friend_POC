"""OpenAI-compatible speech-to-text provider (audio/transcriptions API).

Mirrors OpenAIEmbedder: httpx against a configurable base URL, `with_retry`
on transient failures, and an injectable transport for tests.
"""

import logging

import httpx

from app.audio.base import STTProvider, STTResult
from app.audio.exceptions import (
    ProviderAuthenticationError,
    SpeechToTextError,
)
from app.core.config import Settings
from app.core.retry import with_retry

logger = logging.getLogger("app.audio.stt")

_EXTENSIONS = {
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


class OpenAISTTProvider(STTProvider):
    name = "openai"

    def __init__(
        self,
        settings: Settings,
        transport: httpx.AsyncBaseTransport | None = None,
        model: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.base_url = settings.stt_base_url.rstrip("/")
        self.api_key = api_key if api_key is not None else settings.stt_api_key
        self.model = model or settings.stt_model
        self.transport = transport
        self.retry_attempts = settings.retry_attempts
        self.retry_base_delay = settings.retry_base_delay

    async def transcribe(
        self,
        audio: bytes,
        *,
        content_type: str,
        language: str | None = None,
    ) -> STTResult:
        if not self.api_key:
            raise RuntimeError("STT_API_KEY is not configured")

        filename = f"audio.{_EXTENSIONS.get(content_type, 'bin')}"
        data: dict[str, str] = {"model": self.model}
        if language:
            data["language"] = language

        async def _call() -> httpx.Response:
            async with httpx.AsyncClient(timeout=60, transport=self.transport) as client:
                response = await client.post(
                    f"{self.base_url}/audio/transcriptions",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    files={"file": (filename, audio, content_type)},
                    data=data,
                )
                response.raise_for_status()
                return response

        try:
            response = await with_retry(
                _call,
                name=f"OpenAISTTProvider({self.model})",
                attempts=self.retry_attempts,
                base_delay=self.retry_base_delay,
            )
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 401:
                raise ProviderAuthenticationError(
                    "Speech-to-text provider rejected the configured API key"
                ) from exc
            logger.warning("STT provider returned HTTP %d", exc.response.status_code)
            raise SpeechToTextError("Speech-to-text provider request failed") from exc
        except SpeechToTextError:
            raise
        except Exception as exc:  # noqa: BLE001 - retries exhausted, translate
            logger.warning("STT provider failed: %s", exc)
            raise SpeechToTextError("Speech-to-text provider request failed") from exc

        try:
            payload = response.json()
            transcript = payload["text"]
        except (ValueError, KeyError) as exc:
            raise SpeechToTextError(
                "Speech-to-text provider returned an unexpected response"
            ) from exc

        return STTResult(
            transcript=transcript,
            language=language,
            duration=payload.get("duration"),
            confidence=payload.get("confidence"),
        )