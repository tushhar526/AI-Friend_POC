"""Google Gemini speech-to-text provider.

Calls the Gemini `:generateContent` REST API with the audio embedded as
inline data plus a transcription prompt. This is the canonical, stable
contract for audio-capable Gemini models and mirrors the project's
GoogleEmbedder HTTP conventions: httpx against `google_base_url`, the
`GOOGLE_API_KEY` as a query key, an injectable transport, and the shared
`with_retry` helper.

The model name is never hardcoded: it comes from `stt_model` (STT_MODEL),
and the key from `google_api_key` (GOOGLE_API_KEY) — both via Settings.
"""

import base64
import logging

import httpx

from app.audio.base import STTProvider, STTResult
from app.audio.exceptions import ProviderAuthenticationError, SpeechToTextError
from app.core.config import Settings
from app.core.retry import with_retry

logger = logging.getLogger("app.audio.stt")

TRANSCRIPTION_PROMPT = (
    "Transcribe the audio verbatim. Output only the transcription, "
    "with no commentary."
)


class GoogleSTTProvider(STTProvider):
    name = "google"

    def __init__(
        self,
        settings: Settings,
        transport: httpx.AsyncBaseTransport | None = None,
        model: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.base_url = settings.google_base_url.rstrip("/")
        self.api_key = api_key if api_key is not None else settings.google_api_key
        self.model = model or settings.stt_model
        self.transport = transport
        self.retry_attempts = settings.retry_attempts
        self.retry_base_delay = settings.retry_base_delay

    def _build_payload(self, audio: bytes, content_type: str, language: str | None) -> dict:
        prompt = TRANSCRIPTION_PROMPT
        if language:
            prompt += f" The audio language is {language}."
        return {
            "contents": [
                {
                    "parts": [
                        {
                            "inlineData": {
                                "mimeType": content_type,
                                "data": base64.b64encode(audio).decode("ascii"),
                            }
                        },
                        {"text": prompt},
                    ]
                }
            ]
        }

    async def transcribe(
        self,
        audio: bytes,
        *,
        content_type: str,
        language: str | None = None,
    ) -> STTResult:
        if not self.api_key:
            raise RuntimeError("GOOGLE_API_KEY is not configured")

        payload = self._build_payload(audio, content_type, language)

        async def _call() -> httpx.Response:
            async with httpx.AsyncClient(timeout=60, transport=self.transport) as client:
                response = await client.post(
                    f"{self.base_url}/models/{self.model}:generateContent",
                    params={"key": self.api_key},
                    json=payload,
                )
                response.raise_for_status()
                return response

        try:
            response = await with_retry(
                _call,
                name=f"GoogleSTTProvider({self.model})",
                attempts=self.retry_attempts,
                base_delay=self.retry_base_delay,
            )
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if status in (401, 403):
                raise ProviderAuthenticationError(
                    "Speech-to-text provider rejected the configured Google API key"
                ) from exc
            logger.warning("Google STT provider returned HTTP %d", status)
            raise SpeechToTextError("Speech-to-text provider request failed") from exc
        except Exception as exc:  # noqa: BLE001 - retries exhausted, translate
            logger.warning("Google STT provider failed: %s", exc)
            raise SpeechToTextError("Speech-to-text provider request failed") from exc

        try:
            payload = response.json()
            parts = payload["candidates"][0]["content"]["parts"]
            transcript = "".join(part.get("text", "") for part in parts).strip()
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise SpeechToTextError(
                "Speech-to-text provider returned an unexpected response"
            ) from exc

        if not transcript:
            raise SpeechToTextError(
                "Speech-to-text provider returned an empty transcription"
            )

        return STTResult(transcript=transcript, language=language)