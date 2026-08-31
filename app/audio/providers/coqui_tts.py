"""Coqui TTS-based text-to-speech provider.

All Coqui-specific code lives in this module — nothing else in the
application imports `TTS` or knows which engine backs `TTSProvider`.

Model lifecycle (deliberate choice, see docs/modules/audio):
    * The model is loaded **lazily** on the first `synthesize()` call, so a
      cold application start never pays for model loading and the mock
      provider stays usable without the heavy dependency.
    * The loaded model is cached on the instance and reused for every later
      request; it is never reloaded per call.
    * Loading and inference run via `asyncio.to_thread`, so the event loop is
      never blocked. A single `asyncio.Lock` serializes load+inference: local
      neural TTS is CPU/GPU-bound, so concurrent requests queue instead of
      thrashing the model.

Audio output: Coqui synthesizers return a raw waveform at the model's native
sample rate. The provider encodes it in-memory as 16-bit mono PCM WAV (stdlib
`wave`) — no disk I/O, no temp files for output. Reference audio for voice
cloning is written to a temporary file only when required by the underlying
Coqui API (e.g., XTTS-v2).
"""

import asyncio
import logging
import tempfile
import wave
from io import BytesIO

from app.audio.base import TTSProvider, TTSResult
from app.audio.exceptions import (
    TextToSpeechError,
    UnsupportedLanguageError,
)
from app.core.config import Settings

logger = logging.getLogger("app.audio.tts")


class CoquiTTSProvider(TTSProvider):
    name = "coqui"

    def __init__(self, settings: Settings) -> None:
        self.model_name = settings.tts_model
        self.default_language = settings.tts_language
        self.device_setting = settings.tts_device
        self.speaker = settings.tts_speaker
        if settings.tts_output_format != "wav":
            raise ValueError(
                f"Unsupported TTS_OUTPUT_FORMAT {settings.tts_output_format!r}; "
                "the coqui provider currently produces wav only"
            )
        self._model = None  # lazily initialized Coqui model, reused forever
        self._infer_lock = asyncio.Lock()

    # --- model lifecycle ------------------------------------------------------

    def _resolve_device(self) -> str:
        """Map TTS_DEVICE to a torch device string (never assumes CUDA)."""
        if self.device_setting == "auto":
            try:
                import torch
            except ImportError:  # pragma: no cover - torch ships with Coqui
                return "cpu"
            return "cuda" if torch.cuda.is_available() else "cpu"
        return self.device_setting

    def _load_model_sync(self):
        try:
            from TTS.api import TTS
        except ImportError as exc:  # pragma: no cover - environment guard
            raise TextToSpeechError(
                "TTS dependency Coqui TTS is not installed"
            ) from exc

        device = self._resolve_device()
        logger.info(
            "Loading Coqui TTS model %r on device %r (first use only)",
            self.model_name,
            device,
        )
        try:
            return TTS(model_name=self.model_name).to(device)
        except Exception as exc:  # noqa: BLE001 - download/load can fail many ways
            logger.warning("Coqui model load failed: %s", exc)
            raise TextToSpeechError(
                "Text-to-speech model could not be loaded"
            ) from exc

    async def _get_model(self):
        if self._model is None:
            self._model = await asyncio.to_thread(self._load_model_sync)
            sample_rate = getattr(
                getattr(self._model, "synthesizer", None), "output_sample_rate", None
            )
            logger.info(
                "Coqui TTS model ready (native sample rate: %s)", sample_rate
            )
        return self._model

    # --- synthesis ------------------------------------------------------------

    def _synthesize_sync(
        self, model, text: str, language: str, voice_reference: bytes | None
    ) -> tuple[bytes, float | None]:
        """Run inference on a worker thread; returns (wav bytes, duration)."""
        kwargs: dict[str, str] = {}
        ref_path = None

        try:
            # Only pass capabilities the configured model actually supports —
            # Coqui raises when e.g. `language` is given to single-lingual models.
            if getattr(model, "is_multi_lingual", False) and language:
                kwargs["language"] = language
            if getattr(model, "is_multi_speaker", False) and self.speaker:
                kwargs["speaker"] = self.speaker

            # Handle voice reference for XTTS-v2 and similar models
            if voice_reference is not None:
                # XTTS-v2 requires a reference audio file path via speaker_wav
                # Write reference audio to a temporary WAV file
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                    tmp.write(voice_reference)
                    ref_path = tmp.name
                kwargs["speaker_wav"] = ref_path
                # XTTS-v2 requires language to be specified
                if language:
                    kwargs["language"] = language

            try:
                waveform = model.tts(text=text, **kwargs)
            except ValueError as exc:
                raise UnsupportedLanguageError(
                    "Language not supported by the configured TTS model"
                ) from exc
            except Exception as exc:  # noqa: BLE001 - Coqui raises provider-specific errors
                logger.warning("Coqui synthesis failed: %s", exc)
                raise TextToSpeechError("Text-to-speech synthesis failed") from exc

            return _encode_wav(waveform, model.synthesizer.output_sample_rate)
        finally:
            # Clean up temporary reference file
            if ref_path is not None:
                try:
                    import os
                    os.unlink(ref_path)
                except OSError:
                    logger.warning("Failed to delete temporary reference file: %s", ref_path)

    async def synthesize(
        self,
        text: str,
        *,
        language: str | None = None,
        voice: str | None = None,
        voice_reference: bytes | None = None,
    ) -> TTSResult:
        lang = language or self.default_language
        started = asyncio.get_running_loop().time()
        async with self._infer_lock:  # serialize load + inference (local model)
            model = await self._get_model()
            audio, duration = await asyncio.to_thread(
                self._synthesize_sync, model, text, lang, voice_reference
            )
        elapsed = asyncio.get_running_loop().time() - started
        logger.info(
            "TTS synthesis completed in %.2fs (%d bytes out, voice=%s)",
            elapsed,
            len(audio),
            voice or self.speaker or "default",
        )
        return TTSResult(
            audio=audio,
            content_type="audio/wav",
            format="wav",
            duration=duration,
        )


def _encode_wav(waveform, sample_rate: int) -> tuple[bytes, float | None]:
    """Encode a float waveform (-1..1) as 16-bit mono PCM WAV in memory."""
    import numpy as np  # numpy is a hard dependency of Coqui TTS

    samples = np.asarray(waveform, dtype=np.float32).reshape(-1)
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    buffer = BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(int(sample_rate))
        wav_file.writeframes(pcm.tobytes())
    duration = len(samples) / int(sample_rate) if int(sample_rate) > 0 else None
    return buffer.getvalue(), duration
