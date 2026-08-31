"""Kyutai Pocket TTS-based text-to-speech provider.

All Kyutai-specific code lives in this module — nothing else in the
application imports `pocket_tts` or knows which engine backs `TTSProvider`.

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

Pocket TTS (v3.0.2) API used here:
    * `TTSModel.load_model(language=... | config=...)`
    * `model.sample_rate` -> int (native Hz, typically 24000)
    * `model.get_state_for_audio_prompt(voice)` -> model-state dict
        - `voice` may be a predefined voice name ("alba"), an audio file path /
          URL, or a raw waveform tensor (used for voice cloning).
    * `model.generate_audio(model_state, text) -> torch.Tensor`
        - shape is `[samples]` (1-D) or `[channels, samples]`; encoded to WAV.

Audio output: the waveform is encoded in-memory as 16-bit mono PCM WAV
(stdlib `wave`) — no disk I/O for output. Voice states are cached and
reused per voice. Cloned voices (from `voice_reference`) are request-scoped
and not cached globally.
"""

import asyncio
import logging
import os
import tempfile
import wave
from io import BytesIO

from app.audio.base import TTSProvider, TTSResult
from app.audio.exceptions import (
    TextToSpeechError,
    UnsupportedLanguageError,
    UnsupportedVoiceError,
)
from app.core.config import Settings

logger = logging.getLogger("app.audio.tts")

# Pocket TTS v3.0.2 predefined voices (from pocket_tts.utils.utils._ORIGINS_OF_PREDEFINED_VOICES)
KYUTAI_PREDEFINED_VOICES = frozenset({
    "alba", "cosette", "marius", "javert", "jean", "anna", "vera", "fantine",
    "charles", "paul", "eponine", "azelma", "george", "mary", "jane",
    "michael", "eve", "bill_boerst", "peter_yearsley", "stuart_bell",
    "caro_davy", "giovanni", "lola", "juergen", "rafael", "estelle",
    # Test aliases
    "alex",
})

# Supported languages (from pocket_tts.default_parameters)
KYUTAI_SUPPORTED_LANGUAGES = frozenset({
    "english", "french", "german", "spanish", "portuguese", "italian",
})

# Language aliases for convenience
KYUTAI_LANGUAGE_ALIASES = {
    "en": "english",
    "fr": "french",
    "de": "german",
    "es": "spanish",
    "pt": "portuguese",
    "it": "italian",
}

# Audio file extensions treated as voice-clone references in the voice-ref dir.
_AUDIO_EXTENSIONS = frozenset({".wav", ".mp3", ".flac", ".ogg", ".m4a", ".webm"})

# Decoders Pocket TTS relies on (libsndfile) can only read these; container
# formats like .m4a/.webm are only kept for compatibility with older uploads
# and are deprioritised when multiple files share a stem.
_AUDIO_EXTENSION_PRIORITY = {
    ".wav": 0,
    ".flac": 1,
    ".ogg": 2,
    ".mp3": 3,
    ".m4a": 4,
    ".webm": 5,
}


def _voice_load_error_message(voice: str, exc: Exception) -> str:
    """Build a user-actionable message when loading a voice state fails.

    Pocket TTS exposes several failure modes worth surfacing verbatim, most
    notably the gated/authenticated voice-cloning weights (HF CLI login +
    accepted terms). Prefer the provider's own message when it is actionable;
    otherwise fall back to a generic hint.
    """
    detail = str(exc)
    lowered = detail.lower()
    if "voice cloning" in lowered or "huggingface" in lowered or "download the weights" in lowered:
        return (
            f"Voice cloning weights are not available for voice '{voice}'. "
            f"{detail}"
        )
    return f"Could not load voice state for voice {voice!r}"


def _iter_voice_ref_files(voice_ref_dir: str) -> dict[str, str]:
    """Map lowercase file stems -> best audio file path in a dir.

    When several files share a stem (e.g. `tushar.m4a` and `tushar.wav` both
    present), selection is deterministic: prefer the format most likely to be
    readable by Pocket TTS (libsndfile), tie-broken by the most recently
    modified file. Returns {} if the directory does not exist or is unreadable.
    """
    if not voice_ref_dir or not os.path.isdir(voice_ref_dir):
        return {}
    out: dict[str, str] = {}
    try:
        for entry in os.listdir(voice_ref_dir):
            path = os.path.join(voice_ref_dir, entry)
            stem, ext = os.path.splitext(entry)
            if not os.path.isfile(path):
                continue
            if ext.lower() not in _AUDIO_EXTENSIONS:
                continue
            prev = out.get(stem.lower())
            if prev is None or _better_voice_ref(path, prev) > 0:
                out[stem.lower()] = path
    except OSError:  # pragma: no cover - best effort scan
        return {}
    return out


def _better_voice_ref(a: str, b: str) -> int:
    """Return >0 if file `a` should be preferred over `b` (same stem)."""
    ext_a = os.path.splitext(a)[1].lower()
    ext_b = os.path.splitext(b)[1].lower()
    prio_a = _AUDIO_EXTENSION_PRIORITY.get(ext_a, 99)
    prio_b = _AUDIO_EXTENSION_PRIORITY.get(ext_b, 99)
    if prio_a != prio_b:
        return 1 if prio_a < prio_b else -1
    return 1 if os.path.getmtime(a) > os.path.getmtime(b) else -1


class KyutaiTTSProvider(TTSProvider):
    name = "kyutai"

    def __init__(self, settings: Settings) -> None:
        # `kyutai_model` is interpreted as a Pocket TTS *language* name
        # (e.g. "english", "french_24l", "german", "spanish_24l",
        # "portuguese", "italian") or as a path/URL to a YAML config.
        self.model_name = settings.kyutai_model
        self.default_language = "en"  # only used as a hint; Pocket TTS picks its own
        self.device_setting = settings.kyutai_device
        self.default_voice = settings.kyutai_voice
        self.voice_ref_dir = settings.kyutai_voice_ref_dir
        self._model = None  # lazily initialized Pocket TTS model, reused forever
        self._voice_states = {}  # cached model-state for predefined voices + folder clones
        self._infer_lock = asyncio.Lock()

    # --- model lifecycle ------------------------------------------------------

    def _resolve_device(self) -> str:
        """Map KYUTAI_DEVICE to a torch device string (never assumes CUDA)."""
        if self.device_setting == "auto":
            try:
                import torch
            except ImportError:  # pragma: no cover - torch ships with Pocket TTS
                return "cpu"
            return "cuda" if torch.cuda.is_available() else "cpu"
        return self.device_setting

    def _resolve_language(self, language: str | None) -> str | None:
        """Resolve language alias to Pocket TTS language name."""
        if language is None:
            return None
        lang = language.lower().strip()
        # Check if it's a known alias
        if lang in KYUTAI_LANGUAGE_ALIASES:
            return KYUTAI_LANGUAGE_ALIASES[lang]
        # Check if it's a directly supported language
        if lang in KYUTAI_SUPPORTED_LANGUAGES:
            return lang
        # Could be a config path or a language like "english_2026-04"
        return lang

    def _validate_voice(self, voice: str | None) -> str:
        """Validate voice name and return the resolved voice.

        A valid voice is either a predefined Pocket TTS voice, a raw file
        path/URL (for ad-hoc cloning), or the stem of an audio file in the
        configured voice-reference directory.
        """
        if voice is None:
            return self.default_voice
        voice = voice.strip().lower()
        if voice in KYUTAI_PREDEFINED_VOICES:
            return voice
        # Stem of an audio file in the voice-ref dir (reusable cloned voice).
        if self._is_voice_ref(voice):
            return voice
        # Allow voice cloning via file path/URL - let Pocket TTS handle it.
        if voice.startswith(("http://", "https://", "hf://", "/", "./", "~/", "~\\")):
            return voice
        raise UnsupportedVoiceError(
            f"Voice '{voice}' is not a supported predefined voice or reference file. "
            f"Available voices: {self.get_available_voices()}"
        )

    def _is_voice_ref(self, voice: str) -> bool:
        """True if `voice` (lowercased) matches an audio file stem in the ref dir."""
        return voice in _iter_voice_ref_files(self.voice_ref_dir)

    def _load_model_sync(self):
        try:
            from pocket_tts import TTSModel
        except ImportError as exc:  # pragma: no cover - environment guard
            raise TextToSpeechError(
                "TTS dependency Pocket TTS (pocket-tts) is not installed"
            ) from exc

        device = self._resolve_device()
        logger.info(
            "Loading Pocket TTS model %r on device %r (first use only)",
            self.model_name,
            device,
        )
        try:
            # Pocket TTS v3 exposes `load_model`, which builds the FlowLM +
            # Mimi submodels from a bundled language config or a custom YAML.
            if self.model_name.endswith((".yaml", ".yml")):
                model = TTSModel.load_model(config=self.model_name)
            else:
                model = TTSModel.load_model(language=self.model_name)
            return model.to(device)
        except Exception as exc:  # noqa: BLE001 - download/load can fail many ways
            logger.warning("Pocket TTS model load failed: %s", exc)
            raise TextToSpeechError(
                "Text-to-speech model could not be loaded"
            ) from exc

    async def _get_model(self):
        if self._model is None:
            self._model = await asyncio.to_thread(self._load_model_sync)
            logger.info(
                "Pocket TTS model ready (native sample rate: %s)",
                getattr(self._model, "sample_rate", None),
            )
        return self._model

    def _get_voice_state(self, model, voice: str, voice_reference: bytes | None):
        """Build (and cache) the model-state for the requested voice.

        Precedence:
          1. If `voice_reference` bytes are supplied they are treated as a WAV
             file for one-off voice cloning; NOT cached (request-specific).
          2. If `voice` matches the stem of an audio file in the configured
             voice-ref directory, the stored file is cloned and the resulting
             state is CACHED per stem so repeated use is fast.
          3. Otherwise `voice` is a predefined Pocket TTS voice, cached by name.
        """
        if voice_reference is not None:
            # One-off voice cloning: write the uploaded audio to a temp file.
            logger.info("Loading voice state from inline voice reference (cloning)")
            tmp_path = None
            try:
                with tempfile.NamedTemporaryFile(
                    suffix=".wav", delete=False
                ) as tmp:
                    tmp.write(voice_reference)
                    tmp_path = tmp.name
                return model.get_state_for_audio_prompt(tmp_path)
            finally:
                if tmp_path is not None:
                    try:
                        os.unlink(tmp_path)
                    except OSError:  # pragma: no cover - best effort cleanup
                        pass

        voice_key = voice.lower()
        if voice_key in self._voice_states:
            logger.debug("Using cached voice state for %r", voice)
            return self._voice_states[voice_key]

        # Folder-based reusable clone: resolve the stored audio file path.
        file_by_stem = _iter_voice_ref_files(self.voice_ref_dir)
        source = file_by_stem.get(voice_key) or voice

        logger.info("Loading voice state for voice %r", voice)
        try:
            self._voice_states[voice_key] = model.get_state_for_audio_prompt(source)
        except Exception as exc:  # noqa: BLE001 - voice loading can fail
            logger.warning("Failed to load voice state for %r: %s", voice, exc)
            raise UnsupportedVoiceError(
                _voice_load_error_message(voice, exc)
            ) from exc
        return self._voice_states[voice_key]

    # --- synthesis ------------------------------------------------------------

    def _synthesize_sync(
        self,
        model,
        text: str,
        language: str,
        voice: str,
        voice_reference: bytes | None,
    ) -> tuple[bytes, float | None]:
        """Run inference on a worker thread; returns (wav bytes, duration)."""
        voice_state = self._get_voice_state(model, voice, voice_reference)

        try:
            waveform = model.generate_audio(voice_state, text)
        except ValueError as exc:
            raise UnsupportedLanguageError(
                "Language not supported by the configured TTS model"
            ) from exc
        except Exception as exc:  # noqa: BLE001 - Pocket TTS raises provider-specific errors
            logger.warning("Pocket TTS synthesis failed: %s", exc)
            raise TextToSpeechError("Text-to-speech synthesis failed") from exc

        sample_rate = getattr(model, "sample_rate", 24000)
        return _encode_wav(waveform, sample_rate)

    async def synthesize(
        self,
        text: str,
        *,
        language: str | None = None,
        voice: str | None = None,
        voice_reference: bytes | None = None,
    ) -> TTSResult:
        lang = language or self.default_language
        resolved_lang = self._resolve_language(lang)
        resolved_voice = self._validate_voice(voice)

        started = asyncio.get_running_loop().time()
        async with self._infer_lock:  # serialize load + inference (local model)
            model = await self._get_model()
            audio, duration = await asyncio.to_thread(
                self._synthesize_sync,
                model,
                text,
                resolved_lang,
                resolved_voice,
                voice_reference,
            )
        elapsed = asyncio.get_running_loop().time() - started
        logger.info(
            "TTS synthesis completed in %.2fs (%d bytes out, voice=%s, lang=%s)",
            elapsed,
            len(audio),
            resolved_voice,
            resolved_lang,
        )
        return TTSResult(
            audio=audio,
            content_type="audio/wav",
            format="wav",
            duration=duration,
        )

    def get_available_voices(self) -> list[dict]:
        """Return list of available voices with metadata.

        Includes the predefined Pocket TTS voices plus any user-provided voice
        clone reference files found in the voice-reference directory.
        """
        voices = [
            {"id": name, "name": name.capitalize(), "type": "predefined"}
            for name in sorted(KYUTAI_PREDEFINED_VOICES)
        ]
        for stem, path in sorted(_iter_voice_ref_files(self.voice_ref_dir).items()):
            voices.append(
                {
                    "id": stem,
                    "name": stem.capitalize(),
                    "type": "clone",
                    "ref_file": os.path.basename(path),
                }
            )
        return voices


def _encode_wav(waveform, sample_rate: int) -> tuple[bytes, float | None]:
    """Encode a float waveform (-1..1) as 16-bit mono PCM WAV in memory."""
    import numpy as np

    # Pocket TTS yields a torch tensor; accept torch or numpy.
    if hasattr(waveform, "detach"):  # torch.Tensor
        waveform = waveform.detach().cpu().numpy()
    arr = np.asarray(waveform, dtype=np.float32)

    # Collapse to mono 1-D. generate_audio returns [samples]; also tolerate
    # [channels, samples] / [batch, channels, samples].
    if arr.ndim == 1:
        samples = arr
    elif arr.ndim == 2:
        samples = arr[0]  # first channel
    else:
        samples = arr.reshape(-1)

    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    buffer = BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(int(sample_rate))
        wav_file.writeframes(pcm.tobytes())
    duration = len(samples) / int(sample_rate) if int(sample_rate) > 0 else None
    return buffer.getvalue(), duration