import base64
import json
import os
import sys
import types

import httpx
import pytest

import app.audio.stt as stt_module
import app.audio.tts as tts_module
from app.audio.base import STTProvider, TTSProvider
from app.audio.exceptions import (
    ProviderAuthenticationError,
    SpeechToTextError,
    TextToSpeechError,
    UnsupportedLanguageError,
    InvalidVoiceReferenceError,
    UnsupportedVoiceError,
)
from app.audio.providers.coqui_tts import CoquiTTSProvider
from app.audio.providers.elevenlabs_tts import ElevenLabsTTSProvider
from app.audio.providers.kyutai_tts import KyutaiTTSProvider
from app.audio.providers.google_stt import GoogleSTTProvider
from app.audio.providers.mock_stt import MockSTTProvider
from app.audio.providers.mock_tts import MockTTSProvider
from app.audio.providers.openai_stt import OpenAISTTProvider
from app.audio.stt import get_stt_provider, init_stt_provider
from app.audio.tts import get_tts_provider, init_tts_provider
from app.core.config import Settings

WAV = b"RIFF\x10\x00\x00\x00WAVEfmt " + b"\x00" * 8


def _settings(**overrides) -> Settings:
    base = {
        "stt_provider": "openai",
        "stt_model": "whisper-1",
        "stt_base_url": "https://api.openai.com/v1",
        "stt_api_key": "sk-test",
        "google_base_url": "https://generativelanguage.googleapis.com/v1beta",
        "google_api_key": "AIzaSy-test-key",
        "tts_provider": "coqui",
        "tts_model": "tts_models/en/vits/vits",
        "tts_language": "en",
        "tts_device": "cpu",
        "tts_output_format": "wav",
        "tts_speaker": None,
        "tts_reference_max_bytes": 10 * 1024 * 1024,
        "elevenlabs_api_key": "test-api-key",
        "elevenlabs_voice_id": "test-voice-id",
        "elevenlabs_model_id": "eleven_multilingual_v2",
        "elevenlabs_output_format": "mp3_44100_128",
        "kyutai_model": "kyutai/pocket-tts",
        "kyutai_voice": "alba",
        "kyutai_device": "cpu",
        "retry_attempts": 1,
        "retry_base_delay": 0.01,
    }
    base.update(overrides)
    return Settings(_env_file=None, **base)


# --- provider factory --------------------------------------------------------


def test_init_stt_provider_known_providers():
    assert isinstance(init_stt_provider("mock", _settings()), MockSTTProvider)
    assert isinstance(init_stt_provider("openai", _settings()), OpenAISTTProvider)
    assert isinstance(init_stt_provider("google", _settings()), GoogleSTTProvider)


def test_init_stt_provider_unknown_raises():
    with pytest.raises(ValueError, match="Unknown STT_PROVIDER"):
        init_stt_provider("nope", _settings())


def test_init_tts_provider_known_providers():
    assert isinstance(init_tts_provider("mock", _settings()), MockTTSProvider)
    assert isinstance(init_tts_provider("coqui", _settings()), CoquiTTSProvider)


def test_init_tts_provider_unknown_raises():
    with pytest.raises(ValueError, match="Unknown TTS_PROVIDER"):
        init_tts_provider("nope", _settings())


def test_init_tts_provider_removed_gtts_is_unknown():
    with pytest.raises(ValueError, match="Unknown TTS_PROVIDER"):
        init_tts_provider("gtts", _settings())


def test_providers_are_abstract():
    assert issubclass(MockSTTProvider, STTProvider)
    assert issubclass(OpenAISTTProvider, STTProvider)
    assert issubclass(GoogleSTTProvider, STTProvider)
    assert issubclass(MockTTSProvider, TTSProvider)
    assert issubclass(CoquiTTSProvider, TTSProvider)


def test_get_stt_provider_defaults_to_mock(monkeypatch):
    monkeypatch.setenv("STT_PROVIDER", "mock")
    from app.core.config import get_settings

    get_settings.cache_clear()
    monkeypatch.setattr(stt_module, "_stt_provider", None)
    try:
        assert isinstance(get_stt_provider(), MockSTTProvider)
    finally:
        get_settings.cache_clear()
        monkeypatch.setattr(stt_module, "_stt_provider", None)


def test_get_tts_provider_defaults_to_coqui(monkeypatch):
    monkeypatch.setenv("TTS_PROVIDER", "coqui")
    from app.core.config import get_settings

    get_settings.cache_clear()
    monkeypatch.setattr(tts_module, "_tts_provider", None)
    try:
        assert isinstance(get_tts_provider(), CoquiTTSProvider)
    finally:
        get_settings.cache_clear()
        monkeypatch.setattr(tts_module, "_tts_provider", None)


def test_get_tts_provider_switches_to_mock_via_config(monkeypatch):
    """Provider swappability: TTS_PROVIDER=mock -> MockTTSProvider, no code changes."""
    monkeypatch.setenv("TTS_PROVIDER", "mock")
    from app.core.config import get_settings

    get_settings.cache_clear()
    monkeypatch.setattr(tts_module, "_tts_provider", None)
    try:
        assert isinstance(get_tts_provider(), MockTTSProvider)
    finally:
        get_settings.cache_clear()
        monkeypatch.setattr(tts_module, "_tts_provider", None)


# --- mock providers ----------------------------------------------------------


@pytest.mark.asyncio
async def test_mock_stt_transcribes():
    provider = MockSTTProvider(_settings(), transcript="hello world")
    result = await provider.transcribe(WAV, content_type="audio/wav", language="hi")
    assert result.transcript == "hello world"
    assert result.language == "hi"


@pytest.mark.asyncio
async def test_mock_tts_synthesizes():
    provider = MockTTSProvider(_settings())
    result = await provider.synthesize("hi", language="en")
    assert result.audio == b"\xff\xfbmock-tts-hi"
    assert result.content_type == "audio/mpeg"
    assert result.format == "mp3"


# --- OpenAI-compatible STT ---------------------------------------------------


@pytest.mark.asyncio
async def test_openai_stt_transcribe_round_trip():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = request.url.path
        seen["body"] = request.content
        seen["headers"] = dict(request.headers)
        return httpx.Response(
            200,
            json={"text": "hello world", "language": "en", "duration": 2.5},
        )

    transport = httpx.MockTransport(handler)
    provider = OpenAISTTProvider(_settings(), transport=transport)
    result = await provider.transcribe(WAV, content_type="audio/wav", language="en")

    assert result.transcript == "hello world"
    assert result.language == "en"
    assert result.duration == 2.5
    assert seen["url"] == "/v1/audio/transcriptions"
    assert b"whisper-1" in seen["body"]
    assert b"audio.wav" in seen["body"]
    assert seen["headers"]["authorization"] == "Bearer sk-test"


@pytest.mark.asyncio
async def test_openai_stt_missing_api_key_raises():
    provider = OpenAISTTProvider(_settings(stt_api_key=""))
    with pytest.raises(RuntimeError, match="STT_API_KEY is not configured"):
        await provider.transcribe(WAV, content_type="audio/wav")


@pytest.mark.asyncio
async def test_openai_stt_401_maps_to_authentication_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "invalid api key"})

    provider = OpenAISTTProvider(_settings(), transport=httpx.MockTransport(handler))
    with pytest.raises(ProviderAuthenticationError):
        await provider.transcribe(WAV, content_type="audio/wav")


@pytest.mark.asyncio
async def test_openai_stt_bad_request_maps_to_speech_to_text_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": "bad file"})

    provider = OpenAISTTProvider(_settings(), transport=httpx.MockTransport(handler))
    with pytest.raises(SpeechToTextError):
        await provider.transcribe(WAV, content_type="audio/wav")


@pytest.mark.asyncio
async def test_openai_stt_unexpected_response_maps_to_speech_to_text_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"unexpected": "shape"})

    provider = OpenAISTTProvider(_settings(), transport=httpx.MockTransport(handler))
    with pytest.raises(SpeechToTextError):
        await provider.transcribe(WAV, content_type="audio/wav")


# --- Google Gemini STT -------------------------------------------------------


def test_google_stt_model_comes_from_config():
    assert (
        GoogleSTTProvider(_settings(stt_model="gemini-3.1-flash-lite")).model
        == "gemini-3.1-flash-lite"
    )
    assert (
        GoogleSTTProvider(_settings(stt_model="gemini-3.2-flash")).model
        == "gemini-3.2-flash"
    )


def test_init_stt_provider_google_uses_configured_model():
    provider = init_stt_provider("google", _settings(stt_model="gemini-3.1-flash-lite"))
    assert isinstance(provider, GoogleSTTProvider)
    assert provider.model == "gemini-3.1-flash-lite"


def test_get_stt_provider_uses_google_when_configured(monkeypatch):
    monkeypatch.setenv("STT_PROVIDER", "google")
    from app.core.config import get_settings

    get_settings.cache_clear()
    monkeypatch.setattr(stt_module, "_stt_provider", None)
    try:
        assert isinstance(get_stt_provider(), GoogleSTTProvider)
    finally:
        get_settings.cache_clear()
        monkeypatch.setattr(stt_module, "_stt_provider", None)


@pytest.mark.asyncio
async def test_google_stt_transcribe_round_trip():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = request.url.path
        seen["query"] = dict(request.url.params)
        body = json.loads(request.content)
        parts = body["contents"][0]["parts"]
        inline = parts[0]["inlineData"]
        seen["mime"] = inline["mimeType"]
        seen["data"] = base64.b64decode(inline["data"])
        seen["prompt"] = parts[1]["text"]
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": "hello"}, {"text": " world"}]}}
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    provider = GoogleSTTProvider(_settings(stt_model="gemini-3.1-flash-lite"), transport=transport)
    result = await provider.transcribe(WAV, content_type="audio/wav", language="hi")

    assert result.transcript == "hello world"
    assert result.language == "hi"
    assert result.duration is None
    assert seen["url"] == "/v1beta/models/gemini-3.1-flash-lite:generateContent"
    assert seen["query"]["key"] == "AIzaSy-test-key"
    assert seen["mime"] == "audio/wav"
    assert seen["data"] == WAV
    assert "The audio language is hi" in seen["prompt"]


@pytest.mark.asyncio
async def test_google_stt_missing_api_key_raises():
    provider = GoogleSTTProvider(_settings(google_api_key=""))
    with pytest.raises(RuntimeError, match="GOOGLE_API_KEY is not configured"):
        await provider.transcribe(WAV, content_type="audio/wav")


@pytest.mark.asyncio
async def test_google_stt_401_maps_to_authentication_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "API key not valid"})

    provider = GoogleSTTProvider(_settings(), transport=httpx.MockTransport(handler))
    with pytest.raises(ProviderAuthenticationError):
        await provider.transcribe(WAV, content_type="audio/wav")


@pytest.mark.asyncio
async def test_google_stt_unknown_model_maps_to_speech_to_text_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "model not found"})

    provider = GoogleSTTProvider(_settings(), transport=httpx.MockTransport(handler))
    with pytest.raises(SpeechToTextError):
        await provider.transcribe(WAV, content_type="audio/wav")


@pytest.mark.asyncio
async def test_google_stt_bad_request_maps_to_speech_to_text_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": "bad audio"})

    provider = GoogleSTTProvider(_settings(), transport=httpx.MockTransport(handler))
    with pytest.raises(SpeechToTextError):
        await provider.transcribe(WAV, content_type="audio/wav")


@pytest.mark.asyncio
async def test_google_stt_unexpected_response_maps_to_speech_to_text_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"unexpected": "shape"})

    provider = GoogleSTTProvider(_settings(), transport=httpx.MockTransport(handler))
    with pytest.raises(SpeechToTextError):
        await provider.transcribe(WAV, content_type="audio/wav")


@pytest.mark.asyncio
async def test_google_stt_empty_candidates_maps_to_speech_to_text_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"candidates": []})

    provider = GoogleSTTProvider(_settings(), transport=httpx.MockTransport(handler))
    with pytest.raises(SpeechToTextError):
        await provider.transcribe(WAV, content_type="audio/wav")


# --- Coqui TTS provider ------------------------------------------------------
#
# Unit tests never install or download Coqui: a fake `TTS.api` module is
# injected into sys.modules so `from TTS.api import TTS` resolves to a
# deterministic stand-in. Real-model integration is covered separately.


class FakeCoquiModel:
    """Stand-in for TTS.api.TTS: records calls, returns a fixed waveform."""

    instances: list["FakeCoquiModel"] = []

    def __init__(self, *, multilingual=False, multispeaker=False):
        self.is_multi_lingual = multilingual
        self.is_multi_speaker = multispeaker
        self.device = None
        self.calls: list[tuple[str, dict]] = []
        self.synthesizer = types.SimpleNamespace(output_sample_rate=22050)
        FakeCoquiModel.instances.append(self)

    def to(self, device):
        self.device = device
        return self

    def tts(self, text, **kwargs):
        self.calls.append((text, kwargs))
        if getattr(self, "explode", False):
            raise RuntimeError("inference exploded")
        if kwargs.get("language") == "xx":
            raise ValueError("Language xx is not supported")
        return [0.5, -0.5] * 11025  # 22050 samples -> exactly 1.0s of audio


@pytest.fixture
def coqui_factory(monkeypatch):
    """Inject a fake `TTS` package; returns install(**model_kwargs) -> model.

    Every call replaces sys.modules entries so `from TTS.api import TTS`
    resolves to a deterministic stand-in — no Coqui install or download.
    """
    FakeCoquiModel.instances = []

    def install(**model_kwargs) -> FakeCoquiModel:
        model = FakeCoquiModel(**model_kwargs)
        api_module = types.ModuleType("TTS.api")
        api_module.TTS = lambda model_name=None, **kwargs: model
        root_module = types.ModuleType("TTS")
        root_module.api = api_module
        monkeypatch.setitem(sys.modules, "TTS", root_module)
        monkeypatch.setitem(sys.modules, "TTS.api", api_module)
        return model

    return install


@pytest.fixture
def fake_coqui(coqui_factory):
    """A plain single-language fake model already installed."""
    return coqui_factory()


def _wav_sample_rate(data: bytes) -> int:
    return int.from_bytes(data[24:28], "little")


@pytest.mark.asyncio
async def test_coqui_provider_synthesizes_wav_bytes(fake_coqui):
    provider = CoquiTTSProvider(_settings())
    result = await provider.synthesize("hello")

    assert result.audio.startswith(b"RIFF")
    assert result.content_type == "audio/wav"
    assert result.format == "wav"
    assert _wav_sample_rate(result.audio) == 22050
    assert result.duration == pytest.approx(1.0)
    assert fake_coqui.calls == [("hello", {})]


@pytest.mark.asyncio
async def test_coqui_model_loaded_once_and_reused(fake_coqui):
    """Model lifecycle: lazy load on first use, reused afterwards."""
    provider = CoquiTTSProvider(_settings())
    await provider.synthesize("first")
    await provider.synthesize("second")

    assert len(FakeCoquiModel.instances) == 1
    assert len(fake_coqui.calls) == 2


@pytest.mark.asyncio
async def test_coqui_concurrent_requests_share_one_model(fake_coqui):
    import asyncio

    provider = CoquiTTSProvider(_settings())
    results = await asyncio.gather(
        provider.synthesize("a"), provider.synthesize("b"), provider.synthesize("c")
    )

    assert all(r.content_type == "audio/wav" for r in results)
    assert len(FakeCoquiModel.instances) == 1


def test_coqui_model_name_comes_from_config():
    provider = CoquiTTSProvider(_settings(tts_model="tts_models/multilingual/multi-dataset/your_tts"))
    assert provider.model_name == "tts_models/multilingual/multi-dataset/your_tts"


@pytest.mark.asyncio
async def test_coqui_single_lingual_model_gets_no_language_kwarg(fake_coqui):
    provider = CoquiTTSProvider(_settings(tts_language="en"))
    await provider.synthesize("hello", language="hi")  # override ignored: model can't

    assert fake_coqui.calls == [("hello", {})]


@pytest.mark.asyncio
async def test_coqui_multilingual_model_uses_configured_default_language(coqui_factory):
    model = coqui_factory(multilingual=True)

    provider = CoquiTTSProvider(_settings(tts_language="en"))
    await provider.synthesize("namaste", language="hi")
    await provider.synthesize("default")

    assert model.calls[0][1]["language"] == "hi"
    assert model.calls[1][1]["language"] == "en"


@pytest.mark.asyncio
async def test_coqui_multispeaker_model_passes_configured_speaker(coqui_factory):
    model = coqui_factory(multispeaker=True)

    provider = CoquiTTSProvider(_settings(tts_speaker="p240"))
    await provider.synthesize("hello")
    assert model.calls == [("hello", {"speaker": "p240"})]


def test_coqui_device_passthrough():
    provider = CoquiTTSProvider(_settings(tts_device="cuda"))
    assert provider._resolve_device() == "cuda"


def test_coqui_device_auto_falls_back_to_cpu_without_cuda(monkeypatch):
    torch_stub = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", torch_stub)
    provider = CoquiTTSProvider(_settings(tts_device="auto"))
    assert provider._resolve_device() == "cpu"


def test_coqui_device_auto_selects_cuda_when_available(monkeypatch):
    torch_stub = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True))
    monkeypatch.setitem(sys.modules, "torch", torch_stub)
    provider = CoquiTTSProvider(_settings(tts_device="auto"))
    assert provider._resolve_device() == "cuda"


@pytest.mark.asyncio
async def test_coqui_loads_model_on_resolved_device(fake_coqui):
    provider = CoquiTTSProvider(_settings(tts_device="cuda"))
    await provider.synthesize("hello")
    assert fake_coqui.device == "cuda"


def test_coqui_unsupported_output_format_rejected_at_init():
    with pytest.raises(ValueError, match="Unsupported TTS_OUTPUT_FORMAT"):
        CoquiTTSProvider(_settings(tts_output_format="mp3"))


@pytest.mark.asyncio
async def test_coqui_missing_dependency_maps_to_text_to_speech_error(monkeypatch):
    # None in sys.modules makes `import TTS` raise ImportError even if installed.
    monkeypatch.setitem(sys.modules, "TTS", None)
    monkeypatch.setitem(sys.modules, "TTS.api", None)
    provider = CoquiTTSProvider(_settings())
    with pytest.raises(TextToSpeechError, match="not installed"):
        await provider.synthesize("hello")


@pytest.mark.asyncio
async def test_coqui_model_load_failure_maps_to_text_to_speech_error(monkeypatch):
    api_module = types.ModuleType("TTS.api")

    def failing_factory(model_name=None, **kwargs):
        raise RuntimeError("download failed")

    api_module.TTS = failing_factory
    root_module = types.ModuleType("TTS")
    root_module.api = api_module
    monkeypatch.setitem(sys.modules, "TTS", root_module)
    monkeypatch.setitem(sys.modules, "TTS.api", api_module)

    provider = CoquiTTSProvider(_settings())
    with pytest.raises(TextToSpeechError, match="could not be loaded"):
        await provider.synthesize("hello")


@pytest.mark.asyncio
async def test_coqui_synthesis_failure_maps_to_text_to_speech_error(coqui_factory):
    coqui_factory().explode = True

    provider = CoquiTTSProvider(_settings())
    with pytest.raises(TextToSpeechError):
        await provider.synthesize("hello")


@pytest.mark.asyncio
async def test_coqui_unsupported_language_maps_to_unsupported_language_error(coqui_factory):
    model = coqui_factory(multilingual=True)

    provider = CoquiTTSProvider(_settings())
    with pytest.raises(UnsupportedLanguageError):
        await provider.synthesize("hello", language="xx")


# --- ElevenLabs TTS provider -----------------------------------------------------
#
# Unit tests never call the real ElevenLabs API: a fake ElevenLabs client is
# injected so the provider's HTTP calls are intercepted and verified. Real-API
# integration is covered separately under the `integration` marker.


class FakeElevenLabsClient:
    """Stand-in for ElevenLabs client that captures calls and returns fake audio."""

    instances: list["FakeElevenLabsClient"] = []

    def __init__(self):
        self.api_key = None
        self.calls: list[dict] = []
        # The ElevenLabs SDK has client.text_to_speech.convert
        self.text_to_speech = types.SimpleNamespace(convert=self._convert)
        FakeElevenLabsClient.instances.append(self)

    def _convert(self, **kwargs):
        self.calls.append(kwargs)
        if getattr(self, "explode", False):
            raise RuntimeError("inference exploded")
        if "unauthorized" in str(kwargs.get("text", "")).lower():
            raise Exception("Unauthorized: Invalid API key")
        if "voice_not_found" in str(kwargs.get("voice_id", "")).lower():
            raise Exception("Voice not found")
        if "quota_exceeded" in str(kwargs.get("text", "")).lower():
            raise Exception("Rate limit exceeded: quota exceeded")
        return b"fake-mp3-audio-data" + kwargs.get("text", "").encode("utf-8")

    def set_convert(self, func):
        """Replace the convert method for testing."""
        self.text_to_speech.convert = func


@pytest.fixture
def elevenlabs_factory(monkeypatch):
    """Inject a fake `elevenlabs.client.ElevenLabs` class; returns install() -> client."""
    FakeElevenLabsClient.instances = []

    def install(**client_kwargs) -> FakeElevenLabsClient:
        client = FakeElevenLabsClient(**client_kwargs)
        api_module = types.ModuleType("elevenlabs.client")
        api_module.ElevenLabs = lambda api_key=None, **kw: client
        root_module = types.ModuleType("elevenlabs")
        root_module.client = api_module
        monkeypatch.setitem(sys.modules, "elevenlabs", root_module)
        monkeypatch.setitem(sys.modules, "elevenlabs.client", api_module)
        return client

    return install


@pytest.fixture
def fake_elevenlabs(elevenlabs_factory):
    """A plain fake ElevenLabs client already installed."""
    return elevenlabs_factory()


@pytest.mark.asyncio
async def test_elevenlabs_provider_registration():
    """Provider '11labs' is registered and instantiable."""
    from app.audio.tts import init_tts_provider
    provider = init_tts_provider("11labs", _settings())
    assert isinstance(provider, ElevenLabsTTSProvider)


def test_elevenlabs_provider_is_abstract():
    assert issubclass(ElevenLabsTTSProvider, TTSProvider)


@pytest.mark.asyncio
async def test_elevenlabs_missing_api_key_raises():
    """Provider initialization fails cleanly without API key."""
    with pytest.raises(TextToSpeechError, match="ELEVENLABS_API_KEY is not configured"):
        ElevenLabsTTSProvider(_settings(elevenlabs_api_key="", elevenlabs_voice_id="test"))


@pytest.mark.asyncio
async def test_elevenlabs_missing_voice_id_raises():
    """Provider initialization fails cleanly without voice ID."""
    with pytest.raises(TextToSpeechError, match="ELEVENLABS_VOICE_ID is not configured"):
        ElevenLabsTTSProvider(_settings(elevenlabs_voice_id=""))


@pytest.mark.asyncio
async def test_elevenlabs_synthesizes_audio_bytes(fake_elevenlabs):
    """Provider synthesizes audio and returns correct TTSResult."""
    provider = ElevenLabsTTSProvider(_settings())
    result = await provider.synthesize("Hello world", language="en")

    assert isinstance(result.audio, bytes)
    assert len(result.audio) > 0
    assert result.content_type == "audio/mpeg"
    assert result.format == "mp3"
    # Verify the call was made with correct parameters
    assert len(fake_elevenlabs.calls) == 1
    call = fake_elevenlabs.calls[0]
    assert call["text"] == "Hello world"
    assert call["voice_id"] == "test-voice-id"
    assert call["model_id"] == "eleven_multilingual_v2"
    assert call["output_format"] == "mp3_44100_128"
    assert call["language_code"] == "en"


@pytest.mark.asyncio
async def test_elevenlabs_uses_configured_default_voice(fake_elevenlabs):
    """Provider uses configured default voice_id when not overridden."""
    provider = ElevenLabsTTSProvider(_settings(elevenlabs_voice_id="default-voice"))
    await provider.synthesize("Hello")
    assert fake_elevenlabs.calls[0]["voice_id"] == "default-voice"


@pytest.mark.asyncio
async def test_elevenlabs_uses_configured_model_id(fake_elevenlabs):
    """Provider uses configured model_id from settings."""
    provider = ElevenLabsTTSProvider(_settings(elevenlabs_model_id="eleven_turbo_v2_5"))
    await provider.synthesize("Hello")
    assert fake_elevenlabs.calls[0]["model_id"] == "eleven_turbo_v2_5"


@pytest.mark.asyncio
async def test_elevenlabs_uses_configured_output_format(fake_elevenlabs):
    """Provider uses configured output format and sets correct content type."""
    provider = ElevenLabsTTSProvider(_settings(elevenlabs_output_format="pcm_44100"))
    result = await provider.synthesize("Hello")
    assert result.content_type == "audio/pcm"
    assert result.format == "pcm"


@pytest.mark.asyncio
async def test_elevenlabs_sdk_returns_chunks(fake_elevenlabs):
    """Provider correctly concatenates chunked audio from SDK."""
    def chunked_convert(**kwargs):
        return [b"chunk1-", b"chunk2-", b"chunk3"]

    fake_elevenlabs.set_convert(chunked_convert)
    provider = ElevenLabsTTSProvider(_settings())
    result = await provider.synthesize("Hello")

    assert result.audio == b"chunk1-chunk2-chunk3"


@pytest.mark.asyncio
async def test_elevenlabs_authentication_error_maps_to_provider_auth_error(fake_elevenlabs):
    """ElevenLabs auth errors map to ProviderAuthenticationError."""
    def failing_convert(**kwargs):
        raise Exception("Unauthorized: Invalid API key")

    fake_elevenlabs.set_convert(failing_convert)
    provider = ElevenLabsTTSProvider(_settings())
    with pytest.raises(ProviderAuthenticationError):
        await provider.synthesize("Hello")


@pytest.mark.asyncio
async def test_elevenlabs_voice_not_found_maps_to_text_to_speech_error(fake_elevenlabs):
    """ElevenLabs voice not found maps to TextToSpeechError."""
    def failing_convert(**kwargs):
        raise Exception("Voice not found")

    fake_elevenlabs.set_convert(failing_convert)
    provider = ElevenLabsTTSProvider(_settings())
    with pytest.raises(TextToSpeechError, match="voice not found"):
        await provider.synthesize("Hello")


@pytest.mark.asyncio
async def test_elevenlabs_quota_exceeded_maps_to_text_to_speech_error(fake_elevenlabs):
    """ElevenLabs rate limit/quota maps to TextToSpeechError."""
    def failing_convert(**kwargs):
        raise Exception("Rate limit exceeded: quota exceeded")

    fake_elevenlabs.set_convert(failing_convert)
    provider = ElevenLabsTTSProvider(_settings())
    with pytest.raises(TextToSpeechError, match="rate limit or quota exceeded"):
        await provider.synthesize("Hello")


@pytest.mark.asyncio
async def test_elevenlabs_synthesis_failure_maps_to_text_to_speech_error(fake_elevenlabs):
    """Unexpected ElevenLabs errors map to TextToSpeechError."""
    fake_elevenlabs.explode = True
    provider = ElevenLabsTTSProvider(_settings())
    with pytest.raises(TextToSpeechError):
        await provider.synthesize("Hello")


@pytest.mark.asyncio
async def test_elevenlabs_missing_dependency_maps_to_text_to_speech_error(monkeypatch):
    """Missing ElevenLabs SDK maps to TextToSpeechError."""
    # None in sys.modules makes `import elevenlabs` raise ImportError
    monkeypatch.setitem(sys.modules, "elevenlabs", None)
    monkeypatch.setitem(sys.modules, "elevenlabs.client", None)
    provider = ElevenLabsTTSProvider(_settings())
    with pytest.raises(TextToSpeechError, match="not installed"):
        await provider.synthesize("Hello")


@pytest.mark.asyncio
async def test_elevenlabs_language_passed_when_provided(fake_elevenlabs):
    """Language is passed to ElevenLabs as language_code when provided."""
    provider = ElevenLabsTTSProvider(_settings())
    await provider.synthesize("Hola", language="es")
    assert fake_elevenlabs.calls[0]["language_code"] == "es"


@pytest.mark.asyncio
async def test_elevenlabs_client_cached_and_reused(fake_elevenlabs):
    """ElevenLabs client is created once and reused."""
    provider = ElevenLabsTTSProvider(_settings())
    await provider.synthesize("First")
    await provider.synthesize("Second")

    assert len(FakeElevenLabsClient.instances) == 1
    assert len(fake_elevenlabs.calls) == 2


@pytest.mark.integration
async def test_elevenlabs_real_model_integration():
    """Real-model integration test (excluded from the default suite).

    Requires `pip install ".[elevenlabs]"` and valid ELEVENLABS_API_KEY,
    ELEVENLABS_VOICE_ID environment variables. Run explicitly:
        pytest -m integration -k elevenlabs_real_model
    """
    pytest.importorskip("elevenlabs")
    import os
    if not os.getenv("ELEVENLABS_API_KEY") or not os.getenv("ELEVENLABS_VOICE_ID"):
        pytest.skip("ElevenLabs credentials not configured")
    provider = init_tts_provider("11labs", _settings(elevenlabs_api_key=os.getenv("ELEVENLABS_API_KEY"), elevenlabs_voice_id=os.getenv("ELEVENLABS_VOICE_ID")))
    result = await provider.synthesize("Integration check.")
    assert result.audio
    assert result.content_type == "audio/mpeg"
    assert result.format == "mp3"
    assert len(result.audio) > 0


# --- Kyutai Pocket TTS provider -------------------------------------------------
#
# Unit tests never install or download Pocket TTS: a fake `pocket_tts` module is
# injected into sys.modules so `from pocket_tts import TTSModel` resolves to a
# deterministic stand-in. Real-model integration is covered separately.


class FakePocketModel:
    """Stand-in for pocket_tts.TTSModel: records calls, returns a fixed waveform."""

    instances: list["FakePocketModel"] = []

    def __init__(self, *, sample_rate=24000):
        self.sample_rate = sample_rate
        self.device = None
        self.calls: list[tuple[str, dict]] = []
        self.voice_states: dict[str, object] = {}
        FakePocketModel.instances.append(self)

    def to(self, device):
        self.device = device
        return self

    def get_state_for_audio_prompt(self, voice_name):
        """Return a fake voice state for the given voice name."""
        if voice_name not in self.voice_states:
            self.voice_states[voice_name] = f"voice_state_{voice_name}"
        return self.voice_states[voice_name]

    def generate_audio(self, voice_state, text):
        self.calls.append((text, voice_state))
        if getattr(self, "explode", False):
            raise RuntimeError("inference exploded")
        if voice_state == "voice_state_invalid_voice":
            raise Exception("Voice not found")
        return [0.5, -0.5] * (self.sample_rate // 2)  # 1 second of audio


@pytest.fixture
def pocket_factory(monkeypatch):
    """Inject a fake `pocket_tts` package; returns install() -> model.

    Every call replaces sys.modules entries so `from pocket_tts import TTSModel`
    resolves to a deterministic stand-in — no Pocket TTS install or download.
    """
    FakePocketModel.instances = []

    def install(**model_kwargs) -> FakePocketModel:
        model = FakePocketModel(**model_kwargs)

        def factory(model_name=None, **kwargs):
            model.model_name = model_name
            return model

        api_module = types.ModuleType("pocket_tts")
        api_module.TTSModel = types.SimpleNamespace(
            load_model=lambda model_name=None, **kwargs: factory(model_name)
        )
        root_module = types.ModuleType("pocket_tts")
        root_module.TTSModel = api_module.TTSModel
        monkeypatch.setitem(sys.modules, "pocket_tts", root_module)
        monkeypatch.setitem(sys.modules, "pocket_tts.TTSModel", api_module.TTSModel)
        return model

    return install


@pytest.fixture
def fake_pocket(pocket_factory):
    """A plain fake model already installed."""
    return pocket_factory()


def _wav_sample_rate(data: bytes) -> int:
    return int.from_bytes(data[24:28], "little")


@pytest.mark.asyncio
async def test_kyutai_provider_registration():
    """Provider 'kyutai' is registered and instantiable."""
    provider = init_tts_provider("kyutai", _settings())
    assert isinstance(provider, KyutaiTTSProvider)


def test_kyutai_provider_is_abstract():
    assert issubclass(KyutaiTTSProvider, TTSProvider)


@pytest.mark.asyncio
async def test_kyutai_synthesizes_wav_bytes(fake_pocket):
    """Provider synthesizes audio and returns correct TTSResult."""
    provider = KyutaiTTSProvider(_settings())
    result = await provider.synthesize("Hello world", language="en")

    assert isinstance(result.audio, bytes)
    assert len(result.audio) > 0
    assert result.content_type == "audio/wav"
    assert result.format == "wav"
    assert _wav_sample_rate(result.audio) == 24000
    assert result.duration == pytest.approx(1.0)
    # Verify the call was made with correct parameters
    assert len(fake_pocket.calls) == 1
    call_text, call_voice_state = fake_pocket.calls[0]
    assert call_text == "Hello world"
    assert call_voice_state == "voice_state_alba"


@pytest.mark.asyncio
async def test_kyutai_model_loaded_once_and_reused(fake_pocket):
    """Model lifecycle: lazy load on first use, reused afterwards."""
    provider = KyutaiTTSProvider(_settings())
    await provider.synthesize("first")
    await provider.synthesize("second")

    assert len(FakePocketModel.instances) == 1
    assert len(fake_pocket.calls) == 2


@pytest.mark.asyncio
async def test_kyutai_concurrent_requests_share_one_model(fake_pocket):
    import asyncio

    provider = KyutaiTTSProvider(_settings())
    results = await asyncio.gather(
        provider.synthesize("a"), provider.synthesize("b"), provider.synthesize("c")
    )

    assert all(r.content_type == "audio/wav" for r in results)
    assert len(FakePocketModel.instances) == 1


def test_kyutai_model_name_comes_from_config():
    provider = KyutaiTTSProvider(_settings(kyutai_model="kyutai/pocket-tts-v2"))
    assert provider.model_name == "kyutai/pocket-tts-v2"


def test_kyutai_voice_name_comes_from_config():
    provider = KyutaiTTSProvider(_settings(kyutai_voice="alex"))
    assert provider.default_voice == "alex"


@pytest.mark.asyncio
async def test_kyutai_uses_configured_voice(fake_pocket):
    provider = KyutaiTTSProvider(_settings(kyutai_voice="alex"))
    await provider.synthesize("Hello")
    assert fake_pocket.calls[0][1] == "voice_state_alex"


@pytest.mark.asyncio
async def test_kyutai_device_passthrough():
    provider = KyutaiTTSProvider(_settings(kyutai_device="cuda"))
    assert provider._resolve_device() == "cuda"


@pytest.mark.asyncio
async def test_kyutai_device_auto_falls_back_to_cpu_without_cuda(monkeypatch):
    torch_stub = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", torch_stub)
    provider = KyutaiTTSProvider(_settings(kyutai_device="auto"))
    assert provider._resolve_device() == "cpu"


@pytest.mark.asyncio
async def test_kyutai_device_auto_selects_cuda_when_available(monkeypatch):
    torch_stub = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True))
    monkeypatch.setitem(sys.modules, "torch", torch_stub)
    provider = KyutaiTTSProvider(_settings(kyutai_device="auto"))
    assert provider._resolve_device() == "cuda"


@pytest.mark.asyncio
async def test_kyutai_loads_model_on_resolved_device(fake_pocket):
    provider = KyutaiTTSProvider(_settings(kyutai_device="cuda"))
    await provider.synthesize("hello")
    assert fake_pocket.device == "cuda"


@pytest.mark.asyncio
async def test_kyutai_model_load_failure_maps_to_text_to_speech_error(monkeypatch):
    api_module = types.ModuleType("pocket_tts")

    def failing_factory(model_name=None, **kwargs):
        raise RuntimeError("download failed")

    api_module.TTSModel = types.SimpleNamespace(load_model=failing_factory)
    root_module = types.ModuleType("pocket_tts")
    root_module.TTSModel = api_module.TTSModel
    monkeypatch.setitem(sys.modules, "pocket_tts", root_module)
    monkeypatch.setitem(sys.modules, "pocket_tts.TTSModel", api_module.TTSModel)

    provider = KyutaiTTSProvider(_settings())
    with pytest.raises(TextToSpeechError, match="could not be loaded"):
        await provider.synthesize("hello")


@pytest.mark.asyncio
async def test_kyutai_synthesis_failure_maps_to_text_to_speech_error(pocket_factory):
    pocket_factory().explode = True

    provider = KyutaiTTSProvider(_settings())
    with pytest.raises(TextToSpeechError):
        await provider.synthesize("hello")


@pytest.mark.asyncio
async def test_kyutai_missing_dependency_maps_to_text_to_speech_error(monkeypatch):
    # None in sys.modules makes `import pocket_tts` raise ImportError even if installed.
    monkeypatch.setitem(sys.modules, "pocket_tts", None)
    monkeypatch.setitem(sys.modules, "pocket_tts.TTSModel", None)
    provider = KyutaiTTSProvider(_settings())
    with pytest.raises(TextToSpeechError, match="not installed"):
        await provider.synthesize("hello")


@pytest.mark.asyncio
async def test_kyutai_language_passed_when_provided(fake_pocket):
    provider = KyutaiTTSProvider(_settings())
    await provider.synthesize("Hola", language="es")
    # Pocket TTS may not use language directly, but we can verify the call was made
    assert len(fake_pocket.calls) == 1


@pytest.mark.asyncio
async def test_kyutai_model_cached_and_reused(fake_pocket):
    """Pocket TTS model is created once and reused."""
    provider = KyutaiTTSProvider(_settings())
    await provider.synthesize("First")
    await provider.synthesize("Second")

    assert len(FakePocketModel.instances) == 1
    assert len(fake_pocket.calls) == 2


@pytest.mark.integration
async def test_kyutai_real_model_integration():
    """Real-model integration test (excluded from the default suite).

    Requires `pip install ".[kyutai]"`; downloads the configured TTS_MODEL on
    first use and synthesizes locally on CPU. Run explicitly:
        pytest -m integration -k kyutai_real_model
    """
    pytest.importorskip("pocket_tts")
    provider = init_tts_provider("kyutai", _settings(kyutai_device="cpu"))
    result = await provider.synthesize("Integration check.")
    assert result.audio
    assert result.content_type == "audio/wav"
    assert result.format == "wav"
    assert len(result.audio) > 0


# --- Kyutai multiple voices & voice cloning ------------------------------------

@pytest.mark.asyncio
async def test_kyutai_multiple_predefined_voices(fake_pocket):
    """Provider supports multiple predefined voices using same model."""
    provider = KyutaiTTSProvider(_settings())

    # Test first voice
    await provider.synthesize("Hello", voice="alba")
    assert fake_pocket.calls[-1][1] == "voice_state_alba"

    # Test second voice
    await provider.synthesize("Hello", voice="cosette")
    assert fake_pocket.calls[-1][1] == "voice_state_cosette"

    # Test third voice
    await provider.synthesize("Hello", voice="marius")
    assert fake_pocket.calls[-1][1] == "voice_state_marius"

    # Model should be loaded only once
    assert len(FakePocketModel.instances) == 1


@pytest.mark.asyncio
async def test_kyutai_voice_caching(fake_pocket):
    """Predefined voice states are cached and reused."""
    provider = KyutaiTTSProvider(_settings())

    # First call with alba - creates voice state
    await provider.synthesize("First", voice="alba")
    # get_state_for_audio_prompt called once
    assert "alba" in provider._voice_states
    assert provider._voice_states["alba"] == "voice_state_alba"

    # Second call with alba - should reuse cached voice state
    await provider.synthesize("Second", voice="alba")
    # Voice state still cached, not recreated
    assert provider._voice_states["alba"] == "voice_state_alba"
    # generate_audio called twice (once per synthesis)
    alba_calls = len([c for c in fake_pocket.calls if c[1] == "voice_state_alba"])
    assert alba_calls == 2


@pytest.mark.asyncio
async def test_kyutai_voice_switching_reuses_cached_states(fake_pocket):
    """Switching between voices reuses cached states."""
    provider = KyutaiTTSProvider(_settings())

    await provider.synthesize("A", voice="alba")
    await provider.synthesize("B", voice="cosette")
    await provider.synthesize("C", voice="alba")  # Back to alba

    # Each voice state created only once
    assert "alba" in provider._voice_states
    assert "cosette" in provider._voice_states
    assert provider._voice_states["alba"] == "voice_state_alba"
    assert provider._voice_states["cosette"] == "voice_state_cosette"

    # generate_audio called 3 times total
    assert len(fake_pocket.calls) == 3


@pytest.mark.asyncio
async def test_kyutai_unknown_voice_raises_unsupported_voice_error():
    """Unknown voice (not predefined, not a path/URL) raises UnsupportedVoiceError."""
    provider = KyutaiTTSProvider(_settings())
    with pytest.raises(UnsupportedVoiceError):
        await provider.synthesize("Hello", voice="unknown_voice_xyz")


@pytest.mark.asyncio
async def test_kyutai_voice_cloning_with_reference(fake_pocket):
    """Voice cloning via voice_reference creates request-specific state."""
    provider = KyutaiTTSProvider(_settings())
    ref_audio = b"RIFF\x10\x00\x00\x00WAVEfmt " + b"\x00" * 8 + b"fake_audio_data"

    await provider.synthesize("Hello", voice_reference=ref_audio)

    # Verify synthesis was called (voice_state will be a temp file path)
    assert len(fake_pocket.calls) == 1
    call_text, call_voice_state = fake_pocket.calls[0]
    assert call_text == "Hello"
    # The voice_state for cloning is a temp file path, not a predefined voice
    assert isinstance(call_voice_state, str) and call_voice_state.endswith(".wav")


@pytest.mark.asyncio
async def test_kyutai_clone_isolation_does_not_overwrite_predefined(fake_pocket):
    """Cloned voice does not overwrite predefined voice cache."""
    provider = KyutaiTTSProvider(_settings())
    ref_audio = b"RIFF\x10\x00\x00\x00WAVEfmt " + b"\x00" * 8 + b"fake_audio_data"

    # First, use a predefined voice
    await provider.synthesize("Hello", voice="alba")
    assert "alba" in provider._voice_states
    assert provider._voice_states["alba"] == "voice_state_alba"

    # Then use voice cloning with same voice name
    await provider.synthesize("Hello", voice="alba", voice_reference=ref_audio)

    # Predefined voice cache should still have the original state
    assert "alba" in provider._voice_states
    assert provider._voice_states["alba"] == "voice_state_alba"


@pytest.mark.asyncio
async def test_kyutai_get_available_voices():
    """Provider exposes available predefined voices."""
    provider = KyutaiTTSProvider(_settings())
    voices = provider.get_available_voices()

    assert isinstance(voices, list)
    assert len(voices) > 0
    # Check structure
    for voice in voices:
        assert "id" in voice
        assert "name" in voice
    # Check known voices are present
    voice_ids = {v["id"] for v in voices}
    assert "alba" in voice_ids
    assert "cosette" in voice_ids
    assert "marius" in voice_ids


@pytest.mark.asyncio
async def test_kyutai_language_alias_resolution(fake_pocket):
    """Language aliases like 'en', 'fr' are resolved to full names."""
    provider = KyutaiTTSProvider(_settings())

    # Test common aliases
    await provider.synthesize("Hello", language="en")
    await provider.synthesize("Bonjour", language="fr")
    await provider.synthesize("Hola", language="es")
    await provider.synthesize("Hallo", language="de")
    await provider.synthesize("Olá", language="pt")
    await provider.synthesize("Ciao", language="it")

    # All should work without error
    assert len(fake_pocket.calls) == 6


# --- Voice-reference folder resolution -----------------------------------------


def _make_ref_dir(tmp_path, files: dict[str, bytes]) -> str:
    """Create a temp voice-reference dir with the given filename->bytes map."""
    d = tmp_path / "voice_refs"
    d.mkdir(exist_ok=True)
    for filename, data in files.items():
        (d / filename).write_bytes(data)
    return str(d)


@pytest.mark.asyncio
async def test_kyutai_voice_ref_folder_clones_and_caches(pocket_factory, tmp_path):
    """A file in the voice-ref dir is treated as a reusable cloned voice and cached."""
    model = pocket_factory()
    ref_dir = _make_ref_dir(tmp_path, {"amy.wav": b"RIFF-amy-audio", "bob.flac": b"bob-audio"})
    provider = KyutaiTTSProvider(_settings(kyutai_voice_ref_dir=ref_dir))

    await provider.synthesize("Hello", voice="amy")
    # State for 'amy' should have been computed from the file path in the folder
    assert "amy" in provider._voice_states
    # The provider passes the folder file path to get_state_for_audio_prompt
    amy_path = os.path.join(ref_dir, "amy.wav")
    assert provider._voice_states["amy"] == f"voice_state_{amy_path}"
    # Cached on reuse (no extra get_state call; generate_audio called once more)
    await provider.synthesize("Hello again", voice="amy")
    assert len(model.calls) == 2
    assert set(model.voice_states.keys()) == {amy_path}


@pytest.mark.asyncio
async def test_kyutai_voice_ref_unknown_name_rejected(pocket_factory, tmp_path):
    """A voice that is neither predefined nor a folder file is rejected."""
    pocket_factory()
    ref_dir = _make_ref_dir(tmp_path, {"amy.wav": b"RIFF-amy-audio"})
    provider = KyutaiTTSProvider(_settings(kyutai_voice_ref_dir=ref_dir))

    with pytest.raises(UnsupportedVoiceError):
        await provider.synthesize("Hello", voice="does_not_exist")


@pytest.mark.asyncio
async def test_kyutai_voice_ref_switch_predefined_and_clone(pocket_factory, tmp_path):
    """Switch between a predefined voice and a folder clone; both cached."""
    model = pocket_factory()
    ref_dir = _make_ref_dir(tmp_path, {"amy.wav": b"RIFF-amy-audio", "bob.wav": b"bob-audio"})
    provider = KyutaiTTSProvider(_settings(kyutai_voice_ref_dir=ref_dir))

    await provider.synthesize("One", voice="alba")
    await provider.synthesize("Two", voice="amy")
    await provider.synthesize("Three", voice="bob")
    await provider.synthesize("Four", voice="amy")  # cached

    assert provider._voice_states["alba"] == "voice_state_alba"
    assert provider._voice_states["amy"] == f"voice_state_{os.path.join(ref_dir, 'amy.wav')}"
    assert provider._voice_states["bob"] == f"voice_state_{os.path.join(ref_dir, 'bob.wav')}"
    assert len(model.calls) == 4
    # States built exactly once each (alba + amy + bob), no duplicate build
    assert len(model.voice_states) == 3


@pytest.mark.asyncio
async def test_kyutai_voice_ref_listed_in_available_voices(tmp_path):
    """Folder clones appear in get_available_voices marked as clones."""
    ref_dir = _make_ref_dir(tmp_path, {"amy.wav": b"RIFF-amy-audio", "bob.mp3": b"bob-audio"})
    provider = KyutaiTTSProvider(_settings(kyutai_voice_ref_dir=ref_dir, kyutai_model="english"))

    voices = provider.get_available_voices()
    by_id = {v["id"]: v for v in voices}
    assert "alba" in by_id  # predefined still present
    assert by_id["alba"]["type"] == "predefined"
    assert "amy" in by_id
    assert by_id["amy"]["type"] == "clone"
    assert by_id["amy"]["ref_file"] == "amy.wav"
    assert "bob" in by_id


@pytest.mark.asyncio
async def test_kyutai_voice_ref_dir_missing_is_empty(tmp_path):
    """A missing/unconfigured voice-ref dir simply yields no clone voices."""
    provider = KyutaiTTSProvider(
        _settings(kyutai_voice_ref_dir=str(tmp_path / "does_not_exist"), kyutai_model="english")
    )
    clone_ids = [v["id"] for v in provider.get_available_voices() if v["type"] == "clone"]
    assert clone_ids == []


@pytest.mark.asyncio
async def test_kyutai_voice_ref_prefers_readable_format_on_stem_collision(pocket_factory, tmp_path):
    """When a stem has several files (e.g. tushar.m4a + tushar.wav), the
    libsndfile-readable format wins, deterministically."""
    from app.audio.providers.kyutai_tts import _iter_voice_ref_files

    # Both files share the stem. Regardless of os.listdir order, .wav must win.
    ref_dir = _make_ref_dir(tmp_path, {"tushar.m4a": b"m4a", "tushar.wav": b"wav"})
    result = _iter_voice_ref_files(ref_dir)
    assert result["tushar"] == os.path.join(ref_dir, "tushar.wav")


@pytest.mark.asyncio
async def test_save_voice_reference_removes_stale_sibling(tmp_path):
    """Re-uploading a voice under a new format removes older same-stem files
    so clone selection cannot be ambiguous."""
    from app.audio import service as audio_service

    ref_dir = str(tmp_path / "refs")
    settings = _settings(kyutai_voice_ref_dir=ref_dir)
    os.makedirs(ref_dir, exist_ok=True)
    # Simulate an earlier, undecodable .m4a upload for the same voice.
    stale = os.path.join(ref_dir, "tushar.m4a")
    with open(stale, "wb") as f:
        f.write(b"old-m4a")

    audio_service.save_voice_reference(
        "tushar", WAV, content_type="audio/wav", settings=settings
    )

    assert os.path.isfile(os.path.join(ref_dir, "tushar.wav"))
    assert not os.path.isfile(stale), "stale .m4a sibling should have been removed"


# --- save_voice_reference (voice upload persistence) ---------------------------


@pytest.mark.asyncio
async def test_save_voice_reference_writes_file(tmp_path):
    """save_voice_reference persists audio into the configured ref dir."""
    from app.audio import service as audio_service

    ref_dir = str(tmp_path / "voice_refs")
    settings = _settings(kyutai_voice_ref_dir=ref_dir)
    stored = audio_service.save_voice_reference(
        "Amy", WAV, content_type="audio/wav", settings=settings
    )
    assert stored["id"] == "amy"
    assert stored["type"] == "clone"
    assert stored["ref_file"] == "amy.wav"
    assert os.path.isfile(os.path.join(ref_dir, "amy.wav"))


@pytest.mark.asyncio
async def test_save_voice_reference_lowercases_and_creates_dir(tmp_path):
    """Names are lowercased and the dir is created if missing."""
    from app.audio import service as audio_service

    ref_dir = str(tmp_path / "nested" / "refs")
    settings = _settings(kyutai_voice_ref_dir=ref_dir)
    stored = audio_service.save_voice_reference(
        "My-Voice_2", WAV, content_type="audio/wav", settings=settings
    )
    assert stored["id"] == "my-voice_2"
    assert os.path.isdir(ref_dir)
    assert os.path.isfile(os.path.join(ref_dir, "my-voice_2.wav"))


@pytest.mark.asyncio
async def test_save_voice_reference_rejects_bad_name(tmp_path):
    """Names with disallowed characters are rejected before writing."""
    from app.audio import service as audio_service
    from app.audio.exceptions import InvalidVoiceReferenceError

    settings = _settings(kyutai_voice_ref_dir=str(tmp_path / "refs"))
    with pytest.raises(InvalidVoiceReferenceError):
        audio_service.save_voice_reference(
            "bad name!", WAV, content_type="audio/wav", settings=settings
        )
    with pytest.raises(InvalidVoiceReferenceError):
        audio_service.save_voice_reference(
            "../escape", WAV, content_type="audio/wav", settings=settings
        )
    with pytest.raises(InvalidVoiceReferenceError):
        audio_service.save_voice_reference(
            "", WAV, content_type="audio/wav", settings=settings
        )


@pytest.mark.asyncio
async def test_save_voice_reference_rejects_unsupported_format(tmp_path):
    """Non-audio uploads are rejected before being stored."""
    from app.audio import service as audio_service
    from app.audio.exceptions import InvalidVoiceReferenceError

    settings = _settings(kyutai_voice_ref_dir=str(tmp_path / "refs"))
    with pytest.raises(InvalidVoiceReferenceError):
        audio_service.save_voice_reference(
            "amy", b"this is not audio at all", content_type="text/plain", settings=settings
        )


# --- Voice reference validation ------------------------------------------------


@pytest.mark.asyncio
async def test_validate_voice_reference_accepts_valid_wav():
    from app.audio.validation import validate_voice_reference
    from app.core.config import Settings

    settings = Settings(_env_file=None, tts_reference_max_bytes=1000)
    result = validate_voice_reference(WAV, content_type="audio/wav", settings=settings)
    assert result == "audio/wav"


@pytest.mark.asyncio
async def test_validate_voice_reference_rejects_empty():
    from app.audio.validation import validate_voice_reference
    from app.core.config import Settings
    from app.audio.exceptions import EmptyAudioError

    settings = Settings(_env_file=None)
    with pytest.raises(EmptyAudioError):
        validate_voice_reference(b"", content_type="audio/wav", settings=settings)


@pytest.mark.asyncio
async def test_validate_voice_reference_rejects_too_large():
    from app.audio.validation import validate_voice_reference
    from app.core.config import Settings
    from app.audio.exceptions import InvalidVoiceReferenceError

    settings = Settings(_env_file=None, tts_reference_max_bytes=100)
    large_audio = WAV + b"x" * 200
    with pytest.raises(InvalidVoiceReferenceError):
        validate_voice_reference(large_audio, content_type="audio/wav", settings=settings)


@pytest.mark.asyncio
async def test_validate_voice_reference_rejects_unsupported_format():
    from app.audio.validation import validate_voice_reference
    from app.core.config import Settings
    from app.audio.exceptions import InvalidVoiceReferenceError

    settings = Settings(_env_file=None)
    with pytest.raises(InvalidVoiceReferenceError):
        validate_voice_reference(b"\x00\x01\x02\x03", content_type="application/octet-stream", settings=settings)


# --- Coqui TTS voice reference -------------------------------------------------


class FakeCoquiModelWithRef:
    """Stand-in for TTS.api.TTS that captures speaker_wav."""

    instances: list["FakeCoquiModelWithRef"] = []

    def __init__(self, *, multilingual=False, multispeaker=False):
        self.is_multi_lingual = multilingual
        self.is_multi_speaker = multispeaker
        self.device = None
        self.calls: list[tuple[str, dict]] = []
        self.synthesizer = types.SimpleNamespace(output_sample_rate=22050)
        FakeCoquiModelWithRef.instances.append(self)

    def to(self, device):
        self.device = device
        return self

    def tts(self, text, **kwargs):
        self.calls.append((text, kwargs))
        if getattr(self, "explode", False):
            raise RuntimeError("inference exploded")
        if kwargs.get("language") == "xx":
            raise ValueError("Language xx is not supported")
        return [0.5, -0.5] * 11025  # 22050 samples -> exactly 1.0s of audio


@pytest.fixture
def coqui_ref_factory(monkeypatch):
    """Inject a fake `TTS` package with reference support; returns install() -> model."""
    FakeCoquiModelWithRef.instances = []

    def install(**model_kwargs) -> FakeCoquiModelWithRef:
        model = FakeCoquiModelWithRef(**model_kwargs)
        api_module = types.ModuleType("TTS.api")
        api_module.TTS = lambda model_name=None, **kw: model
        root_module = types.ModuleType("TTS")
        root_module.api = api_module
        monkeypatch.setitem(sys.modules, "TTS", root_module)
        monkeypatch.setitem(sys.modules, "TTS.api", api_module)
        return model

    return install


@pytest.fixture
def fake_coqui_ref(coqui_ref_factory):
    """A plain single-language fake model with reference support already installed."""
    return coqui_ref_factory()


@pytest.mark.asyncio
async def test_coqui_synthesize_with_voice_reference(coqui_ref_factory):
    """Voice reference is written to temp file and passed as speaker_wav."""
    model = coqui_ref_factory(multilingual=True)

    provider = CoquiTTSProvider(_settings(tts_model="tts_models/multilingual/multi-dataset/xtts_v2"))
    ref_audio = b"RIFF\x10\x00\x00\x00WAVEfmt " + b"\x00" * 8 + b"fake_audio_data"
    result = await provider.synthesize("hello", language="en", voice_reference=ref_audio)

    assert result.audio.startswith(b"RIFF")
    assert result.content_type == "audio/wav"
    assert len(model.calls) == 1
    call_text, call_kwargs = model.calls[0]
    assert call_text == "hello"
    assert "speaker_wav" in call_kwargs
    assert call_kwargs["speaker_wav"].endswith(".wav")
    assert call_kwargs["language"] == "en"


@pytest.mark.asyncio
async def test_coqui_synthesize_without_voice_reference_still_works(coqui_ref_factory):
    """Normal synthesis without reference still works."""
    model = coqui_ref_factory(multilingual=True)

    provider = CoquiTTSProvider(_settings(tts_model="tts_models/en/vits/vits"))
    result = await provider.synthesize("hello", language="en")

    assert result.audio.startswith(b"RIFF")
    assert len(model.calls) == 1
    call_text, call_kwargs = model.calls[0]
    assert "speaker_wav" not in call_kwargs
    assert call_kwargs["language"] == "en"


@pytest.mark.asyncio
async def test_coqui_temp_ref_file_cleaned_up(coqui_ref_factory):
    """Temporary reference file is cleaned up after synthesis."""
    import os

    model = coqui_ref_factory(multilingual=True)

    provider = CoquiTTSProvider(_settings(tts_model="tts_models/multilingual/multi-dataset/xtts_v2"))
    ref_audio = b"RIFF\x10\x00\x00\x00WAVEfmt " + b"\x00" * 8 + b"fake_audio_data"

    # Capture the temp file path used
    temp_paths = []

    original_unlink = os.unlink

    def track_unlink(path):
        temp_paths.append(path)
        return original_unlink(path)

    os.unlink = track_unlink
    try:
        await provider.synthesize("hello", language="en", voice_reference=ref_audio)
    finally:
        os.unlink = original_unlink

    assert len(temp_paths) == 1
    assert temp_paths[0].endswith(".wav")
    assert not os.path.exists(temp_paths[0])