import base64
import json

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
)
from app.audio.providers.google_stt import GoogleSTTProvider
from app.audio.providers.gtts_tts import GTTSProvider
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
        "tts_provider": "gtts",
        "tts_language": "en",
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
    assert isinstance(init_tts_provider("gtts", _settings()), GTTSProvider)


def test_init_tts_provider_unknown_raises():
    with pytest.raises(ValueError, match="Unknown TTS_PROVIDER"):
        init_tts_provider("nope", _settings())


def test_providers_are_abstract():
    assert issubclass(MockSTTProvider, STTProvider)
    assert issubclass(OpenAISTTProvider, STTProvider)
    assert issubclass(GoogleSTTProvider, STTProvider)
    assert issubclass(MockTTSProvider, TTSProvider)
    assert issubclass(GTTSProvider, TTSProvider)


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


def test_get_tts_provider_defaults_to_gtts(monkeypatch):
    monkeypatch.setenv("TTS_PROVIDER", "gtts")
    from app.core.config import get_settings

    get_settings.cache_clear()
    monkeypatch.setattr(tts_module, "_tts_provider", None)
    try:
        assert isinstance(get_tts_provider(), GTTSProvider)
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


# --- gTTS provider -----------------------------------------------------------


class FakeGTTS:
    def __init__(self, text, lang, **kwargs):
        self.text = text
        self.lang = lang

    def write_to_fp(self, fp):
        fp.write(b"FAKE-MP3-" + self.text.encode("utf-8"))


@pytest.mark.asyncio
async def test_gtts_provider_synthesizes_audio_bytes(monkeypatch):
    monkeypatch.setattr("gtts.gTTS", FakeGTTS)
    provider = GTTSProvider(_settings())
    result = await provider.synthesize("hello", language="en")
    assert result.audio == b"FAKE-MP3-hello"
    assert result.content_type == "audio/mpeg"
    assert result.format == "mp3"


@pytest.mark.asyncio
async def test_gtts_provider_uses_configured_default_language(monkeypatch):
    captured = {}

    class RecordingGTTS(FakeGTTS):
        def __init__(self, text, lang, **kwargs):
            super().__init__(text, lang, **kwargs)
            captured["lang"] = lang

    monkeypatch.setattr("gtts.gTTS", RecordingGTTS)
    provider = GTTSProvider(_settings(tts_language="hi"))
    await provider.synthesize("namaste")
    assert captured["lang"] == "hi"


@pytest.mark.asyncio
async def test_gtts_provider_unsupported_language(monkeypatch):
    class RejectingGTTS(FakeGTTS):
        def __init__(self, text, lang, **kwargs):
            raise ValueError(f"Language not supported: {lang}")

    monkeypatch.setattr("gtts.gTTS", RejectingGTTS)
    provider = GTTSProvider(_settings())
    with pytest.raises(UnsupportedLanguageError):
        await provider.synthesize("hello", language="xx")


@pytest.mark.asyncio
async def test_gtts_provider_failure_maps_to_text_to_speech_error(monkeypatch):
    class FailingGTTS(FakeGTTS):
        def write_to_fp(self, fp):
            raise RuntimeError("provider exploded")

    monkeypatch.setattr("gtts.gTTS", FailingGTTS)
    provider = GTTSProvider(_settings())
    with pytest.raises(TextToSpeechError):
        await provider.synthesize("hello")