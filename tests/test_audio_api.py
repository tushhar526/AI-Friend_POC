from unittest.mock import AsyncMock, Mock

import pytest

from app.audio.exceptions import SpeechToTextError, TextToSpeechError
from app.audio.providers.mock_tts import MOCK_AUDIO_PREFIX
from app.audio.providers.mock_stt import MOCK_TRANSCRIPT
from app.core.config import get_settings
from tests.conftest import auth_headers, register_user

WAV = b"RIFF\x10\x00\x00\x00WAVEfmt " + b"\x00" * 8


async def _authed_client(client):
    token = (await register_user(client, "audiop@example.com"))["access_token"]
    return auth_headers(token)


# --- auth --------------------------------------------------------------------


async def test_audio_endpoints_require_auth(client):
    response = await client.post(
        "/api/v1/audio/transcribe",
        files={"audio": ("sample.wav", WAV, "audio/wav")},
    )
    assert response.status_code == 401
    response = await client.post("/api/v1/audio/synthesize", json={"text": "hi"})
    assert response.status_code == 401


# --- STT endpoint ------------------------------------------------------------


async def test_transcribe_happy_path(client):
    headers = await _authed_client(client)
    response = await client.post(
        "/api/v1/audio/transcribe",
        files={"audio": ("sample.wav", WAV, "audio/wav")},
        headers=headers,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["transcript"] == MOCK_TRANSCRIPT
    assert body["language"] is None


async def test_transcribe_accepts_language_hint(client):
    headers = await _authed_client(client)
    response = await client.post(
        "/api/v1/audio/transcribe",
        files={"audio": ("sample.wav", WAV, "audio/wav")},
        data={"language": "hi"},
        headers=headers,
    )
    assert response.status_code == 200, response.text
    assert response.json()["language"] == "hi"


async def test_transcribe_rejects_empty_upload(client):
    headers = await _authed_client(client)
    response = await client.post(
        "/api/v1/audio/transcribe",
        files={"audio": ("empty.wav", b"", "audio/wav")},
        headers=headers,
    )
    assert response.status_code == 400
    assert "empty" in response.json()["detail"]


async def test_transcribe_rejects_unknown_format(client):
    headers = await _authed_client(client)
    response = await client.post(
        "/api/v1/audio/transcribe",
        files={"audio": ("junk.bin", b"\x00\x01\x02\x03\x04", "application/x-weird")},
        headers=headers,
    )
    assert response.status_code == 415


async def test_transcribe_rejects_oversized_upload(client, monkeypatch):
    monkeypatch.setenv("AUDIO_MAX_UPLOAD_BYTES", "16")
    get_settings.cache_clear()
    try:
        headers = await _authed_client(client)
        response = await client.post(
            "/api/v1/audio/transcribe",
            files={"audio": ("big.wav", WAV + b"more bytes", "audio/wav")},
            headers=headers,
        )
        assert response.status_code == 413
    finally:
        get_settings.cache_clear()


async def test_transcribe_sniffs_format_when_mime_is_untrusted(client):
    headers = await _authed_client(client)
    response = await client.post(
        "/api/v1/audio/transcribe",
        files={"audio": ("sample.wav", WAV, "application/octet-stream")},
        headers=headers,
    )
    assert response.status_code == 200, response.text


async def test_transcribe_provider_failure_returns_502(client, monkeypatch):
    failing = Mock()
    failing.transcribe = AsyncMock(side_effect=SpeechToTextError("provider down"))
    monkeypatch.setattr("app.audio.service.get_stt_provider", lambda: failing)
    headers = await _authed_client(client)
    response = await client.post(
        "/api/v1/audio/transcribe",
        files={"audio": ("sample.wav", WAV, "audio/wav")},
        headers=headers,
    )
    assert response.status_code == 502
    assert "provider down" in response.json()["detail"]


async def test_transcribe_unexpected_provider_error_becomes_502(client, monkeypatch):
    failing = Mock()
    failing.transcribe = AsyncMock(side_effect=RuntimeError("boom"))
    monkeypatch.setattr("app.audio.service.get_stt_provider", lambda: failing)
    headers = await _authed_client(client)
    response = await client.post(
        "/api/v1/audio/transcribe",
        files={"audio": ("sample.wav", WAV, "audio/wav")},
        headers=headers,
    )
    assert response.status_code == 502


# --- TTS endpoint ------------------------------------------------------------


async def test_synthesize_happy_path_returns_audio(client):
    headers = await _authed_client(client)
    response = await client.post(
        "/api/v1/audio/synthesize",
        json={"text": "Hello there"},
        headers=headers,
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("audio/mpeg")
    assert response.headers["x-audio-format"] == "mp3"
    assert response.content == MOCK_AUDIO_PREFIX + b"Hello there"


async def test_synthesize_rejects_empty_text(client):
    headers = await _authed_client(client)
    response = await client.post(
        "/api/v1/audio/synthesize",
        json={"text": ""},
        headers=headers,
    )
    assert response.status_code == 422


async def test_synthesize_provider_failure_returns_502(client, monkeypatch):
    failing = Mock()
    failing.synthesize = AsyncMock(side_effect=TextToSpeechError("tts down"))
    monkeypatch.setattr("app.audio.service.get_tts_provider", lambda: failing)
    headers = await _authed_client(client)
    response = await client.post(
        "/api/v1/audio/synthesize",
        json={"text": "Hello"},
        headers=headers,
    )
    assert response.status_code == 502
    assert "tts down" in response.json()["detail"]


async def test_synthesize_unexpected_provider_error_becomes_502(client, monkeypatch):
    failing = Mock()
    failing.synthesize = AsyncMock(side_effect=RuntimeError("boom"))
    monkeypatch.setattr("app.audio.service.get_tts_provider", lambda: failing)
    headers = await _authed_client(client)
    response = await client.post(
        "/api/v1/audio/synthesize",
        json={"text": "Hello"},
        headers=headers,
    )
    assert response.status_code == 502


async def test_synthesize_blank_whitespace_text_returns_400(client, monkeypatch):
    provider = Mock()
    provider.synthesize = AsyncMock(return_value=None)
    monkeypatch.setattr("app.audio.service.get_tts_provider", lambda: provider)
    headers = await _authed_client(client)
    response = await client.post(
        "/api/v1/audio/synthesize",
        json={"text": "   "},
        headers=headers,
    )
    assert response.status_code == 400
    assert provider.synthesize.await_count == 0