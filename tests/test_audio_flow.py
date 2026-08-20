"""Integration test: voice is a modality around the existing pipeline.

    fake audio
        -> mocked STT provider   (audio -> transcript)
        -> existing conversation pipeline via the API (echo LLM)
        -> mocked TTS provider   (reply text -> audio)

No external APIs are contacted: STT/TTS are the offline mocks pinned in
conftest, and the LLM is the offline override model pinned in conftest.
"""

from app.audio import service as audio_service
from app.audio.providers.mock_stt import MockSTTProvider
from app.audio.providers.mock_tts import MOCK_AUDIO_PREFIX
from app.core.config import Settings
from tests.conftest import auth_headers, register_user

WAV = b"RIFF\x10\x00\x00\x00WAVEfmt " + b"\x00" * 8
TRANSCRIPT = "I started listening to John Elia yesterday"


async def test_voice_input_flows_through_existing_conversation(client):
    token = (await register_user(client, "voice@example.com"))["access_token"]
    headers = auth_headers(token)

    created = await client.post("/api/v1/conversations", json={"title": "Voice chat"}, headers=headers)
    assert created.status_code == 201, created.text
    conversation_id = created.json()["id"]

    # 1. STT: fake audio -> transcript (mocked provider through the real service)
    settings = Settings(_env_file=None, tts_provider="mock", tts_language="en")
    stt = MockSTTProvider(settings, transcript=TRANSCRIPT)
    transcript = (await stt.transcribe(WAV, content_type="audio/wav")).transcript
    assert transcript == TRANSCRIPT

    # 2. Existing conversation pipeline: transcript -> context -> memory -> LLM
    response = await client.post(
        f"/api/v1/conversations/{conversation_id}/messages",
        json={"content": transcript},
        headers=headers,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["user_turn"]["content"] == TRANSCRIPT
    reply = body["ai_turn"]["content"]
    assert reply == f"You said: {TRANSCRIPT}"

    # 3. TTS: reply text -> audio (mocked provider through the real service)
    audio = await audio_service.synthesize_speech(reply)
    assert audio.content_type == "audio/mpeg"
    assert audio.audio == MOCK_AUDIO_PREFIX + reply.encode("utf-8")


async def test_service_round_trip_without_touching_http(client):
    """The same composition works through the service seams end-to-end."""
    token = (await register_user(client, "voice2@example.com"))["access_token"]
    headers = auth_headers(token)

    created = await client.post("/api/v1/conversations", json={}, headers=headers)
    conversation_id = created.json()["id"]

    transcript = (
        await audio_service.transcribe_audio(WAV, content_type="audio/wav")
    ).transcript

    response = await client.post(
        f"/api/v1/conversations/{conversation_id}/messages",
        json={"content": transcript},
        headers=headers,
    )
    reply = response.json()["ai_turn"]["content"]

    audio = await audio_service.synthesize_speech(reply)
    assert audio.audio == MOCK_AUDIO_PREFIX + reply.encode("utf-8")