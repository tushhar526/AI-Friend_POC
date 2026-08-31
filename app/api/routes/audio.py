import logging

from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile

from app.audio import service as audio_service
from app.audio.exceptions import AudioError, AudioTooLargeError, InvalidVoiceReferenceError, UnsupportedVoiceError
from app.api.deps import get_authed_user
from app.api.schemas import (
    SynthesizeRequest,
    TranscribeResponse,
    VoicesResponse,
    VoiceUploadResponse,
)
from app.audio.validation import validate_voice_reference
from app.core.config import get_settings
from app.core.rate_limit import get_limiter
from app.db.models import User

logger = logging.getLogger("app.audio")

router = APIRouter()

_CONTENT_DISPOSITION_EXTENSIONS = {
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/mpeg": "mp3",
    "audio/ogg": "ogg",
    "audio/webm": "webm",
    "audio/mp4": "m4a",
}


def _audio_http_exception(exc: AudioError) -> HTTPException:
    logger.warning("audio request failed: %s", exc)
    return HTTPException(status_code=exc.status_code, detail=str(exc))


@router.post("/transcribe", response_model=TranscribeResponse)
async def transcribe_audio(
    audio: UploadFile = File(...),
    language: str | None = Form(default=None, max_length=20),
    user: User = Depends(get_authed_user),
):
    if not await get_limiter().allow(f"audio:{user.id}"):
        raise HTTPException(status_code=429, detail="Rate limit exceeded")

    limit = get_settings().audio_max_upload_bytes
    data = await audio.read(limit + 1)
    if len(data) > limit:
        raise _audio_http_exception(AudioTooLargeError("Uploaded audio exceeds the size limit"))

    try:
        result = await audio_service.transcribe_audio(
            data,
            content_type=audio.content_type,
            language=language,
        )
    except AudioError as exc:
        raise _audio_http_exception(exc) from exc

    return TranscribeResponse(
        transcript=result.transcript,
        language=result.language,
        duration=result.duration,
        confidence=result.confidence,
    )


@router.get("/voices", response_model=VoicesResponse)
async def list_voices(
    user: User = Depends(get_authed_user),
):
    """List available TTS voices: predefined + stored voice-clone references."""
    try:
        voices = audio_service.list_available_voices()
    except AudioError as exc:
        raise _audio_http_exception(exc) from exc
    return {"voices": voices}


@router.post("/voices", response_model=VoiceUploadResponse)
async def upload_voice(
    name: str = Form(..., min_length=1, max_length=100),
    audio: UploadFile = File(...),
    user: User = Depends(get_authed_user),
):
    """Upload an audio file and store it as a reusable voice-clone reference.

    The file is saved to the configured voice-reference directory as
    `<name>.<ext>`, after which it can be selected by name via the `voice`
    parameter of /synthesize.
    """
    if not await get_limiter().allow(f"audio:{user.id}"):
        raise HTTPException(status_code=429, detail="Rate limit exceeded")

    limit = get_settings().tts_reference_max_bytes
    data = await audio.read(limit + 1)
    if len(data) > limit:
        raise _audio_http_exception(
            InvalidVoiceReferenceError("Voice reference audio exceeds the size limit")
        )

    try:
        stored = audio_service.save_voice_reference(
            name, data, content_type=audio.content_type
        )
    except AudioError as exc:
        raise _audio_http_exception(exc) from exc

    return {"voice": stored}


@router.post("/synthesize")
async def synthesize_speech(
    request: SynthesizeRequest,
    user: User = Depends(get_authed_user),
):
    if not await get_limiter().allow(f"audio:{user.id}"):
        raise HTTPException(status_code=429, detail="Rate limit exceeded")

    try:
        result = await audio_service.synthesize_speech(
            request.text, language=request.language, voice=request.voice, voice_reference=None
        )
    except AudioError as exc:
        raise _audio_http_exception(exc) from exc

    extension = _CONTENT_DISPOSITION_EXTENSIONS.get(result.content_type, "bin")
    return Response(
        content=result.audio,
        media_type=result.content_type,
        headers={
            "Content-Disposition": f'inline; filename="speech.{extension}"',
            "X-Audio-Format": result.format or result.content_type,
        },
    )


@router.post("/synthesize-with-reference")
async def synthesize_with_reference(
    text: str = Form(..., min_length=1, max_length=2000),
    language: str | None = Form(default=None, min_length=2, max_length=20),
    voice: str | None = Form(default=None, min_length=1, max_length=100),
    voice_reference: UploadFile = File(...),
    user: User = Depends(get_authed_user),
):
    """Synthesize speech with a reference audio for voice cloning (e.g., XTTS-v2)."""
    if not await get_limiter().allow(f"audio:{user.id}"):
        raise HTTPException(status_code=429, detail="Rate limit exceeded")

    limit = get_settings().tts_reference_max_bytes
    ref_data = await voice_reference.read(limit + 1)
    if len(ref_data) > limit:
        raise _audio_http_exception(
            InvalidVoiceReferenceError("Voice reference audio exceeds the size limit")
        )

    try:
        ref_content_type = validate_voice_reference(
            ref_data, content_type=voice_reference.content_type
        )
    except AudioError as exc:
        raise _audio_http_exception(exc) from exc

    try:
        result = await audio_service.synthesize_speech(
            text, language=language, voice=voice, voice_reference=ref_data
        )
    except AudioError as exc:
        raise _audio_http_exception(exc) from exc

    extension = _CONTENT_DISPOSITION_EXTENSIONS.get(result.content_type, "bin")
    return Response(
        content=result.audio,
        media_type=result.content_type,
        headers={
            "Content-Disposition": f'inline; filename="speech.{extension}"',
            "X-Audio-Format": result.format or result.content_type,
        },
    )