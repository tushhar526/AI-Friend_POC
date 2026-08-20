import logging

from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile

from app.audio import service as audio_service
from app.audio.exceptions import AudioError, AudioTooLargeError
from app.api.deps import get_authed_user
from app.api.schemas import SynthesizeRequest, TranscribeResponse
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


@router.post("/synthesize")
async def synthesize_speech(
    request: SynthesizeRequest,
    user: User = Depends(get_authed_user),
):
    if not await get_limiter().allow(f"audio:{user.id}"):
        raise HTTPException(status_code=429, detail="Rate limit exceeded")

    try:
        result = await audio_service.synthesize_speech(request.text, language=request.language)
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