import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, EmailStr, Field


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    email: EmailStr
    display_name: str | None
    created_at: datetime


class RegisterRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)
    display_name: str | None = Field(default=None, max_length=120)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut


class ConversationCreate(BaseModel):
    title: str | None = Field(default=None, max_length=200)


class ConversationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    user_id: uuid.UUID
    title: str | None
    status: str
    ended_at: datetime | None
    created_at: datetime
    updated_at: datetime


class TurnOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    conversation_id: uuid.UUID
    turn_index: int
    speaker: str
    content: str
    created_at: datetime


class ConversationDetail(ConversationOut):
    turns: list[TurnOut] = Field(default_factory=list)


class MessageRequest(BaseModel):
    content: str = Field(min_length=1, max_length=8000)


class MessageResponse(BaseModel):
    conversation_id: uuid.UUID
    user_turn: TurnOut
    ai_turn: TurnOut
    used_memory_ids: list[uuid.UUID] = Field(default_factory=list)


class MemoryOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    user_id: uuid.UUID
    type: str
    content: str
    structured_data: dict | None
    confidence: float
    sensitivity: str
    status: str
    valid_from: datetime | None
    valid_until: datetime | None
    source_conversation_id: uuid.UUID | None
    source_turn_id: uuid.UUID | None
    created_at: datetime
    updated_at: datetime


class MemoryUpdate(BaseModel):
    content: str | None = Field(default=None, min_length=1, max_length=2000)
    type: str | None = Field(default=None, max_length=40)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    sensitivity: str | None = Field(default=None, max_length=20)
    structured_data: dict | None = None
    status: str | None = Field(default=None, max_length=20)


class PreferencesOut(BaseModel):
    preferences: dict


class PreferencesUpdate(BaseModel):
    preferences: dict


class DeleteDataResponse(BaseModel):
    deleted: bool
    user_id: uuid.UUID


class DemoStartResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut
    conversation_id: uuid.UUID


class SynthesizeRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    language: str | None = Field(default=None, min_length=2, max_length=20)
    voice: str | None = Field(default=None, min_length=1, max_length=100)
    # Optional voice_id for stored voice references (future enhancement).
    # For direct reference audio upload, use multipart/form-data with
    # "voice_reference" file field instead of JSON.
    voice_id: str | None = None


class TranscribeResponse(BaseModel):
    transcript: str
    language: str | None = None
    duration: float | None = None
    confidence: float | None = None


class VoiceOut(BaseModel):
    id: str
    name: str
    type: str
    ref_file: str | None = None


class VoicesResponse(BaseModel):
    voices: list[VoiceOut]


class VoiceUploadResponse(BaseModel):
    voice: VoiceOut