import json
import logging
import re
import uuid
from datetime import datetime, timedelta, timezone

from pydantic import BaseModel

from app.core.config import get_settings
from app.db import repositories as repo
from app.db.models import ConversationTurn
from app.llm.embeddings import get_embedder
from app.llm.gateway import get_gateway
from app.vector.base import VectorRecord
from app.vector.factory import get_vector_store

logger = logging.getLogger("app.memory")

VALID_TYPES = {
    "working",
    "short_term",
    "episodic",
    "semantic",
    "behavioral",
    "entity_relationship",
    "temporary",
    "sensitive",
}
VALID_SENSITIVITY = {"normal", "personal", "sensitive"}
MIN_CONFIDENCE = 0.4
TEMPORARY_DEFAULT_DAYS = 30


class MemoryCandidate(BaseModel):
    content: str
    type: str = "semantic"
    confidence: float = 0.5
    sensitivity: str = "normal"
    valid_until: str | None = None
    source_speaker: str = "user"


def _parse_candidates(raw: str) -> list[MemoryCandidate]:
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.MULTILINE).strip()
    start, end = text.find("["), text.rfind("]")
    if start != -1 and end != -1 and end > start:
        text = text[start : end + 1]
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return []
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        return []

    candidates: list[MemoryCandidate] = []
    for item in data:
        if not isinstance(item, dict) or not item.get("content"):
            continue
        candidate = MemoryCandidate(
            content=str(item["content"]),
            type=str(item.get("type", "semantic")),
            confidence=float(item.get("confidence", 0.5)),
            sensitivity=str(item.get("sensitivity", "normal")),
            valid_until=item.get("valid_until"),
            source_speaker=str(item.get("source_speaker", "user")).strip().lower(),
        )
        if candidate.type not in VALID_TYPES:
            candidate.type = "semantic"
        if candidate.sensitivity not in VALID_SENSITIVITY:
            candidate.sensitivity = "normal"
        if candidate.source_speaker not in ("user", "ai"):
            candidate.source_speaker = "user"
        candidates.append(candidate)
    return candidates


async def _extract_candidates(turns: list[ConversationTurn]) -> list[MemoryCandidate]:
    from app.core.time import format_datetime

    text = "\n".join(
        f"[{format_datetime(turn.created_at)}] {turn.speaker}: {turn.content}" for turn in turns
    )
    settings = get_settings()
    raw = await get_gateway().extract_memories(text, settings.llm_max_tokens)
    return _parse_candidates(raw)


def _temporary_expiry(valid_until: str | None) -> datetime | None:
    if valid_until:
        try:
            return datetime.fromisoformat(valid_until.replace("Z", "+00:00"))
        except ValueError:
            pass
    return datetime.now(timezone.utc) + timedelta(days=TEMPORARY_DEFAULT_DAYS)


async def process_memory_job(session, conversation_id, turn_ids: list[str]) -> dict:
    from sqlalchemy import select

    from app.db.models import Conversation

    settings = get_settings()
    turns = await repo.get_turns_by_ids(session, [uuid.UUID(t) for t in turn_ids] if turn_ids else [])
    if not turns:
        return {"created": 0, "skipped": 0}

    conversation = await session.scalar(select(Conversation).where(Conversation.id == uuid.UUID(conversation_id)))
    if conversation is None:
        return {"created": 0, "skipped": 0}

    try:
        candidates = await _extract_candidates(turns)
    except Exception:
        logger.warning("memory extraction failed", exc_info=True)
        return {"created": 0, "skipped": 0}

    embedder = get_embedder()
    store = get_vector_store(session)
    created = skipped = 0
    turns_by_speaker = {turn.speaker: turn.id for turn in turns}
    for candidate in candidates:
        if candidate.confidence < MIN_CONFIDENCE:
            skipped += 1
            continue
        embedding = (await embedder.embed([candidate.content]))[0]
        duplicate = await store.search(
            embedding,
            top_k=1,
            filters={"user_id": str(conversation.user_id)},
        )
        if duplicate and duplicate[0].score >= settings.memory_dedup_threshold:
            skipped += 1
            continue
        valid_until = _temporary_expiry(candidate.valid_until) if candidate.type == "temporary" else None
        memory = await repo.create_memory(
            session,
            user_id=conversation.user_id,
            memory_type=candidate.type,
            content=candidate.content,
            structured_data=None,
            confidence=candidate.confidence,
            sensitivity=candidate.sensitivity,
            valid_until=valid_until,
            source_conversation_id=conversation.id,
            source_turn_id=turns_by_speaker.get(candidate.source_speaker)
            or turns_by_speaker.get("user")
            or turns[-1].id,
        )
        await store.upsert(
            [
                VectorRecord(
                    id=str(memory.id),
                    vector=embedding,
                    metadata={
                        "model": embedder.name,
                        "user_id": str(conversation.user_id),
                    },
                )
            ]
        )
        created += 1
    return {"created": created, "skipped": skipped}