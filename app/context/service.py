import json
from dataclasses import dataclass, field
from datetime import datetime

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.personality import (
    BEHAVIORAL_GUARDRAILS,
    MEMORY_USE_RULES,
    PERSONA_PROFILE,
    SYSTEM_PROMPT,
)
from app.core.time import app_tzinfo, format_datetime, format_relative_time, now_local
from app.db import repositories as repo
from app.db.models import Memory
from app.memory.retrieval import retrieve_memories


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


@dataclass
class ConversationState:
    user_message_is_question: bool = False
    user_message_is_short: bool = False
    previous_ai_asked_question: bool = False
    conversation_stage: str | None = None


_SHORT_MESSAGE_MAX = 30


_QUESTION_STARTERS = {
    "what", "why", "how", "when", "where", "who", "which",
    "is", "are", "was", "were", "do", "does", "did", "have", "has",
    "can", "could", "will", "would", "should", "shall", "may", "might",
}


def _looks_like_question(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    if stripped.endswith(("?", "？")):
        return True
    first = stripped.split(None, 1)[0].strip(".,!¡¿;:«»\"'()[]").lower()
    return first in _QUESTION_STARTERS


def infer_conversation_state(turns: list, user_message: str) -> ConversationState:
    state = ConversationState(
        user_message_is_question=_looks_like_question(user_message),
        user_message_is_short=len(user_message.strip()) <= _SHORT_MESSAGE_MAX,
    )
    if len(turns) <= 1:
        state.conversation_stage = "first message of the conversation"
    elif len(turns) <= 4:
        state.conversation_stage = "early conversation"
    else:
        state.conversation_stage = "ongoing conversation"
    for turn in reversed(turns):
        if getattr(turn, "speaker", None) == "ai" and getattr(turn, "content", ""):
            state.previous_ai_asked_question = _looks_like_question(turn.content)
            break
    return state


def filter_memories_for_context(memories: list[Memory]) -> list[Memory]:
    """Stand-in for the future privacy filter: sensitive memories never reach the
    LLM. Retrieval already excludes them by default; this is defense in depth."""
    return [m for m in memories if getattr(m, "sensitivity", "normal") != "sensitive"]


def _memory_statement_time(
    memory: Memory, memory_timestamps: dict | None = None
) -> datetime | None:
    """Timestamp of the original statement: the source turn's created_at when
    known, falling back to the memory row's own created_at."""
    if memory_timestamps and getattr(memory, "id", None) is not None:
        statement_time = memory_timestamps.get(memory.id)
        if statement_time is not None:
            return statement_time
    return getattr(memory, "created_at", None)


def _render_memory(
    memory: Memory,
    memory_timestamps: dict | None = None,
    now: datetime | None = None,
) -> str:
    tags = [f"({memory.type})"]
    sensitivity = getattr(memory, "sensitivity", "normal") or "normal"
    if sensitivity != "normal":
        tags.append(f"({sensitivity})")
    line = "- " + " ".join(tags) + " " + memory.content
    when = _memory_statement_time(memory, memory_timestamps)
    if when is not None:
        date = when.astimezone(app_tzinfo()).date().isoformat()
        if now is not None:
            line += f" (from {date}, {format_relative_time(when, now)})"
        else:
            line += f" (from {date})"
    return line


def _render_conversation_state(state: ConversationState) -> str | None:
    lines = []
    if state.conversation_stage:
        lines.append(f"- Conversation stage: {state.conversation_stage}.")
    if state.user_message_is_question:
        lines.append("- The user's current message reads as a question.")
    if state.user_message_is_short:
        lines.append("- The user's current message is short.")
    if state.previous_ai_asked_question:
        lines.append("- Your previous reply already ended with a question.")
    if not lines:
        return None
    return "## Conversation state\n" + "\n".join(lines)


def _render_persona_profile() -> str:
    guidance = " · ".join(f"{key.capitalize()} {value}" for key, value in PERSONA_PROFILE.items())
    return f"{guidance} (soft guidance — adapt to the user, not rigid rules)"


def build_system_message(
    preferences: dict,
    memories: list[Memory],
    now: datetime | None = None,
    state: ConversationState | None = None,
    memory_timestamps: dict | None = None,
    *,
    include_preferences: bool = True,
    include_memories: bool = True,
) -> str:
    parts = []

    if now is not None:
        tz_name = now.tzname() or "UTC"
        parts.append(
            "## Current time\n"
            f"Current date and time: {format_datetime(now)} ({tz_name})"
        )

    parts.append("## Core personality\n\n" + SYSTEM_PROMPT.strip())
    parts.append("## Voice profile\n" + _render_persona_profile())
    parts.append("## Behavioral guardrails\n\n" + BEHAVIORAL_GUARDRAILS.strip())

    if include_preferences and preferences:
        parts.append(
            "## User preferences (respect these when relevant)\n"
            + json.dumps(preferences, indent=2, ensure_ascii=False)
        )

    if include_memories and memories:
        lines = "\n".join(
            _render_memory(memory, memory_timestamps, now) for memory in memories
        )
        parts.append(
            "## Potentially relevant memories\n"
            + MEMORY_USE_RULES
            + "\n"
            + "Listed roughly in order of relevance to the current message.\n"
            + lines
        )

    if state is not None:
        state_block = _render_conversation_state(state)
        if state_block is not None:
            parts.append(state_block)

    return "\n\n".join(parts)


@dataclass
class ContextBundle:
    messages: list[dict[str, str]] = field(default_factory=list)
    memory_ids: list[str] = field(default_factory=list)


async def load_memory_statement_times(
    session: AsyncSession, memories: list[Memory]
) -> dict:
    """created_at of each memory's source turn — the timestamp of the original
    statement — keyed by memory id. Fallback is the memory row's own created_at
    (handled at render time); no source turn means nothing to resolve."""
    ids = {
        memory.source_turn_id
        for memory in memories
        if getattr(memory, "source_turn_id", None) is not None
    }
    if not ids:
        return {}
    turns = await repo.get_turns_by_ids(session, list(ids))
    return {turn.id: turn.created_at for turn in turns}


async def assemble_context(
    session: AsyncSession, user_id, conversation_id, user_message: str
) -> ContextBundle:
    settings = get_settings()
    now = now_local()
    preferences = await repo.get_preferences(session, user_id)
    memories = filter_memories_for_context(
        await retrieve_memories(session, user_id, user_message)
    )
    memory_timestamps = await load_memory_statement_times(session, memories)
    turns = await repo.get_recent_turns(session, conversation_id, settings.context_recent_turns)
    state = infer_conversation_state(turns, user_message)

    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": build_system_message(
                preferences,
                memories,
                now=now,
                state=state,
                memory_timestamps=memory_timestamps,
            ),
        }
    ]
    messages.extend({"role": turn.speaker, "content": turn.content} for turn in turns)

    budget = settings.context_max_tokens

    # Priority 1-2: keep the system block and the newest turns; drop the oldest
    # conversation turns until the budget fits or only the current message remains.
    while sum(estimate_tokens(message["content"]) for message in messages) > budget and len(messages) > 2:
        messages.pop(1)

    # Priority 3-4: if even [system, current message] is over budget, drop the
    # preferences block first (lower priority than memory), then trim the least
    # relevant memories from the tail, rather than dropping the current message.
    retained = list(memories)
    if sum(estimate_tokens(message["content"]) for message in messages) > budget:
        if preferences:
            messages[0]["content"] = build_system_message(
                {}, retained, now=now, state=state,
                memory_timestamps=memory_timestamps, include_preferences=False,
            )
        while (
            sum(estimate_tokens(message["content"]) for message in messages) > budget
            and retained
        ):
            retained = retained[:-1]
            messages[0]["content"] = build_system_message(
                {}, retained, now=now, state=state,
                memory_timestamps=memory_timestamps, include_preferences=False,
            )

    memory_ids = [str(memory.id) for memory in retained]
    return ContextBundle(messages=messages, memory_ids=memory_ids)