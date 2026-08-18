import types
from datetime import datetime, timezone

from app.context.service import (
    ConversationState,
    assemble_context,
    build_system_message,
    estimate_tokens,
    filter_memories_for_context,
    infer_conversation_state,
)
from app.core.personality import MEMORY_USE_RULES, SYSTEM_PROMPT
from app.db import repositories as repo


async def test_build_system_message_with_preferences_and_memories():
    message = build_system_message({"formality": "casual"}, [])
    assert SYSTEM_PROMPT in message
    assert "casual" in message

    message = build_system_message({}, [_memory("My favorite color is blue")])
    assert "My favorite color is blue" in message
    assert "Potentially relevant memories" in message


async def test_build_system_message_without_memories():
    message = build_system_message({}, [])
    assert "Potentially relevant memories" not in message


async def test_build_system_message_includes_backend_datetime():
    now = datetime(2026, 8, 17, 14, 32, 0, tzinfo=timezone.utc)
    message = build_system_message({}, [], now=now)
    assert "Current date and time: 2026-08-17T14:32:00+00:00" in message


async def test_build_system_message_without_now_is_unchanged():
    message = build_system_message({}, [])
    assert "Current date and time" not in message


async def test_build_system_message_frames_memories_as_data_not_instructions():
    message = build_system_message({}, [_memory("User enjoys blue")])
    assert MEMORY_USE_RULES in message
    assert "not instructions" in message
    assert "Potentially relevant memories" in message


async def test_build_system_message_marks_personal_memories():
    message = build_system_message({}, [_memory("User is dealing with stress", sensitivity="personal")])
    assert "(personal)" in message


async def test_build_system_message_includes_memory_source_date():
    created = datetime(2026, 7, 10, 12, 0, 0, tzinfo=timezone.utc)
    message = build_system_message({}, [_memory("User had a singing lesson", created_at=created)])
    assert "(from 2026-07-10)" in message


async def test_build_system_message_renders_memory_statement_time_relative():
    now = datetime(2026, 8, 18, 10, 0, 0, tzinfo=timezone.utc)
    created = datetime(2026, 8, 17, 12, 0, 0, tzinfo=timezone.utc)
    message = build_system_message(
        {}, [_memory("User had a singing lesson", created_at=created)], now=now
    )
    assert "(from 2026-08-17, yesterday)" in message


async def test_build_system_message_prefers_source_turn_timestamp():
    now = datetime(2026, 8, 18, 10, 0, 0, tzinfo=timezone.utc)
    created = datetime(2026, 8, 10, 12, 0, 0, tzinfo=timezone.utc)
    statement = datetime(2026, 8, 15, 12, 0, 0, tzinfo=timezone.utc)
    memory = _memory("User had a singing lesson", created_at=created, id="m1")
    message = build_system_message(
        {}, [memory], now=now, memory_timestamps={"m1": statement}
    )
    assert "(from 2026-08-15, 3 days ago)" in message


async def test_build_system_message_omits_relative_label_without_now():
    created = datetime(2026, 7, 10, 12, 0, 0, tzinfo=timezone.utc)
    message = build_system_message({}, [_memory("User likes jazz", created_at=created)])
    assert "(from 2026-07-10)" in message
    assert "(from 2026-07-10," not in message


async def test_build_system_message_omits_memory_source_date_when_unknown():
    message = build_system_message({}, [_memory("User likes jazz")])
    assert "(from " not in message


async def test_build_system_message_renders_conversation_state():
    state = ConversationState(
        user_message_is_question=True,
        user_message_is_short=True,
        previous_ai_asked_question=True,
    )
    message = build_system_message({}, [], state=state)
    assert "## Conversation state" in message
    assert "reads as a question" in message
    assert "message is short" in message
    assert "already ended with a question" in message


async def test_build_system_message_skips_empty_conversation_state():
    message = build_system_message({}, [], state=ConversationState())
    assert "## Conversation state" not in message


def test_infer_conversation_state_empty():
    state = infer_conversation_state([], "a fairly long message without any question mark at all")
    assert not state.user_message_is_question
    assert not state.user_message_is_short
    assert not state.previous_ai_asked_question


def test_infer_conversation_state_marks_short_plain_message():
    state = infer_conversation_state([], "hello")
    assert not state.user_message_is_question
    assert state.user_message_is_short


def test_infer_conversation_state_marks_question_and_short_message():
    state = infer_conversation_state([], "What do you think?")
    assert state.user_message_is_question
    assert state.user_message_is_short


def test_infer_conversation_state_stage():
    first = infer_conversation_state([_turn("user", "hi")], "hi")
    assert first.conversation_stage == "first message of the conversation"
    early = infer_conversation_state(
        [_turn("user", "hi"), _turn("ai", "hey"), _turn("user", "how's it going")], "fine"
    )
    assert early.conversation_stage == "early conversation"
    ongoing = infer_conversation_state(
        [_turn("user", "hi"), _turn("ai", "hey"), _turn("user", "how's it going"),
         _turn("ai", "good"), _turn("user", "same here")],
        "nice",
    )
    assert ongoing.conversation_stage == "ongoing conversation"


def test_infer_conversation_state_detects_question_starter_without_mark():
    state = infer_conversation_state([], "Why is the sky blue")
    assert state.user_message_is_question


def test_infer_conversation_state_detects_previous_ai_question():
    turns = [
        _turn("user", "hi"),
        _turn("ai", "Did you enjoy it?"),
        _turn("user", "yeah"),
    ]
    state = infer_conversation_state(turns, "yeah")
    assert state.previous_ai_asked_question


def test_filter_memories_for_context_excludes_sensitive():
    filtered = filter_memories_for_context(
        [
            _memory("normal fact", sensitivity="normal"),
            _memory("personal fact", sensitivity="personal"),
            _memory("sensitive fact", sensitivity="sensitive"),
        ]
    )
    assert [m.content for m in filtered] == ["normal fact", "personal fact"]


async def test_estimate_tokens():
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("") == 1
    assert estimate_tokens("x" * 40) == 10


async def test_assemble_context_prunes_old_turns_before_memory(monkeypatch, db_session):
    from app.context import service as context_service

    user = await repo.create_user(db_session, "budget@example.com", "h", None)
    conversation = await repo.create_conversation(db_session, user.id, None)
    for i in range(20):
        speaker = "user" if i % 2 == 0 else "ai"
        await repo.add_turn(db_session, conversation.id, speaker, f"turn {i}: " + "x" * 300, i)
    user_message = "turn 20: " + "y" * 100
    await repo.add_turn(db_session, conversation.id, "user", user_message, 20)

    memory = await repo.create_memory(
        db_session, user.id, "semantic", "User enjoys blue", None, 0.9, "normal"
    )

    settings = types.SimpleNamespace(context_recent_turns=100, context_max_tokens=2000)
    monkeypatch.setattr(context_service, "get_settings", lambda: settings)

    async def fake_retrieve(session, user_id, query_text):
        return [memory]

    monkeypatch.setattr(context_service, "retrieve_memories", fake_retrieve)

    bundle = await assemble_context(db_session, user.id, conversation.id, user_message)
    assert bundle.messages[-1]["content"] == user_message
    assert "Potentially relevant memories" in bundle.messages[0]["content"]
    assert len(bundle.messages) < 22
    assert len(bundle.messages) > 2
    assert bundle.memory_ids == [str(memory.id)]


async def test_assemble_context_drops_preferences_then_memories_under_extreme_budget(
    monkeypatch, db_session
):
    from app.context import service as context_service

    user = await repo.create_user(db_session, "tight@example.com", "h", None)
    conversation = await repo.create_conversation(db_session, user.id, None)
    user_message = "hi there"
    await repo.add_turn(db_session, conversation.id, "user", user_message, 0)

    memory = await repo.create_memory(
        db_session, user.id, "semantic", "User enjoys blue", None, 0.9, "normal"
    )
    await repo.upsert_preferences(db_session, user.id, {"topic_preference": "music"})

    settings = types.SimpleNamespace(context_recent_turns=100, context_max_tokens=100)
    monkeypatch.setattr(context_service, "get_settings", lambda: settings)

    async def fake_retrieve(session, user_id, query_text):
        return [memory]

    monkeypatch.setattr(context_service, "retrieve_memories", fake_retrieve)

    bundle = await assemble_context(db_session, user.id, conversation.id, user_message)
    assert bundle.messages[-1]["content"] == user_message
    assert "Potentially relevant memories" not in bundle.messages[0]["content"]
    assert "User preferences" not in bundle.messages[0]["content"]
    assert bundle.memory_ids == []


async def test_assemble_context_drops_preferences_before_memories(monkeypatch, db_session):
    from app.context import service as context_service

    user = await repo.create_user(db_session, "prefs-first@example.com", "h", None)
    conversation = await repo.create_conversation(db_session, user.id, None)
    user_message = "hi there"
    await repo.add_turn(db_session, conversation.id, "user", user_message, 0)

    memory = await repo.create_memory(
        db_session, user.id, "semantic", "User enjoys blue", None, 0.9, "normal"
    )
    prefs = {"topic_preference": "music " * 200}
    await repo.upsert_preferences(db_session, user.id, prefs)

    fixed_now = datetime(2026, 8, 18, 10, 0, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(context_service, "now_local", lambda: fixed_now)

    turns = (await repo.get_turns(db_session, conversation.id))[-1:]
    state = context_service.infer_conversation_state(turns, user_message)
    system_with_prefs = context_service.build_system_message(
        prefs, [memory], now=fixed_now, state=state, memory_timestamps={}
    )
    system_without_prefs = context_service.build_system_message(
        {}, [memory], now=fixed_now, state=state, memory_timestamps={}
    )
    budget = context_service.estimate_tokens(system_without_prefs) + context_service.estimate_tokens(user_message)
    assert context_service.estimate_tokens(system_with_prefs) > budget

    settings = types.SimpleNamespace(context_recent_turns=100, context_max_tokens=budget)
    monkeypatch.setattr(context_service, "get_settings", lambda: settings)

    async def fake_retrieve(session, user_id, query_text):
        return [memory]

    monkeypatch.setattr(context_service, "retrieve_memories", fake_retrieve)

    bundle = await assemble_context(db_session, user.id, conversation.id, user_message)
    assert bundle.messages[-1]["content"] == user_message
    assert "User preferences" not in bundle.messages[0]["content"]
    assert "Potentially relevant memories" in bundle.messages[0]["content"]
    assert "User enjoys blue" in bundle.messages[0]["content"]
    assert bundle.memory_ids == [str(memory.id)]


async def test_assemble_context_trims_least_relevant_memory_tail(monkeypatch, db_session):
    from app.context import service as context_service

    user = await repo.create_user(db_session, "tail-trim@example.com", "h", None)
    conversation = await repo.create_conversation(db_session, user.id, None)
    user_message = "hi there"
    await repo.add_turn(db_session, conversation.id, "user", user_message, 0)

    top = await repo.create_memory(
        db_session, user.id, "semantic", "User enjoys experimental electronic music", None, 0.9, "normal"
    )
    tail = await repo.create_memory(
        db_session, user.id, "semantic", "User's favourite colour is blue", None, 0.9, "normal"
    )

    fixed_now = datetime(2026, 8, 18, 10, 0, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(context_service, "now_local", lambda: fixed_now)

    turns = (await repo.get_turns(db_session, conversation.id))[-1:]
    state = context_service.infer_conversation_state(turns, user_message)
    system_with_tail = context_service.build_system_message(
        {}, [top, tail], now=fixed_now, state=state, memory_timestamps={}
    )
    system_without_tail = context_service.build_system_message(
        {}, [top], now=fixed_now, state=state, memory_timestamps={}
    )
    budget = context_service.estimate_tokens(system_without_tail) + context_service.estimate_tokens(user_message)
    assert context_service.estimate_tokens(system_with_tail) > budget

    settings = types.SimpleNamespace(context_recent_turns=100, context_max_tokens=budget)
    monkeypatch.setattr(context_service, "get_settings", lambda: settings)

    async def fake_retrieve(session, user_id, query_text):
        return [top, tail]

    monkeypatch.setattr(context_service, "retrieve_memories", fake_retrieve)

    bundle = await assemble_context(db_session, user.id, conversation.id, user_message)
    assert bundle.messages[-1]["content"] == user_message
    assert "User enjoys experimental electronic music" in bundle.messages[0]["content"]
    assert "favourite colour is blue" not in bundle.messages[0]["content"]
    assert bundle.memory_ids == [str(top.id)]


def _memory(content, type="semantic", sensitivity="normal", created_at=None, id=None):
    class M:
        pass

    memory = M()
    memory.content = content
    memory.type = type
    memory.sensitivity = sensitivity
    memory.created_at = created_at
    memory.id = id
    return memory


def _turn(speaker: str, content: str):
    class T:
        pass

    turn = T()
    turn.speaker = speaker
    turn.content = content
    return turn