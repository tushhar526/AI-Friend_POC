import uuid

from tests.conftest import auth_headers, client, register_user, db_session


async def _create_with_message(client, email: str, content: str) -> tuple[str, str, str]:
    token = (await register_user(client, email))["access_token"]
    headers = auth_headers(token)
    created = await client.post("/api/v1/conversations", json={}, headers=headers)
    conversation_id = created.json()["id"]
    response = await client.post(
        f"/api/v1/conversations/{conversation_id}/messages",
        json={"content": content},
        headers=headers,
    )
    assert response.status_code == 200, response.text
    turns = response.json()
    return conversation_id, str(turns["ai_turn"]["id"]), token


async def _login_token(client, email: str) -> str:
    response = await client.post(
        "/api/v1/auth/login", json={"email": email, "password": "password123"}
    )
    assert response.status_code == 200, response.text
    return response.json()["access_token"]


async def test_memory_extraction_and_retrieval(client, db_session):
    conversation_id, ai_turn_id, _ = await _create_with_message(
        client, "ivy@example.com", "Remember that my favorite color is blue"
    )

    from app.db import repositories as repo
    from app.memory.extraction import process_memory_job

    conversation = await repo.get_conversation(db_session, uuid.UUID(conversation_id))
    user_turn = (await repo.get_turns(db_session, conversation.id))[0]

    result = await process_memory_job(
        db_session, conversation_id, [str(user_turn.id), ai_turn_id]
    )
    await db_session.commit()
    assert result == {"created": 1, "skipped": 0}

    token = await _login_token(client, "ivy@example.com")
    response = await client.get("/api/v1/memories", headers=auth_headers(token))
    assert response.status_code == 200
    memories = response.json()
    assert len(memories) == 1
    memory = memories[0]
    assert memory["content"] == "My favorite color is blue"
    assert memory["type"] == "semantic"
    assert memory["source_conversation_id"] == conversation_id

    response = await client.post(
        f"/api/v1/conversations/{conversation_id}/messages",
        json={"content": "tell me about my favorite color"},
        headers=auth_headers(token),
    )
    assert response.status_code == 200
    assert len(response.json()["used_memory_ids"]) >= 1


async def test_memory_deduplication(client, db_session):
    conversation_id, ai_turn_id, _ = await _create_with_message(
        client, "jane@example.com", "Remember that my favorite color is blue"
    )

    from app.db import repositories as repo
    from app.memory.extraction import process_memory_job

    conversation = await repo.get_conversation(db_session, uuid.UUID(conversation_id))
    user_turn = (await repo.get_turns(db_session, conversation.id))[0]
    turn_ids = [str(user_turn.id), ai_turn_id]

    first = await process_memory_job(db_session, conversation_id, turn_ids)
    await db_session.commit()
    second = await process_memory_job(db_session, conversation_id, turn_ids)
    await db_session.commit()
    assert first == {"created": 1, "skipped": 0}
    assert second == {"created": 0, "skipped": 1}


async def test_memory_attributed_to_user_turn_by_default(client, db_session):
    conversation_id, ai_turn_id, _ = await _create_with_message(
        client, "pippa@example.com", "Remember that my favorite color is blue"
    )

    from app.db import repositories as repo
    from app.memory.extraction import process_memory_job

    conversation = await repo.get_conversation(db_session, uuid.UUID(conversation_id))
    turns = await repo.get_turns(db_session, conversation.id)
    user_turn, ai_turn = turns[0], turns[-1]
    assert user_turn.speaker == "user"
    assert ai_turn.speaker == "ai"

    await process_memory_job(db_session, conversation_id, [str(user_turn.id), str(ai_turn.id)])
    await db_session.commit()

    memories = await repo.list_memories(db_session, conversation.user_id)
    assert len(memories) == 1
    assert str(memories[0].source_turn_id) == str(user_turn.id)
    assert str(memories[0].source_conversation_id) == conversation_id


async def test_memory_attributed_to_candidate_source_speaker(client, db_session, monkeypatch):
    import json

    from app.db import repositories as repo
    from app.memory import extraction

    conversation_id, ai_turn_id, _ = await _create_with_message(
        client, "quinn@example.com", "Remember that my favorite color is blue"
    )

    class StubGateway:
        async def extract_memories(self, conversation_text: str, max_tokens=None) -> str:
            return json.dumps(
                [
                    {
                        "content": "AI mentioned a comic book",
                        "type": "semantic",
                        "confidence": 0.9,
                        "sensitivity": "normal",
                        "valid_until": None,
                        "source_speaker": "ai",
                    }
                ]
            )

    monkeypatch.setattr(extraction, "get_gateway", lambda: StubGateway())

    conversation = await repo.get_conversation(db_session, uuid.UUID(conversation_id))
    turns = await repo.get_turns(db_session, conversation.id)
    user_turn, ai_turn = turns[0], turns[-1]

    await extraction.process_memory_job(
        db_session, conversation_id, [str(user_turn.id), str(ai_turn.id)]
    )
    await db_session.commit()

    memories = await repo.list_memories(db_session, conversation.user_id)
    assert len(memories) == 1
    assert str(memories[0].source_turn_id) == str(ai_turn.id)


async def test_memory_extraction_transcript_includes_turn_timestamps(monkeypatch):
    from datetime import datetime, timezone

    from app.db.models import ConversationTurn
    from app.memory import extraction

    captured: dict[str, str] = {}

    class StubGateway:
        async def extract_memories(self, conversation_text: str, max_tokens=None) -> str:
            captured["text"] = conversation_text
            return "[]"

    conversation_id = uuid.uuid4()
    user_turn = ConversationTurn(
        id=uuid.uuid4(),
        conversation_id=conversation_id,
        turn_index=0,
        speaker="user",
        content="My birthday is on this month's last Friday.",
        created_at=datetime(2026, 8, 17, 14, 32, 0, tzinfo=timezone.utc),
    )
    ai_turn = ConversationTurn(
        id=uuid.uuid4(),
        conversation_id=conversation_id,
        turn_index=1,
        speaker="ai",
        content="That's exciting!",
        created_at=datetime(2026, 8, 17, 14, 32, 2, tzinfo=timezone.utc),
    )

    monkeypatch.setattr(extraction, "get_gateway", lambda: StubGateway())
    candidates = await extraction._extract_candidates([user_turn, ai_turn])
    assert candidates == []
    assert (
        "[2026-08-17T14:32:00+00:00] user: My birthday is on this month's last Friday."
        in captured["text"]
    )
    assert "[2026-08-17T14:32:02+00:00] ai: That's exciting!" in captured["text"]


async def test_memory_update_creates_version(client, db_session):
    conversation_id, ai_turn_id, _ = await _create_with_message(
        client, "kate@example.com", "Remember that my favorite color is blue"
    )

    from app.db import repositories as repo
    from app.memory.extraction import process_memory_job

    conversation = await repo.get_conversation(db_session, uuid.UUID(conversation_id))
    user_turn = (await repo.get_turns(db_session, conversation.id))[0]
    await process_memory_job(db_session, conversation_id, [str(user_turn.id), ai_turn_id])
    await db_session.commit()

    token = await _login_token(client, "kate@example.com")
    memory_id = (await client.get("/api/v1/memories", headers=auth_headers(token))).json()[0]["id"]

    updated = await client.patch(
        f"/api/v1/memories/{memory_id}",
        json={"content": "My favorite color is green"},
        headers=auth_headers(token),
    )
    assert updated.status_code == 200, updated.text
    assert updated.json()["content"] == "My favorite color is green"

    from sqlalchemy import func, select

    from app.db.models import MemoryVersion

    count = await db_session.scalar(
        select(func.count())
        .select_from(MemoryVersion)
        .where(MemoryVersion.memory_id == uuid.UUID(memory_id))
    )
    assert count == 1

    deleted = await client.delete(f"/api/v1/memories/{memory_id}", headers=auth_headers(token))
    assert deleted.status_code == 204
    assert (await client.get("/api/v1/memories", headers=auth_headers(token))).json() == []


async def test_memory_ownership(client, db_session):
    from app.db import repositories as repo
    from app.memory.extraction import process_memory_job

    conversation_id, ai_turn_id, _ = await _create_with_message(
        client, "liam@example.com", "Remember that my favorite color is blue"
    )
    conversation = await repo.get_conversation(db_session, uuid.UUID(conversation_id))
    user_turn = (await repo.get_turns(db_session, conversation.id))[0]
    await process_memory_job(db_session, conversation_id, [str(user_turn.id), ai_turn_id])
    await db_session.commit()

    token = await _login_token(client, "liam@example.com")
    memory_id = (await client.get("/api/v1/memories", headers=auth_headers(token))).json()[0]["id"]

    await register_user(client, "maya@example.com")
    other = await _login_token(client, "maya@example.com")
    response = await client.patch(
        f"/api/v1/memories/{memory_id}", json={"content": "hijacked"}, headers=auth_headers(other)
    )
    assert response.status_code == 404
    response = await client.delete(f"/api/v1/memories/{memory_id}", headers=auth_headers(other))
    assert response.status_code == 404


async def test_delete_user_data(client, db_session):
    conversation_id, _, _ = await _create_with_message(
        client, "noah@example.com", "Remember that my favorite color is blue"
    )
    token = await _login_token(client, "noah@example.com")
    response = await client.delete("/api/v1/users/me/data", headers=auth_headers(token))
    assert response.status_code == 200
    assert response.json()["deleted"] is True

    from app.db import repositories as repo

    user = await repo.get_user_by_email(db_session, "noah@example.com")
    assert user is None
    conversation = await repo.get_conversation(db_session, uuid.UUID(conversation_id))
    assert conversation is None


async def test_preferences(client):
    token = (await register_user(client, "olivia@example.com"))["access_token"]
    headers = auth_headers(token)

    updated = await client.patch(
        "/api/v1/preferences", json={"preferences": {"formality": "casual"}}, headers=headers
    )
    assert updated.status_code == 200
    assert updated.json()["preferences"] == {"formality": "casual"}

    fetched = await client.get("/api/v1/preferences", headers=headers)
    assert fetched.json()["preferences"] == {"formality": "casual"}