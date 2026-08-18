import uuid

from tests.conftest import auth_headers, register_user


async def test_conversation_lifecycle(client):
    token = (await register_user(client, "erin@example.com"))["access_token"]
    headers = auth_headers(token)

    created = await client.post("/api/v1/conversations", json={"title": "First chat"}, headers=headers)
    assert created.status_code == 201, created.text
    conversation_id = created.json()["id"]

    response = await client.post(
        f"/api/v1/conversations/{conversation_id}/messages",
        json={"content": "hello there"},
        headers=headers,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["user_turn"]["speaker"] == "user"
    assert body["user_turn"]["content"] == "hello there"
    assert body["ai_turn"]["speaker"] == "ai"
    assert body["ai_turn"]["content"] == "You said: hello there"
    assert body["ai_turn"]["turn_index"] == body["user_turn"]["turn_index"] + 1

    listed = await client.get("/api/v1/conversations", headers=headers)
    assert listed.status_code == 200
    assert any(c["id"] == conversation_id for c in listed.json())

    detail = await client.get(f"/api/v1/conversations/{conversation_id}", headers=headers)
    assert detail.status_code == 200
    turns = detail.json()["turns"]
    assert [t["speaker"] for t in turns] == ["user", "ai"]
    assert detail.json()["title"] == "First chat"


async def test_conversation_ownership(client):
    alice = (await register_user(client, "frank@example.com"))["access_token"]
    bob = (await register_user(client, "grace@example.com"))["access_token"]

    created = await client.post(
        "/api/v1/conversations", json={}, headers=auth_headers(alice)
    )
    conversation_id = created.json()["id"]

    response = await client.get(
        f"/api/v1/conversations/{conversation_id}", headers=auth_headers(bob)
    )
    assert response.status_code == 404

    response = await client.post(
        f"/api/v1/conversations/{conversation_id}/messages",
        json={"content": "intruding"},
        headers=auth_headers(bob),
    )
    assert response.status_code == 404


async def test_message_in_unknown_conversation(client):
    token = (await register_user(client, "henry@example.com"))["access_token"]
    response = await client.post(
        f"/api/v1/conversations/{uuid.uuid4()}/messages",
        json={"content": "hi"},
        headers=auth_headers(token),
    )
    assert response.status_code == 404