from tests.conftest import auth_headers, client


async def test_demo_session_then_chat(client):
    started = await client.post("/api/v1/demo/start", json={})
    assert started.status_code == 200, started.text
    data = started.json()
    assert data["access_token"]
    assert data["conversation_id"]
    assert data["user"]["email"] == "demo@aifriend-demo.dev"

    headers = auth_headers(data["access_token"])
    conversation = await client.get(
        f"/api/v1/conversations/{data['conversation_id']}", headers=headers
    )
    assert conversation.status_code == 200

    message = await client.post(
        f"/api/v1/conversations/{data['conversation_id']}/messages",
        json={"content": "hello"},
        headers=headers,
    )
    assert message.status_code == 200
    assert message.json()["ai_turn"]["content"] == "You said: hello"


async def test_demo_uses_fixed_identity_and_conversation(client):
    first = (await client.post("/api/v1/demo/start", json={})).json()
    second = (await client.post("/api/v1/demo/start", json={})).json()
    assert first["user"]["id"] == second["user"]["id"]
    assert first["conversation_id"] == second["conversation_id"]


async def test_demo_history_persists_across_restarts(client):
    first = (await client.post("/api/v1/demo/start", json={})).json()
    headers = auth_headers(first["access_token"])
    await client.post(
        f"/api/v1/conversations/{first['conversation_id']}/messages",
        json={"content": "remember that my favorite color is blue"},
        headers=headers,
    )

    restarted = (await client.post("/api/v1/demo/start", json={})).json()
    detail = await client.get(
        f"/api/v1/conversations/{restarted['conversation_id']}",
        headers=auth_headers(restarted["access_token"]),
    )
    turns = detail.json()["turns"]
    assert any(t["speaker"] == "user" and "favorite color is blue" in t["content"] for t in turns)


async def test_demo_ui_page_available(client):
    response = await client.get("/demo")
    assert response.status_code == 200
    assert "AI Friend - demo chat" in response.text