from tests.conftest import auth_headers, register_user


async def test_register_and_login(client):
    token_data = await register_user(client, "alice@example.com")
    assert token_data["access_token"]
    assert token_data["user"]["email"] == "alice@example.com"
    assert token_data["user"]["display_name"] == "Test User"

    response = await client.post(
        "/api/v1/auth/login", json={"email": "alice@example.com", "password": "password123"}
    )
    assert response.status_code == 200
    assert response.json()["access_token"]


async def test_register_duplicate_email(client):
    await register_user(client, "bob@example.com")
    response = await client.post(
        "/api/v1/auth/register", json={"email": "bob@example.com", "password": "password123"}
    )
    assert response.status_code == 409


async def test_login_wrong_password(client):
    await register_user(client, "carol@example.com")
    response = await client.post(
        "/api/v1/auth/login", json={"email": "carol@example.com", "password": "wrong-password"}
    )
    assert response.status_code == 401


async def test_me_requires_token(client):
    response = await client.get("/api/v1/users/me")
    assert response.status_code == 401


async def test_me(client):
    token_data = await register_user(client, "dave@example.com")
    response = await client.get("/api/v1/users/me", headers=auth_headers(token_data["access_token"]))
    assert response.status_code == 200
    assert response.json()["email"] == "dave@example.com"