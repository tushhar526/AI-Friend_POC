import os

os.environ["EMBEDDING_PROVIDER"] = "hash"
os.environ["WORKER_ENABLED"] = "false"
os.environ["RATE_LIMIT_PER_MINUTE"] = "10000"
os.environ["STT_PROVIDER"] = "mock"
os.environ["TTS_PROVIDER"] = "mock"
os.environ.setdefault(
    "DATABASE_URL",
    "postgresql+asyncpg://postgres:postgres@localhost:5434/aifriend_test",
)

import pytest
from httpx import ASGITransport, AsyncClient
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.db.base import Base
from app.db.session import AsyncSessionLocal, engine
from app.llm.gateway import MEMORY_EXTRACTION_SYSTEM_PROMPT
from app.main import app
from app.llm.manager import llm_manager


class _OfflineModel:
    """Test-only stand-in for a chat model (no network, no echo provider).

    Mirrors the old offline behavior so memory-extraction and conversation
    tests run without credentials. Not a production provider.
    """

    def bind(self, **_kwargs: object) -> "_OfflineModel":
        return self

    async def ainvoke(self, messages: list) -> AIMessage:
        system_text = ""
        last_text = ""
        for message in messages:
            content = getattr(message, "content", "")
            if isinstance(message, SystemMessage):
                system_text = content
            last_text = content
        if system_text == MEMORY_EXTRACTION_SYSTEM_PROMPT and "remember" in last_text.lower():
            return AIMessage(
                content=json.dumps(
                    [
                        {
                            "content": "My favorite color is blue",
                            "type": "semantic",
                            "confidence": 0.9,
                            "sensitivity": "normal",
                            "valid_until": None,
                        }
                    ]
                )
            )
        return AIMessage(content=f"You said: {last_text}")


import json  # noqa: E402  (used by _OfflineModel above)

llm_manager.set_override(_OfflineModel())



@pytest.fixture(scope="session")
async def ensure_test_db():
    url = engine.url
    admin_url = url.set(database="postgres")
    admin_engine = create_async_engine(admin_url, isolation_level="AUTOCOMMIT")
    try:
        async with admin_engine.connect() as conn:
            exists = await conn.scalar(
                text("SELECT 1 FROM pg_database WHERE datname = :name"),
                {"name": url.database},
            )
            if not exists:
                await conn.execute(text(f'CREATE DATABASE "{url.database}"'))
    finally:
        await admin_engine.dispose()
        await engine.dispose()


@pytest.fixture
async def db_setup(ensure_test_db):
    try:
        async with engine.begin() as conn:
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            await conn.run_sync(Base.metadata.drop_all)
            await conn.run_sync(Base.metadata.create_all)
    except Exception:
        pytest.skip("PostgreSQL with pgvector is not reachable")
    yield
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await engine.dispose()


@pytest.fixture
async def client(db_setup):
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


@pytest.fixture
async def db_session(db_setup):
    async with AsyncSessionLocal() as s:
        yield s


async def register_user(client: AsyncClient, email: str, password: str = "password123") -> dict:
    response = await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password, "display_name": "Test User"},
    )
    assert response.status_code == 201, response.text
    return response.json()


def auth_headers(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}