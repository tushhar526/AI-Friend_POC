import json
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

import app.llm.gateway as gateway
from app.core.config import Settings
from app.llm.embeddings import GoogleEmbedder, OpenAIEmbedder
from app.llm.gateway import (
    EchoGateway,
    LangChainGateway,
    clean_json_output,
    get_gateway,
    messages_to_langchain,
)


def _settings(**overrides) -> Settings:
    base = {
        "llm_provider": "google_genai",
        "llm_model": "gemini-3.1-flash-lite",
        "google_api_key": "AIzaSyDummyKey000000000000000000000000",
        "llm_temperature": 0.7,
        "llm_max_tokens": 512,
    }
    base.update(overrides)
    return Settings(_env_file=None, **base)


def _mock_model(reply: str = "hi there") -> Mock:
    model = Mock()
    model.bind.return_value = model
    model.ainvoke = AsyncMock(return_value=AIMessage(content=reply))
    return model


# --- message conversion -----------------------------------------------------


def test_messages_to_langchain_maps_all_roles():
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hello"},
        {"role": "ai", "content": "hi"},
        {"role": "assistant", "content": "yo"},
    ]
    converted = messages_to_langchain(messages)
    assert [type(m) for m in converted] == [SystemMessage, HumanMessage, AIMessage, AIMessage]
    assert [m.content for m in converted] == ["sys", "hello", "hi", "yo"]


def test_messages_to_langchain_rejects_unknown_role():
    with pytest.raises(ValueError, match="Unknown message role"):
        messages_to_langchain([{"role": "robot", "content": "x"}])


# --- JSON cleaning ----------------------------------------------------------


def test_clean_json_output_strips_fences_and_keeps_array():
    assert clean_json_output('```json\n[{"a": 1}]\n```') == '[{"a": 1}]'
    assert clean_json_output('here you go: [{"a": 1}] enjoy') == '[{"a": 1}]'
    assert clean_json_output("no facts here") == "[]"


# --- gateway construction ---------------------------------------------------


def test_get_gateway_defaults_to_echo(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "echo")
    from app.core.config import get_settings

    get_settings.cache_clear()
    gateway.get_gateway.cache_clear()
    try:
        assert isinstance(get_gateway(), EchoGateway)
    finally:
        get_settings.cache_clear()
        gateway.get_gateway.cache_clear()


@pytest.mark.asyncio
async def test_echo_gateway_behavior():
    echo = EchoGateway()
    assert await echo.complete_chat([{"role": "user", "content": "hi"}]) == "You said: hi"


@pytest.mark.asyncio
async def test_echo_gateway_extracts_remembered_memory():
    echo = EchoGateway()
    result = await echo.extract_memories("remember that I like blue")
    assert json.loads(result)[0]["content"] == "My favorite color is blue"
    assert await echo.extract_memories("nothing special here") == "[]"


def test_init_langchain_model_google_genai_uses_langchain_integration():
    settings = _settings()
    model, max_tokens_field = gateway._init_langchain_model(settings)
    assert model.__class__.__name__ == "ChatGoogleGenerativeAI"
    assert model.model == "gemini-3.1-flash-lite"
    assert max_tokens_field == "max_output_tokens"
    assert model.max_output_tokens == 512


def test_init_langchain_model_passes_provider_straight_through(monkeypatch):
    captured = {}

    def spy(**kwargs):
        captured.update(kwargs)
        return Mock()

    monkeypatch.setattr(gateway, "init_chat_model", spy)
    settings = _settings(
        llm_provider="anthropic", anthropic_api_key="sk-ant-api03-" + "0" * 90
    )
    gateway._init_langchain_model(settings)
    assert captured["model_provider"] == "anthropic"
    assert captured["model"] == "gemini-3.1-flash-lite"


def test_init_langchain_model_openai_uses_max_tokens_field():
    settings = _settings(llm_provider="openai", llm_api_key="sk-test", llm_model="gpt-4o-mini")
    model, max_tokens_field = gateway._init_langchain_model(settings)
    assert model.__class__.__name__ == "ChatOpenAI"
    assert max_tokens_field == "max_tokens"
    assert model.model_name == "gpt-4o-mini"


def test_init_langchain_model_unknown_provider_raises():
    with pytest.raises(ValueError, match="Unknown LLM_PROVIDER"):
        gateway._init_langchain_model(_settings(llm_provider="nope"))


def test_init_langchain_model_missing_api_key_raises():
    with pytest.raises(RuntimeError, match="GOOGLE_API_KEY"):
        gateway._init_langchain_model(_settings(google_api_key=""))


# --- LangChainGateway behavior ----------------------------------------------


@pytest.mark.asyncio
async def test_langchain_gateway_complete_chat_converts_messages_and_binds_tokens():
    model = _mock_model()
    gw = LangChainGateway(model)
    reply = await gw.complete_chat(
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "hello"}],
        max_tokens=64,
    )
    assert reply == "hi there"
    bound = model.bind.call_args
    assert bound.kwargs == {"max_tokens": 64}
    sent = model.ainvoke.await_args.args[0]
    assert [type(m) for m in sent] == [SystemMessage, HumanMessage]


@pytest.mark.asyncio
async def test_langchain_gateway_uses_provider_token_field():
    model = _mock_model()
    gw = LangChainGateway(model, max_tokens_field="max_output_tokens")
    await gw.complete_chat([{"role": "user", "content": "hello"}], max_tokens=64)
    assert model.bind.call_args.kwargs == {"max_output_tokens": 64}


@pytest.mark.asyncio
async def test_langchain_gateway_extract_memories_cleans_fenced_json():
    model = _mock_model(reply='```json\n[{"content": "x", "type": "semantic"}]\n```')
    gw = LangChainGateway(model)
    result = await gw.extract_memories("conversation", max_tokens=200)
    assert json.loads(result) == [{"content": "x", "type": "semantic"}]
    bound = model.bind.call_args_list[0].kwargs
    assert bound["temperature"] == 0.2


@pytest.mark.asyncio
async def test_langchain_gateway_extract_memories_invalid_output_becomes_empty_list():
    gw = LangChainGateway(_mock_model(reply="sorry, no facts"))
    assert await gw.extract_memories("conversation") == "[]"


def test_content_to_text_normalizes_string_and_blocks():
    assert gateway.content_to_text("plain") == "plain"
    assert (
        gateway.content_to_text([{"type": "text", "text": "Hi "}, {"type": "text", "text": "there!"}])
        == "Hi there!"
    )
    assert gateway.content_to_text([]) == ""


# --- embeddings (unchanged, still provider-specific HTTP) -------------------


@pytest.mark.asyncio
async def test_openai_embedder_orders_by_index():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["dimensions"] == 768
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.2, 0.2]},
                    {"index": 0, "embedding": [0.1, 0.1]},
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    provider = OpenAIEmbedder(_settings(llm_api_key="test-key"), transport=transport)
    vectors = await provider.embed(["a", "b"])
    assert vectors == [[0.1, 0.1], [0.2, 0.2]]


@pytest.mark.asyncio
async def test_google_embedder_batch_payload():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["requests"][0]["outputDimensionality"] == 768
        assert body["requests"][0]["content"]["parts"][0]["text"] == "a"
        return httpx.Response(
            200,
            json={"embeddings": [{"values": [0.5]}, {"values": [0.6]}]},
        )

    transport = httpx.MockTransport(handler)
    provider = GoogleEmbedder(_settings(), transport=transport)
    assert await provider.embed(["a", "b"]) == [[0.5], [0.6]]