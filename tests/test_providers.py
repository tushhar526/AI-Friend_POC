"""Tests for the LLM layer: the langchain-backed `LLMManager` and the
`LLMGateway` business-logic facade.

Third-party SDKs are confined to `app/llm/manager`; here we assert provider
selection/wiring and gateway parsing. Network calls are replaced with a fake
model so the suite needs no credentials.
"""

import json
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

import app.llm.gateway as gateway
from app.core.config import Settings
from app.llm.gateway import clean_json_output, content_to_text, get_gateway, messages_to_langchain
from app.llm.manager import LLMManager, invoke_llm, llm_manager


def _settings(**overrides) -> Settings:
    base = {
        "llm_provider": "openai",
        "llm_model": "gpt-4o-mini",
        "llm_api_key": "sk-test",
        "llm_base_url": "https://api.openai.com/v1",
        "anthropic_api_key": "sk-ant-api03-" + "0" * 90,
        "anthropic_base_url": "https://api.anthropic.com",
        "google_api_key": "AIzaSyDummyKey000000000000000000000000",
        "ollama_model": "llama3.1",
        "ollama_base_url": "http://localhost:11434",
        "llm_temperature": 0.7,
        "retry_attempts": 1,
        "llm_max_tokens": 512,
    }
    base.update(overrides)
    return Settings(_env_file=None, **base)


# --- message conversion ------------------------------------------------------


def test_messages_to_langchain_maps_all_roles():
    converted = messages_to_langchain(
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hello"},
            {"role": "ai", "content": "hi"},
            {"role": "assistant", "content": "yo"},
        ]
    )
    assert [type(m).__name__ for m in converted] == [
        "SystemMessage",
        "HumanMessage",
        "AIMessage",
        "AIMessage",
    ]


def test_messages_to_langchain_rejects_unknown_role():
    with pytest.raises(ValueError, match="Unknown message role"):
        messages_to_langchain([{"role": "robot", "content": "x"}])


def test_content_to_text_normalizes_string_and_blocks():
    assert content_to_text("plain") == "plain"
    assert (
        content_to_text([{"type": "text", "text": "Hi "}, {"type": "text", "text": "there!"}])
        == "Hi there!"
    )
    assert content_to_text([]) == ""


def test_clean_json_output_strips_fences_and_keeps_array():
    assert clean_json_output('```json\n[{"a": 1}]\n```') == '[{"a": 1}]'
    assert clean_json_output("no facts here") == "[]"


# --- LLMManager --------------------------------------------------------------


def test_get_model_selects_langchain_classes():
    manager = LLMManager(_settings())
    assert isinstance(manager.get_model("openai"), ChatOpenAI)
    assert isinstance(manager.get_model("anthropic"), ChatAnthropic)
    assert isinstance(manager.get_model("google"), ChatGoogleGenerativeAI)
    assert isinstance(manager.get_model("ollama"), ChatOllama)


def test_get_model_wiring_openai():
    model = LLMManager(_settings()).get_model("openai")
    assert model.model_name == "gpt-4o-mini"
    assert str(model.openai_api_key.get_secret_value()) == "sk-test"
    assert model.openai_api_base == "https://api.openai.com/v1"


def test_get_model_wiring_anthropic():
    model = LLMManager(_settings()).get_model("anthropic")
    assert model.model == "gpt-4o-mini"
    assert str(model.anthropic_api_key.get_secret_value()) == "sk-ant-api03-" + "0" * 90


def test_get_model_wiring_google():
    model = LLMManager(_settings()).get_model("google")
    assert model.model == "gpt-4o-mini"
    assert str(model.google_api_key.get_secret_value()) == "AIzaSyDummyKey000000000000000000000000"


def test_get_model_wiring_ollama():
    model = LLMManager(_settings()).get_model("ollama")
    assert model.model == "llama3.1"
    assert model.base_url == "http://localhost:11434"


def test_get_model_unknown_raises():
    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        LLMManager(_settings()).get_model("nope")


def test_get_model_uses_override():
    fake = object()
    manager = LLMManager(_settings())
    manager.set_override(fake)
    try:
        assert manager.get_model("openai") is fake
    finally:
        manager.clear_override()


# --- gateway -----------------------------------------------------------------


class _FakeModel:
    def __init__(self, reply: str = "hi there") -> None:
        self._reply = reply

    def bind(self, **_kwargs: object) -> "_FakeModel":
        return self

    async def ainvoke(self, messages) -> AIMessage:
        return AIMessage(content=self._reply)


@pytest.fixture
def fake_model(monkeypatch):
    model = _FakeModel()
    monkeypatch.setattr(llm_manager, "get_model", lambda provider=None, api_key=None: model)
    return model


@pytest.mark.asyncio
async def test_gateway_complete_chat_uses_model(fake_model):
    gw = get_gateway()
    assert await gw.complete_chat([{"role": "user", "content": "hi"}]) == "hi there"


@pytest.mark.asyncio
async def test_gateway_extract_memories_cleans_fenced_json(fake_model):
    fake_model._reply = '```json\n[{"content": "keep", "type": "semantic"}]\n```'
    gw = get_gateway()
    result = await gw.extract_memories("remember that I like blue", max_tokens=200)
    assert json.loads(result) == [{"content": "keep", "type": "semantic"}]


@pytest.mark.asyncio
async def test_gateway_extract_memories_invalid_json_degrades_to_empty(fake_model):
    fake_model._reply = "sorry, no facts"
    gw = get_gateway()
    assert await gw.extract_memories("conversation") == "[]"


@pytest.mark.asyncio
async def test_invoke_llm_binds_max_tokens():
    captured = {}

    class Capturing:
        def bind(self, **kwargs):
            captured.update(kwargs)
            return self

        async def ainvoke(self, payload):
            return AIMessage(content="ok")

    await invoke_llm(Capturing(), [{"role": "user", "content": "x"}], max_tokens=128)
    assert captured == {"max_tokens": 128}


@pytest.mark.parametrize(
    "provider,expected_param",
    [
        ("openai", "max_tokens"),
        ("anthropic", "max_tokens"),
        ("google", "max_output_tokens"),
        ("ollama", "num_predict"),
    ],
)
@pytest.mark.asyncio
async def test_invoke_llm_maps_max_tokens_per_provider(monkeypatch, provider, expected_param):
    captured: dict = {}
    model = LLMManager(_settings()).get_model(provider)

    def _bind(self, **kwargs):
        captured.update(kwargs)
        return self

    async def _ainvoke(self, payload, **kwargs):
        return AIMessage(content="ok")

    monkeypatch.setattr(type(model), "bind", _bind)
    monkeypatch.setattr(type(model), "ainvoke", _ainvoke)
    await invoke_llm(model, [{"role": "user", "content": "x"}], max_tokens=256)
    assert captured == {expected_param: 256}
