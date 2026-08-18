import json
from unittest.mock import AsyncMock

import httpx
import pytest

from app.core.retry import is_transient_error, with_retry
from app.llm.embeddings import GoogleEmbedder, OpenAIEmbedder
from app.llm.gateway import LangChainGateway
from langchain_core.messages import AIMessage

from tests.test_providers import _mock_model, _settings


# --- retry manager ----------------------------------------------------------


async def test_with_retry_succeeds_after_transient_failures():
    calls = 0

    async def flaky():
        nonlocal calls
        calls += 1
        if calls < 3:
            raise httpx.ConnectError("temporary failure in name resolution")
        return "ok"

    assert await with_retry(flaky, name="flaky", attempts=3, base_delay=0.01) == "ok"
    assert calls == 3


async def test_with_retry_raises_original_error_after_exhausting_attempts():
    calls = 0

    async def always_failing():
        nonlocal calls
        calls += 1
        raise httpx.ConnectError("boom")

    with pytest.raises(httpx.ConnectError, match="boom"):
        await with_retry(always_failing, name="f", attempts=3, base_delay=0.01)
    assert calls == 3


async def test_with_retry_does_not_retry_non_transient_errors():
    calls = 0

    async def bad_config():
        nonlocal calls
        calls += 1
        raise RuntimeError("API key not configured")

    with pytest.raises(RuntimeError):
        await with_retry(bad_config, name="f", attempts=3, base_delay=0.01)
    assert calls == 1


def test_is_transient_error_classification():
    def status_error(code: int) -> httpx.HTTPStatusError:
        return httpx.HTTPStatusError(
            "boom",
            request=httpx.Request("GET", "http://x"),
            response=httpx.Response(code),
        )

    assert is_transient_error(httpx.ConnectError("dns"))
    assert is_transient_error(httpx.ReadTimeout("slow"))
    assert is_transient_error(httpx.RemoteProtocolError("reset"))
    assert is_transient_error(OSError("socket closed"))
    assert is_transient_error(status_error(503))
    assert is_transient_error(status_error(429))
    assert is_transient_error(status_error(408))

    assert not is_transient_error(ValueError("bad input"))
    assert not is_transient_error(RuntimeError("missing key"))
    assert not is_transient_error(status_error(401))
    assert not is_transient_error(status_error(400))


# --- embedders retry --------------------------------------------------------


def _flaky_transport(body: dict, fail_calls: int = 1):
    state = {"calls": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        state["calls"] += 1
        if state["calls"] <= fail_calls:
            raise httpx.ConnectError("temporary failure in name resolution")
        return httpx.Response(200, json=body)

    return httpx.MockTransport(handler), state


async def test_google_embedder_retries_transient_connect_error():
    settings = _settings(retry_attempts=3, retry_base_delay=0.01)
    transport, state = _flaky_transport({"embeddings": [{"values": [0.5]}, {"values": [0.6]}]})
    provider = GoogleEmbedder(settings, transport=transport)
    assert await provider.embed(["a", "b"]) == [[0.5], [0.6]]
    assert state["calls"] == 2


async def test_openai_embedder_retries_server_error_response():
    settings = _settings(llm_api_key="test-key", retry_attempts=3, retry_base_delay=0.01)
    state = {"calls": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        state["calls"] += 1
        if state["calls"] == 1:
            return httpx.Response(503, text="overloaded")
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.1]}]})

    provider = OpenAIEmbedder(settings, transport=httpx.MockTransport(handler))
    assert await provider.embed(["a"]) == [[0.1]]
    assert state["calls"] == 2


async def test_embedder_does_not_retry_configuration_errors():
    settings = _settings(llm_api_key="", retry_attempts=3, retry_base_delay=0.01)
    with pytest.raises(RuntimeError, match="LLM_API_KEY"):
        await OpenAIEmbedder(settings).embed(["a"])


# --- gateway retry ----------------------------------------------------------


async def test_langchain_gateway_retries_transient_ainvoke_failure():
    model = _mock_model()
    model.ainvoke = AsyncMock(
        side_effect=[httpx.ConnectError("boom"), AIMessage(content="recovered")]
    )
    gw = LangChainGateway(model, settings=_settings(retry_attempts=3, retry_base_delay=0.01))
    assert await gw.complete_chat([{"role": "user", "content": "hello"}]) == "recovered"
    assert model.ainvoke.await_count == 2


async def test_langchain_gateway_extract_memories_retries():
    model = _mock_model()
    model.ainvoke = AsyncMock(
        side_effect=[
            httpx.ReadTimeout("slow"),
            AIMessage(content='[{"content": "x", "type": "semantic"}]'),
        ]
    )
    gw = LangChainGateway(model, settings=_settings(retry_attempts=3, retry_base_delay=0.01))
    assert json.loads(await gw.extract_memories("conversation")) == [
        {"content": "x", "type": "semantic"}
    ]
    assert model.ainvoke.await_count == 2