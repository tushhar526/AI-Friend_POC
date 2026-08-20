"""LLM provider manager (single composition root for chat models).

A thin stateless factory that returns a fresh langchain chat-model instance
per request, plus a process-wide asyncio concurrency limit shared across all
in-flight LLM calls. Returning a new instance per call avoids stale HTTP
clients / event-loop ownership issues.

Raw third-party SDK types are confined to this module; everything else depends
on `app.llm.gateway` (which converts message dicts and normalizes output).
"""

from asyncio import Semaphore
from typing import Any

from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from app.core.config import Settings, get_settings

llm_semaphore = Semaphore(get_settings().llm_concurrency_limit)

# Each vendor accepts a different keyword for the max-output-token limit; the
# generic `bind(max_tokens=...)` only works for OpenAI/Anthropic.
_MAX_TOKENS_PARAM = {
    ChatOpenAI: "max_tokens",
    ChatAnthropic: "max_tokens",
    ChatGoogleGenerativeAI: "max_output_tokens",
    ChatOllama: "num_predict",
}


class LLMManager:
    """Stateless factory: a fresh model instance is returned per request."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._override: Any | None = None

    def set_override(self, model: Any) -> None:
        """Inject a model (tests / DI). None resets to real providers."""
        self._override = model

    def clear_override(self) -> None:
        self._override = None

    def get_model(self, provider: str | None = None, api_key: str | None = None) -> Any:
        if self._override is not None:
            return self._override

        provider = provider or self.settings.llm_provider

        if provider == "openai":
            key = api_key or self.settings.llm_api_key
            return ChatOpenAI(
                model=self.settings.llm_model,
                temperature=self.settings.llm_temperature,
                api_key=key,
                base_url=self.settings.llm_base_url or None,
            )

        if provider == "anthropic":
            key = api_key or self.settings.anthropic_api_key
            return ChatAnthropic(
                model=self.settings.llm_model,
                temperature=self.settings.llm_temperature,
                api_key=key,
                base_url=self.settings.anthropic_base_url or None,
            )

        if provider == "google":
            key = api_key or self.settings.google_api_key
            return ChatGoogleGenerativeAI(
                model=self.settings.llm_model,
                temperature=self.settings.llm_temperature,
                top_p=0,
                top_k=1,
                api_key=key,
            )

        if provider == "ollama":
            return ChatOllama(
                model=self.settings.ollama_model,
                base_url=self.settings.ollama_base_url,
                format="json",
                temperature=self.settings.llm_temperature,
            )

        raise ValueError(f"Unsupported LLM provider: {provider!r}")


async def invoke_llm(chain: Any, payload: Any, max_tokens: int | None = None) -> Any:
    """Invoke a langchain model under the shared concurrency limit.

    `max_tokens` is translated to the vendor-specific bind keyword (Gemini uses
    `max_output_tokens`, Ollama `num_predict`, OpenAI/Anthropic `max_tokens`).
    """
    if max_tokens is not None:
        param = "max_tokens"
        for model_cls, name in _MAX_TOKENS_PARAM.items():
            if isinstance(chain, model_cls):
                param = name
                break
        chain = chain.bind(**{param: max_tokens})
    async with llm_semaphore:
        return await chain.ainvoke(payload)


llm_manager = LLMManager()