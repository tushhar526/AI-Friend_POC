import json
import logging
import re
from abc import ABC, abstractmethod
from functools import lru_cache
from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from app.core.config import Settings, get_settings
from app.core.retry import with_retry

logger = logging.getLogger("app.llm")

# LLM_PROVIDER is a LangChain provider identifier (google_genai | openai | anthropic)
# and is passed straight to init_chat_model(model_provider=...) — LangChain owns
# provider names; the project defines no aliases.

# Settings stores a distinct key field per provider, so the key is resolved here
# and handed to LangChain explicitly (the .env file is not loaded into os.environ).
_API_KEY_FIELDS: dict[str, str] = {
    "google_genai": "google_api_key",
    "openai": "llm_api_key",
    "anthropic": "anthropic_api_key",
}

_BASE_URL_FIELDS: dict[str, str] = {
    "openai": "llm_base_url",
    "anthropic": "anthropic_base_url",
}

# The Google Gemini integration names the token limit max_output_tokens;
# OpenAI and Anthropic use max_tokens.
_MAX_TOKENS_FIELDS: dict[str, str] = {
    "google_genai": "max_output_tokens",
    "openai": "max_tokens",
    "anthropic": "max_tokens",
}

MEMORY_EXTRACTION_SYSTEM_PROMPT = (
    "You are the memory extraction engine for a companion AI. "
    "From the conversation excerpt, extract durable facts worth remembering. "
    "Prefer selectivity: extract only facts useful across future conversations; "
    "ignore small talk, filler, and transient statements.\n"
    "Each turn is prefixed with its timestamp as in "
    "[2026-08-17T14:32:00+05:30] speaker: message. "
    "Interpret relative temporal expressions (today, yesterday, tomorrow, "
    "this/next/last Friday, this week, this month, this month's last Friday, "
    "in two weeks, last month, etc.) against the timestamp of the turn in "
    "which they were said, not against the current date. "
    "When a fact depends on a relative date, store the resolved absolute date "
    "(ISO 8601, with the offset of the turn timestamp) in the content so the "
    "memory stays correct when retrieved later.\n"
    "Return a JSON array of objects with fields: "
    "content (string), type (one of episodic, semantic, behavioral, "
    "entity_relationship, temporary, sensitive), "
    "confidence (number 0..1), sensitivity (normal, personal, sensitive), "
    "valid_until (ISO 8601 string or null for temporary facts), "
    "source_speaker (user or ai, the speaker whose statement the fact comes from).\n"
    "Return only the JSON array, no commentary."
)

_JSON_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def clean_json_output(raw: str) -> str:
    """Strip markdown fences and non-JSON commentary, fall back to empty array."""
    fenced = _JSON_FENCE.search(raw)
    if fenced:
        raw = fenced.group(1)
    start = raw.find("[")
    end = raw.rfind("]")
    if start != -1 and end > start:
        return raw[start : end + 1]
    return "[]"


def messages_to_langchain(messages: list[dict[str, str]]) -> list[BaseMessage]:
    """Convert project message dicts ({role, content}) to LangChain messages."""
    converted: list[BaseMessage] = []
    for message in messages:
        role = message["role"]
        content = message["content"]
        if role == "system":
            converted.append(SystemMessage(content=content))
        elif role == "user":
            converted.append(HumanMessage(content=content))
        elif role in ("ai", "assistant"):
            converted.append(AIMessage(content=content))
        else:
            raise ValueError(f"Unknown message role {role!r}")
    return converted


def content_to_text(content: Any) -> str:
    """Normalize a LangChain response's content (str or list of text blocks) to str."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts)
    return str(content) if content else ""


class LLMGateway(ABC):
    """Project-facing adapter over the configured chat model."""

    @abstractmethod
    async def complete_chat(self, messages: list[dict[str, str]], max_tokens: int | None = None) -> str:
        raise NotImplementedError

    @abstractmethod
    async def extract_memories(self, conversation_text: str, max_tokens: int | None = None) -> str:
        raise NotImplementedError


class EchoGateway(LLMGateway):
    """Offline deterministic stub for development and tests. Not a LangChain model."""

    async def complete_chat(self, messages: list[dict[str, str]], max_tokens: int | None = None) -> str:
        last = messages[-1]["content"]
        return f"You said: {last}"

    async def extract_memories(self, conversation_text: str, max_tokens: int | None = None) -> str:
        if "remember" in conversation_text.lower():
            return json.dumps(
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
        return "[]"


class LangChainGateway(LLMGateway):
    """Adapts a LangChain BaseChatModel to the project's gateway interface."""

    def __init__(self, model: BaseChatModel, max_tokens_field: str = "max_tokens", settings: Settings | None = None) -> None:
        self._model = model
        self._max_tokens_field = max_tokens_field
        self._settings = settings or get_settings()

    async def complete_chat(self, messages: list[dict[str, str]], max_tokens: int | None = None) -> str:
        model = self._model
        if max_tokens is not None:
            model = model.bind(**{self._max_tokens_field: max_tokens})
        response = await with_retry(
            lambda: model.ainvoke(messages_to_langchain(messages)),
            name="chat.complete",
            attempts=self._settings.retry_attempts,
            base_delay=self._settings.retry_base_delay,
        )
        return content_to_text(response.content)

    async def extract_memories(self, conversation_text: str, max_tokens: int | None = None) -> str:
        model = self._model.bind(temperature=0.2)
        if max_tokens is not None:
            model = model.bind(**{self._max_tokens_field: max_tokens})
        response = await with_retry(
            lambda: model.ainvoke(
                [
                    SystemMessage(content=MEMORY_EXTRACTION_SYSTEM_PROMPT),
                    HumanMessage(content=conversation_text),
                ]
            ),
            name="memory.extraction",
            attempts=self._settings.retry_attempts,
            base_delay=self._settings.retry_base_delay,
        )
        raw = content_to_text(response.content)
        cleaned = clean_json_output(raw)
        try:
            json.loads(cleaned)
        except json.JSONDecodeError:
            logger.warning("memory extraction returned invalid JSON: %r", raw[:200])
            return "[]"
        return cleaned


def _init_langchain_model(settings: Settings) -> tuple[BaseChatModel, str]:
    provider = settings.llm_provider
    key_field = _API_KEY_FIELDS.get(provider)
    if key_field is None:
        raise ValueError(
            f"Unknown LLM_PROVIDER {provider!r}; choose from {sorted(_API_KEY_FIELDS)} or 'echo'"
        )

    api_key = getattr(settings, key_field)
    if not api_key:
        raise RuntimeError(
            f"API key for LLM_PROVIDER {provider!r} is not configured; set {key_field.upper()} in .env"
        )

    max_tokens_field = _MAX_TOKENS_FIELDS[provider]
    kwargs: dict[str, Any] = {
        "model": settings.llm_model,
        "model_provider": provider,
        "api_key": api_key,
        "temperature": settings.llm_temperature,
        max_tokens_field: settings.llm_max_tokens,
    }
    base_url_field = _BASE_URL_FIELDS.get(provider)
    if base_url_field:
        base_url = getattr(settings, base_url_field)
        if base_url:
            kwargs["base_url"] = base_url

    return init_chat_model(**kwargs), max_tokens_field


@lru_cache
def get_gateway() -> LLMGateway:
    settings = get_settings()
    if settings.llm_provider == "echo":
        return EchoGateway()
    model, max_tokens_field = _init_langchain_model(settings)
    return LangChainGateway(model, max_tokens_field=max_tokens_field)