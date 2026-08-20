"""LLM gateway: the business-logic seam between services and chat models.

Owns prompt composition (memory-extraction system prompt) and output parsing
(JSON fence/commentary cleaning). It builds langchain messages and invokes the
model via `app.llm.manager` (which owns the vendor SDKs and the concurrency
limit). No third-party SDK is imported directly here.
"""

import json
import logging
import re
from abc import ABC, abstractmethod
from functools import lru_cache
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from app.core.config import get_settings
from app.llm.manager import invoke_llm, llm_manager

logger = logging.getLogger("app.llm")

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
    """Convert project message dicts ({role, content}) to langchain messages."""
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
    """Normalize a langchain response's content (str or list of text blocks) to str."""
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


class ProviderGateway(LLMGateway):
    """Wraps the langchain model returned by `LLMManager` with project prompt/parse logic."""

    def __init__(self, provider: str | None = None) -> None:
        self._provider = provider or get_settings().llm_provider

    async def complete_chat(self, messages: list[dict[str, str]], max_tokens: int | None = None) -> str:
        model = llm_manager.get_model(self._provider)
        result = await invoke_llm(model, messages_to_langchain(messages), max_tokens=max_tokens)
        return content_to_text(result.content)

    async def extract_memories(self, conversation_text: str, max_tokens: int | None = None) -> str:
        model = llm_manager.get_model(self._provider)
        result = await invoke_llm(
            model,
            [
                SystemMessage(content=MEMORY_EXTRACTION_SYSTEM_PROMPT),
                HumanMessage(content=conversation_text),
            ],
            max_tokens=max_tokens,
        )
        cleaned = clean_json_output(content_to_text(result.content))
        try:
            json.loads(cleaned)
        except json.JSONDecodeError:
            logger.warning("memory extraction returned invalid JSON: %r", cleaned[:200])
            return "[]"
        return cleaned


@lru_cache
def get_gateway() -> LLMGateway:
    """Cached gateway for the configured provider (composition root)."""
    return ProviderGateway()