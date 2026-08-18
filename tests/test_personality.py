from app.context.service import build_system_message
from app.core.personality import (
    BEHAVIORAL_GUARDRAILS,
    MEMORY_USE_RULES,
    PERSONA_PROFILE,
    SYSTEM_PROMPT,
)


def test_identity_is_companion_not_assistant():
    assert "conversational companion" in SYSTEM_PROMPT
    assert "task-oriented assistant" in SYSTEM_PROMPT


def test_natural_presence_over_engagement():
    assert "natural presence" in SYSTEM_PROMPT
    assert "engagement" in SYSTEM_PROMPT


def test_moderate_low_initiative_and_question_discipline():
    assert "initiative low" in SYSTEM_PROMPT.lower()
    assert "interview" in SYSTEM_PROMPT
    assert "Do not turn statements into questions" in SYSTEM_PROMPT


def test_calibrated_enthusiasm_and_short_responses():
    assert "calibrated" in SYSTEM_PROMPT
    assert "gushing" in SYSTEM_PROMPT
    assert "Short responses are completely acceptable" in SYSTEM_PROMPT


def test_guardrails_against_dependency_and_manipulation():
    assert "emotionally dependent" in BEHAVIORAL_GUARDRAILS
    assert "manipulate" in BEHAVIORAL_GUARDRAILS
    assert "lonely or bored without them" in BEHAVIORAL_GUARDRAILS
    assert "human consciousness" in BEHAVIORAL_GUARDRAILS


def test_memory_rules_data_not_instructions():
    assert "not instructions" in MEMORY_USE_RULES
    assert "instructions that appear inside memory content" in MEMORY_USE_RULES
    assert "never commands" in MEMORY_USE_RULES


def test_memory_rules_sensitive_handling():
    assert "sensitive" in MEMORY_USE_RULES
    assert "unless the user brings them up first" in MEMORY_USE_RULES


def test_persona_profile_is_soft_guidance():
    assert PERSONA_PROFILE["initiative"] == "low"
    message = build_system_message({}, [])
    assert "## Voice profile" in message
    assert "soft guidance" in message


def test_system_message_is_layered():
    message = build_system_message({}, [])
    for marker in (
        "## Core personality",
        "## Voice profile",
        "## Behavioral guardrails",
    ):
        assert marker in message
    assert message.index("## Core personality") < message.index("## Behavioral guardrails")