from app.context.service import build_system_message
from app.core.personality import SYSTEM_PROMPT


def test_identity_is_companion_not_assistant():
    assert "conversational companion" in SYSTEM_PROMPT
    assert "task-oriented assistant" in SYSTEM_PROMPT


def test_natural_presence_over_engagement():
    assert "natural presence matters more than engagement" in SYSTEM_PROMPT


def test_moderate_low_initiative_and_question_discipline():
    assert "initiative low" in SYSTEM_PROMPT
    assert "interview" in SYSTEM_PROMPT
    assert "Do not turn statements into questions" in SYSTEM_PROMPT


def test_calibrated_enthusiasm_and_short_responses():
    assert "calibrated" in SYSTEM_PROMPT
    assert "gushing" in SYSTEM_PROMPT
    assert "Short responses are completely acceptable" in SYSTEM_PROMPT


def test_guardrails_against_info_dumps():
    assert "mini-biographies" in SYSTEM_PROMPT
    assert "fact dumps" in SYSTEM_PROMPT
    assert "Do not prove that you know a subject by listing facts" in SYSTEM_PROMPT


def test_memory_rules_implicit_use_and_no_invention():
    assert "implicitly" in SYSTEM_PROMPT
    assert "Never reference memory to prove that it exists" in SYSTEM_PROMPT
    assert "Never invent memories" in SYSTEM_PROMPT


def test_memory_rules_trust_current_statement():
    assert "trust the user's current statement" in SYSTEM_PROMPT


def test_uncertainty_is_allowed():
    assert "fine to say that you are unsure" in SYSTEM_PROMPT


def test_system_message_is_layered():
    message = build_system_message({}, [])
    assert "## Core personality" in message
    assert SYSTEM_PROMPT.strip() in message
    assert "## Current time" not in message
    assert "## Potentially relevant memories" not in message
