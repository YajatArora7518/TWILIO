"""Reasoning routes must neither mutate live flight state nor access real services."""
import asyncio
from types import SimpleNamespace

import pytest

from app.llm import VoiceSession
from app.llm_router import classify_turn_intent, is_unsupported_language


@pytest.mark.parametrize("prompt", [
    "Cancel this search.", "Can you cancel my current flight search?",
    "Please clear the flight search.", "I want to stop my search.",
])
def test_cancel_only_search(prompt):
    assert classify_turn_intent(prompt) == "CANCEL"


@pytest.mark.parametrize("prompt", [
    "How can I cancel a ticket?", "Please cancel my booked ticket.",
    "Don't cancel my search.", "What happens if I cancel the reservation?",
])
def test_cancel_does_not_claim_ticket_cancel(prompt):
    assert classify_turn_intent(prompt) != "CANCEL"


@pytest.mark.parametrize("prompt", [
    "Mujhe Delhi se Mumbai flights chahiye.",
    "मुझे उड़ान चाहिए", "Quiero un vuelo", "Bonjour, je cherche un vol",
])
def test_english_only_rejects_detected_unsupported_language(prompt):
    assert is_unsupported_language(prompt)
    session = VoiceSession(mode="live")
    reply = session.chat(prompt)
    assert "English only" in reply
    assert session.last_turn_metrics["tool_calls"] == 0


@pytest.mark.parametrize("prompt", [
    "Find a flight to Nice.", "I need a flight from Oslo to Rome.",
    "Can you please look for a flight to Seoul?",
])
def test_english_airport_names_not_false_rejected(prompt):
    assert not is_unsupported_language(prompt)


def test_contextual_reasoning_no_provider_across_interfaces():
    async def scenario():
        s=VoiceSession(mode="live", response_format="chat")
        assert "The answer is 51" in s.chat("What is 17 * 3?")
        assert "The answer is 19" in await s.achat("Compute 23 - 4.")
        chunks=[c async for c in s.achat_stream("What is 7 * 8?")]
        assert "The answer is 56" in "".join(chunks)
        assert s.last_turn_metrics["provider"]=="deterministic_reasoning"
        assert s.last_turn_metrics["tool_calls"]==0
        assert s.engine.sessions.get_or_create(s.session_id).last_search_result is None
    asyncio.run(scenario())


def test_explicit_hypothetical_does_not_invoke_flight_tool_even_on_model_hallucination(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "test-model")
    session=VoiceSession(mode="live")
    prompt="In a hypothetical logic puzzle, can a flight travel from Delhi to Dubai if all routes are closed?"
    assert classify_turn_intent(prompt,has_active_results=True,pending_slot="destination")=="REASONING_QUERY"
    class Sync:
        def create(self, **kwargs):
            assert "tools" not in kwargs and "tool_choice" not in kwargs
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                tool_calls=[object()],content=None))])
    class Async:
        async def create(self, **kwargs):
            return Sync().create(**kwargs)
    assert "couldn't verify" in session.chat(prompt,client=SimpleNamespace(chat=SimpleNamespace(completions=Sync())))
    assert "couldn't verify" in asyncio.run(session.achat(prompt,client=SimpleNamespace(chat=SimpleNamespace(completions=Async()))))
    assert session.engine.sessions.get_or_create(session.session_id).last_search_result is None

@pytest.mark.parametrize("prompt", [
    "Who are you?",
    "Please introduce your role.",
    "Briefly introduce yourself.",
    "What can you help me with?",
    "In one or two English sentences, introduce yourself and say if you can purchase airline tickets.",
])
def test_capability_fast_path_is_truthful(prompt):
    session = VoiceSession(mode="live")
    reply = session.chat(prompt)
    assert "flight search assistant" in reply and "can't purchase tickets" in reply
    assert session.last_turn_metrics["provider"] == "deterministic_capability"
    assert session.last_turn_metrics["tool_calls"] == 0


def test_capability_does_not_swallow_a_second_request():
    from app.llm import _CAPABILITY_ONLY_RE
    assert not _CAPABILITY_ONLY_RE.fullmatch("Introduce yourself and find flights to Goa tomorrow.")
    assert not _CAPABILITY_ONLY_RE.fullmatch("What can you do about my delayed flight?")
