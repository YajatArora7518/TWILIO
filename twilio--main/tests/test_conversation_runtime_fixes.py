"""Unit & WebSocket regression tests for basic conversation, voice spacing, intent routing, memory, and errors."""

from __future__ import annotations

import asyncio
from datetime import date, timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

import app.main as main_mod
from app.flight_engine.exceptions import QuotaExhaustedError, RequestTimeoutError
from app.flight_engine.models import AirportInfo, AirportResolutionResult, FlightOffer, FlightSearchRequest, FlightSearchResult
from app.llm import VoiceSession, _active_state_summary
from app.llm_router import (
    INTENTS_WITHOUT_TOOLS,
    LLMRouter,
    classify_runtime_error,
    classify_turn_intent,
    format_voice_chunk,
)

FUTURE = (date.today() + timedelta(days=25)).isoformat()


def test_format_voice_chunk_preserves_inter_word_spaces() -> None:
    chunks = ["A ", "**layover** ", "is ", "the ", "time ", "between ", "flights."]
    joined = "".join(format_voice_chunk(c) for c in chunks)
    assert joined == "A layover is the time between flights."
    assert "**" not in joined


@pytest.mark.parametrize(
    ("text", "has_res", "expected"),
    [
        ("Hi, how are you?", False, "GENERAL_CONVERSATION"),
        ("What can you help me with?", False, "GENERAL_CONVERSATION"),
        ("Thank you so much!", False, "GENERAL_CONVERSATION"),
        ("What is a layover?", False, "FLIGHT_KNOWLEDGE"),
        ("Explain the difference between nonstop and direct flights.", False, "FLIGHT_KNOWLEDGE"),
        ("How early should I arrive for an international flight?", False, "FLIGHT_KNOWLEDGE"),
        ("What does PNR mean?", False, "FLIGHT_KNOWLEDGE"),
        ("Find flights from Delhi to Mumbai tomorrow", False, "FLIGHT_SEARCH"),
        ("Search flights from DEL to BOM on 2027-02-10", False, "FLIGHT_SEARCH"),
        ("Show me flights next Friday", False, "CLARIFICATION"),
        ("Make it nonstop only", True, "PREFERENCE_UPDATE"),
        ("Which one is the cheapest?", True, "FLIGHT_COMPARISON"),
        ("Select option 2", True, "FLIGHT_SELECTION"),
        ("Give me the booking link for option 1", True, "BOOKING_LINK"),
        ("Send it via SMS", True, "SMS_CONSENT"),
        ("Cancel", True, "CANCEL"),
        ("Goodbye, have a great day!", False, "GOODBYE"),
    ],
)
def test_classify_turn_intent_all_11_categories(text: str, has_res: bool, expected: str) -> None:
    assert classify_turn_intent(text, has_active_results=has_res) == expected


def test_active_state_summary_distinguishes_all_stages() -> None:
    stage0, note0 = _active_state_summary(None)
    assert stage0 == "new_conversation"
    assert "NO active flight search" in note0

    req = FlightSearchRequest(origin="DEL", destination="BOM", departure_date=FUTURE)
    offer = FlightOffer(
        offer_id="off1", airline="IndiGo", flight_numbers=["6E 201"],
        origin_airport="DEL", destination_airport="BOM",
        total_duration_minutes=135, stops=0, price=5500.0, currency="INR", cabin_class="economy",
    )
    res_empty = FlightSearchResult(
        request=req,
        resolved_origin=AirportResolutionResult(status="resolved", query="DEL", codes=["DEL"], airports=[AirportInfo(iata="DEL", name="IGI", city="Delhi", country="IN")]),
        resolved_destination=AirportResolutionResult(status="resolved", query="BOM", codes=["BOM"], airports=[AirportInfo(iata="BOM", name="CSMIA", city="Mumbai", country="IN")]),
        offers=[],
    )
    assert _active_state_summary(res_empty)[0] == "active_search_no_results"
    res_full = res_empty.model_copy(update={"offers": [offer], "cheapest": offer, "fastest": offer})
    assert _active_state_summary(res_full)[0] == "active_search_results"
    assert _active_state_summary(res_full, selected_offer=offer)[0] == "selected_itinerary"
    assert _active_state_summary(res_full, selected_offer=offer, has_booking_handoff=True)[0] == "booking_handoff"


def test_dtmf_0_does_not_say_these_flights_without_active_search() -> None:
    sess = VoiceSession(session_id="dtmf_empty", mode="live")
    reply, prompt = main_mod._dtmf_to_prompt("0", sess)
    assert prompt is None
    assert "these flights" not in (reply or "").lower()

    sess.last_search_results = [{"flight_id": "6E 201"}]
    reply2, _ = main_mod._dtmf_to_prompt("0", sess)
    assert "these flights" in (reply2 or "").lower()


def test_classify_runtime_error_specific_messages() -> None:
    assert classify_runtime_error(TimeoutError("timed out"))[0] == "model_timeout"
    assert classify_runtime_error(ConnectionError("Connection refused"))[0] == "model_unavailable"
    assert classify_runtime_error(QuotaExhaustedError("quota exhausted"))[0] == "flight_provider_unavailable"
    assert classify_runtime_error(RequestTimeoutError("SerpApi timed out"))[0] == "flight_provider_unavailable"
    assert classify_runtime_error(ValueError("Empty response"))[0] == "invalid_model_response"


def test_basic_knowledge_omits_tools_and_empty_stream_recovers() -> None:
    captured: list[dict[str, Any]] = []

    class _FakeStream:
        def __init__(self, chunks): self._chunks = chunks
        def __aiter__(self): self._i = 0; return self
        async def __anext__(self):
            if self._i >= len(self._chunks): raise StopAsyncIteration
            v = self._chunks[self._i]; self._i += 1
            return v

    class _FakeClient:
        def __init__(self, empty=False): self.empty = empty
        @property
        def chat(self):
            outer = self
            class _Completions:
                async def create(self, **kwargs):
                    captured.append(kwargs)
                    if outer.empty:
                        return _FakeStream([])
                    return _FakeStream([
                        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="A ", tool_calls=None))]),
                        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="layover ", tool_calls=None))]),
                        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="is waiting between flights.", tool_calls=None))]),
                    ])
            return SimpleNamespace(completions=_Completions())

    r_ok = LLMRouter(mode="local", async_client_factory=lambda ep: _FakeClient(empty=False))
    sess = VoiceSession(session_id="no_tools_test", router=r_ok, response_format="voice")
    assert classify_turn_intent("What is a layover?") in INTENTS_WITHOUT_TOOLS

    async def _collect(s, text):
        return "".join([c async for c in s.achat_stream(text)])

    out = asyncio.run(_collect(sess, "What is a layover?"))
    assert out == "A layover is waiting between flights."
    assert "tools" not in captured[0]  # 0 tool schemas sent!
    assert sess.last_turn_metrics["tool_calls"] == 0
    assert sess.last_turn_metrics["intent"] == "FLIGHT_KNOWLEDGE"

    r_empty = LLMRouter(mode="local", async_client_factory=lambda ep: _FakeClient(empty=True))
    sess2 = VoiceSession(session_id="empty_stream_test", router=r_empty)
    out2 = asyncio.run(_collect(sess2, "What is a layover?"))
    assert len(out2) > 10
    assert sess2.last_turn_metrics["empty_recovery"] is True


def test_ws_invalid_inputs_handled_gracefully() -> None:
    client = TestClient(main_mod.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_text("not-valid-json{{{")
        buf1 = ""
        for _ in range(20):
            d = ws.receive_json()
            buf1 += d.get("token", "")
            if d.get("last"):
                break
        assert "Invalid message format" in buf1
        ws.send_text("[]")
        buf = ""
        for _ in range(20):
            d = ws.receive_json()
            buf += d.get("token", "")
            if d.get("last"):
                break
        assert "Invalid message payload" in buf
