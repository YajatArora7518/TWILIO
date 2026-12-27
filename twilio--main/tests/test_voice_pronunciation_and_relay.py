"""Voice pronunciation, currency-to-words, streaming buffer, and ConversationRelay resilience tests."""

from __future__ import annotations

import asyncio
import json
from datetime import date, timedelta
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import app.main as main_mod
from app.flight_engine.models import (
    AirportInfo,
    AirportResolutionResult,
    FlightOffer,
    FlightSearchRequest,
    FlightSearchResult,
)
from app.llm import VoiceSession
from app.llm_router import (
    LLMRouter,
    VoiceStreamBuffer,
    format_for_voice,
    normalize_speech_text,
    number_to_words,
    try_fast_followup_reply,
)

FUTURE = (date.today() + timedelta(days=25)).isoformat()


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0, "zero"),
        (1, "one"),
        (19, "nineteen"),
        (42, "forty two"),
        (105, "one hundred and five"),
        (5700, "five thousand seven hundred"),
        (13477, "thirteen thousand four hundred and seventy seven"),
        (125000, "one hundred and twenty five thousand"),
        (1000000, "one million"),
    ],
)
def test_number_to_words(value: int, expected: str) -> None:
    assert number_to_words(value) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("₹5,700", "five thousand seven hundred rupees"),
        ("INR 5,700", "five thousand seven hundred rupees"),
        ("Rs. 5,700", "five thousand seven hundred rupees"),
        ("Rs 6061", "six thousand sixty one rupees"),
        ("₹5,700.50", "five thousand seven hundred rupees and fifty paise"),
        ("₹1", "one rupee"),
        ("$450", "four hundred and fifty dollars"),
        ("USD 1,200.25", "one thousand two hundred dollars and twenty five cents"),
        ("€120", "one hundred and twenty euros"),
        ("£95", "ninety five pounds"),
        ("AED 1,200", "one thousand two hundred dirhams"),
        ("THB 4,500", "four thousand five hundred baht"),
        ("SGD 650", "six hundred and fifty Singapore dollars"),
        ("JPY 12,000", "twelve thousand yen"),
        ("2h 15m", "2 hours and 15 minutes"),
        ("1h 0m", "1 hour"),
        ("45m", "45 minutes"),
        ("DEL → BOM | ₹5,700", "DEL to BOM, five thousand seven hundred rupees"),
        ("DEL <-> DXB", "DEL round trip to DXB"),
    ],
)
def test_normalize_speech_text_currencies_durations_and_symbols(raw: str, expected: str) -> None:
    assert normalize_speech_text(raw) == expected


def test_normal_words_dates_and_flight_numbers_are_not_corrupted() -> None:
    src = "Flight 6E 201 departs from Delhi at 08:30 am on 2027-02-10."
    assert format_for_voice(src) == src


def test_voice_stream_buffer_handles_split_currency_tokens_without_delaying_prose() -> None:
    buf = VoiceStreamBuffer()
    # Normal words emit immediately!
    assert buf.push("A ") == "A "
    assert buf.push("layover ") == "layover "

    # Split currency across 5 separate tokens -> combined seamlessly!
    pieces = ["Price ", "is ", "₹", "5", ",", "700", ".", " Thank you!"]
    emitted = "".join(buf.push(p) for p in pieces) + buf.flush()
    assert emitted == "Price is five thousand seven hundred rupees. Thank you!"

    # Ends right after amount -> flush converts cleanly
    buf2 = VoiceStreamBuffer()
    emitted2 = "".join(buf2.push(p) for p in ["Fare ", "INR ", "5", ",700"]) + buf2.flush()
    assert emitted2 == "Fare five thousand seven hundred rupees"


def test_fast_path_speaks_rupees_in_voice_mode_and_keeps_digits_in_chat_mode() -> None:
    req = FlightSearchRequest(origin="DEL", destination="BOM", departure_date=FUTURE)
    offer = FlightOffer(
        offer_id="off_5700",
        airline="IndiGo",
        flight_numbers=["6E 201"],
        origin_airport="DEL",
        destination_airport="BOM",
        departure_time=f"{FUTURE} 08:00",
        arrival_time=f"{FUTURE} 10:15",
        total_duration_minutes=135,
        stops=0,
        price=5700.0,
        currency="INR",
        cabin_class="economy",
    )
    res = FlightSearchResult(
        request=req,
        resolved_origin=AirportResolutionResult(status="resolved", query="DEL", codes=["DEL"], airports=[AirportInfo(iata="DEL", name="IGI", city="Delhi", country="IN")]),
        resolved_destination=AirportResolutionResult(status="resolved", query="BOM", codes=["BOM"], airports=[AirportInfo(iata="BOM", name="CSMIA", city="Mumbai", country="IN")]),
        offers=[offer],
        cheapest=offer,
        fastest=offer,
        best_overall=offer,
    )
    chat_reply = try_fast_followup_reply("Which one is cheapest?", res, lang="en", voice=False)
    voice_reply = try_fast_followup_reply("Which one is cheapest?", res, lang="en", voice=True)
    assert chat_reply is not None and "INR 5,700" in chat_reply
    assert voice_reply is not None
    assert "five thousand seven hundred rupees" in voice_reply
    assert "2 hours and 15 minutes" in voice_reply
    assert "INR" not in voice_reply


def test_achat_stream_voice_mode_speaks_split_rupee_amount_cleanly() -> None:
    class _FakeStream:
        def __init__(self, items):
            self._items = items
        def __aiter__(self):
            self._i = 0
            return self
        async def __anext__(self):
            if self._i >= len(self._items):
                raise StopAsyncIteration
            v = self._items[self._i]
            self._i += 1
            return v

    class _FakeClient:
        @property
        def chat(self):
            class _C:
                async def create(self, **_kwargs):
                    tokens = ["The ", "fare ", "is ", "**₹", "5", ",", "700**", " (", "2h ", "15m", ")."]
                    return _FakeStream([
                        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=t, tool_calls=None))])
                        for t in tokens
                    ])
            return SimpleNamespace(completions=_C())

    router = LLMRouter(mode="local", async_client_factory=lambda _ep: _FakeClient())
    sess = VoiceSession(session_id="voice_stream_5700", router=router, response_format="voice")

    async def _collect():
        return "".join([c async for c in sess.achat_stream("Tell me a sample fare")])

    out = asyncio.run(_collect())
    assert "five thousand seven hundred rupees" in out
    assert "2 hours and 15 minutes" in out
    assert "**" not in out
    assert "₹" not in out


def test_conversation_relay_barge_in_and_graceful_error_recovery(monkeypatch) -> None:
    monkeypatch.delenv("ADMIN_API_TOKEN", raising=False)
    main_mod.rate_limiter.reset()

    class _BrokenStreamClient:
        @property
        def chat(self):
            class _C:
                async def create(self, **_kwargs):
                    raise ConnectionError("Connection refused")
            return SimpleNamespace(completions=_C())

    broken_router = LLMRouter(mode="local", async_client_factory=lambda _ep: _BrokenStreamClient())
    monkeypatch.setattr(main_mod, "llm_router", broken_router)

    client = TestClient(main_mod.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "setup", "callSid": "CA_RELAY_AUDIT_1", "from": "+15551234567"}))
        ws.send_text(json.dumps({"type": "prompt", "voicePrompt": "What is a layover?"}))
        buf = ""
        for _ in range(40):
            d = ws.receive_json()
            buf += d.get("token", "")
            if d.get("last"):
                break
        assert "ollama" in buf.lower() or "unavailable" in buf.lower()
        assert "connection refused" not in buf.lower()  # sanitized user message

        # Interrupt mid-flight should not crash or leave broken state
        ws.send_text(json.dumps({"type": "interrupt", "utteranceUntilInterrupt": "The"}))
        ws.send_text(json.dumps({"type": "dtmf", "digit": "0"}))
        buf2 = ""
        for _ in range(40):
            d = ws.receive_json()
            buf2 += d.get("token", "")
            if d.get("last"):
                break
        assert "these flights" not in buf2.lower()
        assert "help you" in buf2.lower()


def test_deterministic_search_reply_speaks_rupees_and_duration_in_voice_mode() -> None:
    from app.flight_engine import GlobalFlightSearchEngine, SerpApiFlightClient

    def handler(_path, params, _timeout):
        dt = params.get("outbound_date", FUTURE)
        return 200, {
            "best_flights": [
                {
                    "flights": [
                        {
                            "departure_airport": {"id": "DEL", "time": f"{dt} 08:00"},
                            "arrival_airport": {"id": "BOM", "time": f"{dt} 10:15"},
                            "duration": 135,
                            "airline": "IndiGo",
                            "flight_number": "6E 201",
                        }
                    ],
                    "total_duration": 135,
                    "price": 5700,
                    "booking_token": "bk_test",
                }
            ],
            "other_flights": [],
        }

    eng = GlobalFlightSearchEngine(
        client=SerpApiFlightClient(
            api_key="unit_test_voice",
            sync_transport=handler,
            max_retries=0,
            min_request_interval_seconds=0.0,
        )
    )
    sess = VoiceSession(session_id="det_voice_5700", engine=eng, response_format="voice")
    payload = sess.execute_tool(
        "search_live_flights",
        {"origin": "DEL", "destination": "BOM", "departure_date": FUTURE},
        user_text=f"Find flights DEL to BOM on {FUTURE}",
    )
    rendered = sess._deterministic_render_for_tool("search_live_flights", payload, lang="en")
    assert rendered is not None
    assert "five thousand seven hundred rupees" in rendered.lower()
    assert "2 hours and 15 minutes" in rendered.lower()
    assert "INR 5,700" not in rendered
    assert "2h 15m" not in rendered
