"""Regression tests for Phases 2, 3, and 5:
- Incremental cross-chunk StreamingUrlGuard (chat & voice modes, parity with ground_booking_urls)
- StructuredTripMemory sync (including premium_economy) & reset via _clear_flight_state()
- RecoveryManager bounded helpers & telemetry
"""

from __future__ import annotations

import pytest

from app.domain_policy import StreamingUrlGuard, ground_booking_urls
from app.flight_engine.airports import get_airport_index
from app.flight_engine.models import (
    CabinClass,
    FlightOffer,
    FlightSearchRequest,
    FlightSearchResult,
    FlightSegment,
    TripType,
)
from app.llm import VoiceSession

VERIFIED = {
    "https://www.google.com/travel/flights?flt=DEL.BOM",
    "https://en.wikipedia.org/wiki/Air_(airline)",
    "http://localhost:8000/book/abc123",
}


def _stream(chunks: list[str], verified=VERIFIED, mode: str = "chat") -> tuple[list[str], str, list[str]]:
    guard = StreamingUrlGuard(verified, mode=mode)
    emitted = [guard.push(c) for c in chunks]
    tail = guard.flush()
    if tail:
        emitted.append(tail)
    return emitted, "".join(emitted), guard.stripped_urls


def test_streaming_url_guard_normal_prose_zero_hold() -> None:
    guard = StreamingUrlGuard(VERIFIED, mode="chat")
    assert guard.push("Flights ") == "Flights "
    assert guard.push("with ") == "with "
    assert guard.push("show ") == "show "
    assert guard.push("IndiGo ") == "IndiGo "
    assert guard.flush() == ""


@pytest.mark.parametrize(
    "chunks",
    [
        ["Visit ", "h", "t", "t", "p", "s", ":", "/", "/", "evil.com/book", " now."],
        ["Visit http", "s://evil.com/book now."],
        ["Visit https:", "//evil.com/book now."],
        ["Visit https:/", "/evil.com/book now."],
        ["Visit w", "w", "w", ".", "evil.com/book now."],
        ["Visit WW", "W.EVIL.COM/book now."],
    ],
)
def test_streaming_url_guard_split_scheme_and_www(chunks: list[str]) -> None:
    emitted, full, stripped = _stream(chunks, mode="chat")
    for piece in emitted:
        assert "evil.com" not in piece
        assert "http" not in piece.lower()
        assert "www." not in piece.lower()
    assert full == "Visit [unverified link removed] now."
    assert len(stripped) == 1


def test_streaming_url_guard_verified_vs_spoofed_domain() -> None:
    _, full_ok, stripped_ok = _stream(
        ["Book at https://www.google.", "com/travel/flights", "?flt=DEL.BOM."],
        mode="chat",
    )
    assert full_ok == "Book at https://www.google.com/travel/flights?flt=DEL.BOM."
    assert stripped_ok == []

    _, full_bad, stripped_bad = _stream(
        ["Book at https://www.google.com", ".evil.com/travel/flights?flt=DEL.BOM"],
        mode="chat",
    )
    assert full_bad == "Book at [unverified link removed]"
    assert stripped_bad == ["https://www.google.com.evil.com/travel/flights?flt=DEL.BOM"]


def test_streaming_url_guard_markdown_and_voice_mode() -> None:
    _, full_num, _ = _stream(["Option [1", "] costs INR 5000."], mode="chat")
    assert full_num == "Option [1] costs INR 5000."

    emitted, full_bad, stripped = _stream(
        ["Use [Book ", "Now](https://", "fake.airline/confirm) today."],
        mode="chat",
    )
    assert all("fake.airline" not in p for p in emitted)
    assert full_bad == "Use [unverified link removed] today."
    assert stripped == ["https://fake.airline/confirm"]

    _, full_chat, _ = _stream(["[Open Handoff](http://localhost:8000", "/book/abc123)"], mode="chat")
    assert full_chat == "[Open Handoff](http://localhost:8000/book/abc123)"

    _, full_voice, _ = _stream(["[Open Handoff](http://localhost:8000", "/book/abc123)"], mode="voice")
    assert full_voice == "Open Handoff (link available)"


def test_streaming_url_guard_balanced_parens_and_parity() -> None:
    cleaned, stripped = ground_booking_urls(
        "See (https://en.wikipedia.org/wiki/Air_(airline)) and [Fake](https://evil.com/a(b)).",
        VERIFIED,
    )
    assert cleaned == "See (https://en.wikipedia.org/wiki/Air_(airline)) and [unverified link removed]."
    assert stripped == ["https://evil.com/a(b)"]


def test_trip_memory_sync_premium_economy_and_reset() -> None:
    sess = VoiceSession(session_id="phase2_mem_test", mode="live")
    idx = get_airport_index()
    req = FlightSearchRequest(
        origin="DEL",
        destination="BOM",
        departure_date="2027-01-15",
        trip_type=TripType.ONE_WAY,
        adults=2,
        cabin_class=CabinClass.PREMIUM_ECONOMY,
        max_stops=0,
        max_budget=18000,
        currency="INR",
    )
    seg = FlightSegment(
        airline="Air India",
        airline_code="AI",
        flight_number="AI 101",
        departure_airport="DEL",
        arrival_airport="BOM",
        departure_time="2027-01-15 09:00",
        arrival_time="2027-01-15 11:15",
        duration_minutes=135,
    )
    offer = FlightOffer(
        offer_id="ai101",
        airline="Air India",
        flight_numbers=["AI 101"],
        origin_airport="DEL",
        destination_airport="BOM",
        departure_time="2027-01-15 09:00",
        arrival_time="2027-01-15 11:15",
        total_duration_minutes=135,
        stops=0,
        price=12500,
        currency="INR",
        cabin_class="premium_economy",
        segments=[seg],
    )
    res = FlightSearchResult(
        request=req,
        resolved_origin=idx.resolve("DEL"),
        resolved_destination=idx.resolve("BOM"),
        offers=[offer],
        unfiltered_offers=[offer],
    )
    sess._sync_memory_from_search(res)
    assert sess.trip_memory.origin == "DEL"
    assert sess.trip_memory.destination == "BOM"
    assert sess.trip_memory.cabin_class == "premium economy"
    assert sess.trip_memory.adults == 2
    assert sess.trip_memory.revision >= 1

    sess._clear_flight_state()
    assert sess.trip_memory.origin is None
    assert sess.trip_memory.destination is None


def test_recovery_manager_helpers_and_telemetry() -> None:
    sess = VoiceSession(session_id="phase3_rec_test", mode="live")
    payload = sess._recover_invalid_tool_args("bad json")
    assert payload["status"] == "invalid_tool_arguments"
    assert payload["recovery_action"] == "clarify"
    assert sess.last_arch_telemetry["recovery_used"] is True
    assert sess.last_arch_telemetry["recovery_kind"] == "invalid_tool_request"

    msg = sess._recover_model_output(attempt=sess.recovery_manager.max_attempts)
    assert msg
    assert sess.last_arch_telemetry["recovery_kind"] == "invalid_model_output"
