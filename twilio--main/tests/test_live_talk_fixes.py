"""Regression tests for live ConversationRelay talk-through and remaining-gap fixes."""
from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

from fastapi.testclient import TestClient

from app import main as main_mod
from app.flight_engine.client import _hour_window_param, build_search_params
from app.flight_engine.guards import resolve_relative_date
from app.flight_engine.models import (
    AirportResolutionResult,
    CabinClass,
    FlightOffer,
    FlightSearchRequest,
    FlightSearchResult,
    FlightSegment,
    TripType,
)
from app.llm import VoiceSession
from app.llm_router import normalize_speech_text


def test_sms_consent_fast_path_never_hallucinates_pnr() -> None:
    session = VoiceSession(
        caller_phone="+15550009999",
        session_id="CA_TEST_T9_NO_PNR",
        mode="live",
    )
    req = FlightSearchRequest(
        origin="DEL",
        destination="BOM",
        departure_date="2027-02-15",
        trip_type=TripType.ONE_WAY,
        adults=1,
        cabin=CabinClass.ECONOMY,
    )
    offer = FlightOffer(
        offer_id="off_t9",
        price=5600,
        currency="INR",
        cabin_class=CabinClass.ECONOMY,
        total_duration_minutes=135,
        stops=0,
        airlines=["IndiGo"],
        flight_numbers=["6E-204"],
        origin_airport="DEL",
        destination_airport="BOM",
        departure_time="2027-02-15 09:00",
        arrival_time="2027-02-15 11:15",
        segments=[
            FlightSegment(
                airline="IndiGo",
                flight_number="6E-204",
                departure_airport="DEL",
                arrival_airport="BOM",
                departure_time="2027-02-15 09:00",
                arrival_time="2027-02-15 11:15",
                duration_minutes=135,
            )
        ],
    )
    user_sess = session.engine.sessions.get_or_create(session.session_id)
    user_sess.last_search_result = FlightSearchResult(
        request=req,
        resolved_origin=AirportResolutionResult(status="resolved", query="DEL", codes=["DEL"]),
        resolved_destination=AirportResolutionResult(status="resolved", query="BOM", codes=["BOM"]),
        offers=[offer],
        currency="INR",
        source="mock_test",
    )
    reply = session._try_fast_path("Yes, please send the details by SMS", "en")
    assert reply is not None
    low = reply.lower()
    assert "no ticket" in low
    assert "123456789" not in reply


def test_sms_decline_fast_path_is_concise_and_honest() -> None:
    session = VoiceSession(session_id="CA_TEST_T9_DECLINE", mode="live")
    reply = session._try_fast_path("No, skip the SMS", "en")
    assert reply is not None
    assert "pnr" not in reply.lower()


def test_normalize_speech_strips_markdown_links_urls_and_headers() -> None:
    raw = "### Flight Summary\n- [Book here](https://example.com/offer) or visit https://evil.test/x"
    cleaned = normalize_speech_text(raw)
    assert "https://" not in cleaned
    assert "evil.test" not in cleaned
    assert "###" not in cleaned
    assert "Book here" in cleaned


def test_hour_window_param_includes_end_hour_and_both_airline_filters() -> None:
    assert _hour_window_param("09:00", "11:30", None, None) == "9,12"
    assert _hour_window_param(None, None, "14:00", "18:05") == "0,23,14,19"

    req = FlightSearchRequest(
        origin="DEL",
        destination="BOM",
        departure_date="2027-02-15",
        trip_type=TripType.ONE_WAY,
        adults=1,
        cabin=CabinClass.ECONOMY,
        preferred_airlines=["6E"],
        excluded_airlines=["AI"],
    )
    params, _ = build_search_params(req, departure_ids=["DEL"], arrival_ids=["BOM"])
    assert params.get("include_airlines") == "6E"
    assert params.get("exclude_airlines") == "AI"


def test_resolve_relative_date_today_uses_local_timezone() -> None:
    expected = datetime.now(ZoneInfo("Asia/Kolkata")).date()
    assert resolve_relative_date("today") == expected


def test_send_sms_rejects_unissued_external_handoff_url(monkeypatch) -> None:
    monkeypatch.delenv("ADMIN_API_TOKEN", raising=False)
    main_mod.rate_limiter.reset()
    client = TestClient(main_mod.app)
    resp = client.post(
        "/api/flights/send-sms",
        json={
            "phone": "+15550001234",
            "route": "DEL -> BOM",
            "provider_name": "IndiGo",
            "handoff_url": "https://evil.example/phish",
            "consent": True,
        },
    )
    assert resp.status_code == 400
    assert resp.json()["error_code"] == "invalid_handoff_url"

    resp_missing = client.post(
        "/api/flights/send-sms",
        json={
            "phone": "+15550001234",
            "route": "DEL -> BOM",
            "provider_name": "IndiGo",
            "handoff_url": "http://127.0.0.1:8000/book/nonexistent_id_123",
            "consent": True,
        },
    )
    assert resp_missing.status_code == 400
    assert resp_missing.json()["error_code"] == "handoff_not_found_or_expired"
