"""Targeted tests for Final Voice Experience Polish, SMS-first, and production rate limits."""

from __future__ import annotations

from datetime import date, timedelta

from fastapi.testclient import TestClient

import app.main as main_mod
from app.flight_engine.guards import format_deterministic_search_reply
from app.flight_engine.models import (
    AirportResolutionResult,
    CabinClass,
    FlightOffer,
    FlightSearchRequest,
    FlightSearchResult,
    PriceBasis,
    TripType,
)
from app.llm_router import normalize_speech_text
from app.sms import reset_sms_dedup, send_options_sms, sms_log


def _sample_result(price: float = 5700.0) -> FlightSearchResult:
    dep = date.today() + timedelta(days=20)
    req = FlightSearchRequest(
        origin="DEL",
        destination="BOM",
        departure_date=dep,
        trip_type=TripType.ONE_WAY,
        adults=1,
        cabin_class=CabinClass.ECONOMY,
        currency="INR",
    )
    offer = FlightOffer(
        offer_id="off_1",
        airline="IndiGo",
        flight_numbers=["6E 201"],
        origin_airport="DEL",
        destination_airport="BOM",
        departure_time=f"{dep.isoformat()} 08:00",
        arrival_time=f"{dep.isoformat()} 10:15",
        total_duration_minutes=135,
        stops=0,
        price=price,
        currency="INR",
        cabin_class=CabinClass.ECONOMY,
        price_basis=PriceBasis.TOTAL_ITINERARY,
        passenger_count=1,
    )
    offer2 = FlightOffer(
        offer_id="off_2",
        airline="Akasa Air",
        flight_numbers=["QP 112"],
        origin_airport="DEL",
        destination_airport="BOM",
        departure_time=f"{dep.isoformat()} 21:30",
        arrival_time=f"{dep.isoformat()} 23:45",
        total_duration_minutes=135,
        stops=0,
        price=price + 1.0,
        currency="INR",
        cabin_class=CabinClass.ECONOMY,
        price_basis=PriceBasis.TOTAL_ITINERARY,
        passenger_count=1,
    )
    return FlightSearchResult(
        request=req,
        resolved_origin=AirportResolutionResult(status="resolved", query="DEL", codes=["DEL"], city="Delhi"),
        resolved_destination=AirportResolutionResult(status="resolved", query="BOM", codes=["BOM"], city="Mumbai"),
        offers=[offer, offer2],
        cheapest=offer,
        fastest=offer,
        best_overall=offer,
    )


def test_currency_pronunciation_5700_and_5701_preserves_offer_price():
    res = _sample_result(5700.0)
    # Speech normalization must convert exact spoken values
    assert "five thousand seven hundred rupees" in normalize_speech_text("INR 5,700").lower()
    assert "five thousand seven hundred rupees" in normalize_speech_text("₹5,700").lower()
    assert "five thousand seven hundred and one rupees" in normalize_speech_text("INR 5,701").lower()
    assert "five thousand seven hundred and one rupees" in normalize_speech_text("₹5,701").lower()
    # Underlying numeric fares remain untouched
    assert res.offers[0].price == 5700.0
    assert res.offers[1].price == 5701.0


def test_other_currencies_and_durations_pronunciation():
    assert "two hundred and fifty dollars" in normalize_speech_text("USD 250").lower()
    assert "one hundred and eighty euros" in normalize_speech_text("EUR 180").lower()
    spoken_dur = normalize_speech_text("2h 15m")
    assert "2 hours" in spoken_dur and "15 minutes" in spoken_dur


def test_voice_search_reply_is_concise_sms_first_and_url_free():
    res = _sample_result(5700.0)
    reply = format_deterministic_search_reply(res, lang="en", voice=True)
    assert "Top option:" in reply
    assert "6E 201" in reply
    assert "SMS" in reply
    assert "QP 112" not in reply  # Only top recommendation read aloud in voice mode
    assert "http://" not in reply
    assert "https://" not in reply
    assert "/book/" not in reply
    # Chat mode remains unchanged and includes multiple options
    chat_reply = format_deterministic_search_reply(res, lang="en", voice=False)
    assert "6E 201" in chat_reply and "QP 112" in chat_reply


def test_trip_type_clarify_regex_catches_one_way_vs_round_trip():
    from app.llm import _TRIP_TYPE_CLARIFY_RE

    assert _TRIP_TYPE_CLARIFY_RE.search("Is this a one-way trip or a round-trip?")
    assert _TRIP_TYPE_CLARIFY_RE.search("Would you like a round trip or one way?")
    assert not _TRIP_TYPE_CLARIFY_RE.search("What date would you like to travel?")


def test_u03_false_refusal_and_book_intent_regexes():
    from app.llm import _BOOK_TRIP_INTENT_RE, _FALSE_REFUSAL_RE

    assert _BOOK_TRIP_INTENT_RE.search("Book a round trip from Pune to Hyderabad departing 2027-02-05 and returning 2027-02-12")
    assert _FALSE_REFUSAL_RE.search("I can't assist with flights for dates in the future.")
    assert _FALSE_REFUSAL_RE.search("I'm unable to book tickets directly for you.")
    assert not _FALSE_REFUSAL_RE.search("Sure, searching round-trip flights for you now.")


def test_missing_core_field_guard_prevents_premature_origin_guess():
    from app.llm import _MISSING_CORE_FIELD_RE

    assert _MISSING_CORE_FIELD_RE.search("Could you please confirm your departure city or airport?")
    assert _MISSING_CORE_FIELD_RE.search("Please let me know your origin city or airport.")
    assert not _MISSING_CORE_FIELD_RE.search("Would you like a one-way flight or a round-trip?")


def test_sms_deduplication_suppresses_immediate_duplicate(monkeypatch):
    monkeypatch.delenv("TWILIO_ACCOUNT_SID", raising=False)
    monkeypatch.delenv("TWILIO_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("TWILIO_PHONE_NUMBER", raising=False)
    reset_sms_dedup()
    before_len = len(sms_log)
    opts = [{
        "airline": "IndiGo",
        "flight_id": "6E 201",
        "origin_airport": "DEL",
        "dest_airport": "BOM",
        "departure_time": "08:00",
        "arrival_time": "10:15",
        "stops": 0,
        "price": 5700,
    }]
    r1 = send_options_sms("+15550009999", opts)
    assert r1["sent"] is True
    assert len(sms_log) == before_len + 1

    r2 = send_options_sms("+15550009999", opts)
    assert r2["sent"] is False
    assert r2.get("duplicate") is True
    assert r2.get("mode") == "deduplicated"
    assert len(sms_log) == before_len + 1  # No duplicate appended

    # Resetting dedup allows a fresh send
    reset_sms_dedup()
    r3 = send_options_sms("+15550009999", opts)
    assert r3["sent"] is True


def test_production_sms_rate_limit_enforced(monkeypatch):
    monkeypatch.delenv("ADMIN_API_TOKEN", raising=False)
    monkeypatch.delenv("TWILIO_ACCOUNT_SID", raising=False)
    monkeypatch.delenv("TWILIO_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("TWILIO_PHONE_NUMBER", raising=False)
    main_mod.rate_limiter.reset()
    reset_sms_dedup()
    client = TestClient(main_mod.app)
    from app.flight_engine.models import BookingOption, BookingRequestSpec
    spec = BookingRequestSpec(url="https://partner.example/book", method="GET")
    rec = main_mod.handoff_store.create(
        owner_session_id="test_sms_rl",
        option=BookingOption(book_with="IndiGo", is_airline=True, price=5600, currency="INR", booking_request=spec),
        request_spec=spec,
        route_label="DEL -> BOM",
    )
    handoff_url = f"http://localhost:8000/book/{rec.handoff_id}"
    statuses = []
    for i in range(6):
        resp = client.post(
            "/api/flights/send-sms",
            json={
                "phone": "+15550008888",
                "route": f"DEL -> BOM #{i}",
                "provider_name": "IndiGo",
                "handoff_url": handoff_url,
                "consent": True,
            },
        )
        statuses.append(resp.status_code)
    assert statuses[-1] == 429, f"Expected 429 on 6th SMS request, got {statuses}"
    assert all(s != 429 for s in statuses[:5]), f"Unexpected early 429: {statuses}"
    main_mod.rate_limiter.reset()
