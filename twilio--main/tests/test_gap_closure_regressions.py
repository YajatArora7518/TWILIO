"""Regression tests for A-to-Z application gap closure repairs."""

from __future__ import annotations

from datetime import datetime, timezone
from fastapi.testclient import TestClient

import app.main as main_mod
from app.flight_engine.airports import get_airport_index
from app.flight_engine.booking import parse_booking_options_response
from app.flight_engine.client import _InflightCoalescer
from app.flight_engine.models import (
    BookingOption,
    BookingRequestSpec,
    FlightOffer,
    FlightSearchRequest,
    FlightSearchResult,
    FlightSegment,
    TripType,
)
from app.flight_engine.ranking import _airline_excluded, _airline_matches
from app.flight_engine.security import is_safe_http_url
from app.flight_engine.session import UserFlightSession
from app.llm import VoiceSession
from app.llm_router import VoiceStreamBuffer, _DATE_CUE_RE
from app.reasoning import try_reasoning_reply


def _make_offer(offer_id: str, airline: str, flight_number: str, price: float = 5000.0) -> FlightOffer:
    seg = FlightSegment(
        airline=airline,
        airline_code=flight_number.split()[0],
        flight_number=flight_number,
        departure_airport="DEL",
        arrival_airport="BOM",
        departure_time="2026-12-31 09:00",
        arrival_time="2026-12-31 11:15",
        duration_minutes=135,
    )
    return FlightOffer(
        offer_id=offer_id,
        airline=airline,
        flight_numbers=[flight_number],
        origin_airport="DEL",
        destination_airport="BOM",
        departure_time="2026-12-31 09:00",
        arrival_time="2026-12-31 11:15",
        total_duration_minutes=135,
        stops=0,
        price=price,
        currency="INR",
        cabin_class="economy",
        segments=[seg],
    )


def test_verified_urls_preserved_and_unverified_stripped() -> None:
    sess = VoiceSession(session_id="gap_url_test", mode="live")
    sess._verified_urls.add("https://www.goindigo.in/book?ref=ok")
    out = sess._finalize_reply(
        "Verified: https://www.goindigo.in/book?ref=ok Fake: https://evil.example/phish"
    )
    assert "https://www.goindigo.in/book?ref=ok" in out
    assert "evil.example" not in out
    sess._clear_flight_state()
    assert sess._verified_urls == set()


def test_sms_consent_fast_path_never_claims_queued() -> None:
    sess = VoiceSession(session_id="gap_sms_honest", mode="live")
    user_sess = sess.engine.sessions.get_or_create(sess.session_id)
    offer = _make_offer("o1", "IndiGo", "6E 201")
    idx = get_airport_index()
    user_sess.last_search_result = FlightSearchResult(
        request=FlightSearchRequest(
            origin="DEL",
            destination="BOM",
            departure_date="2027-01-15",
            trip_type=TripType.ONE_WAY,
        ),
        resolved_origin=idx.resolve("DEL"),
        resolved_destination=idx.resolve("BOM"),
        offers=[offer],
        unfiltered_offers=[offer],
    )
    reply = sess._try_fast_path("yes please send the link by sms", "en")
    assert reply is not None
    assert "queued" not in reply.lower()
    assert "haven't sent" in reply.lower()


def test_inflight_coalescer_results_are_bounded() -> None:
    c = _InflightCoalescer(max_results=16)
    for i in range(40):
        key = f"k-{i}"
        is_owner, _ = c.acquire(key)
        assert is_owner is True
        c.finish(key, result={"i": i})
    assert len(c._results) <= 16
    assert c.get_result("k-0") == (None, None)
    assert c.get_result("k-39")[0] == {"i": 39}


def test_airport_goa_vs_genoa_and_no_nickname_hijack() -> None:
    idx = get_airport_index()
    assert idx.resolve("GOA").codes == ["GOA"]
    assert idx.resolve("Goa").codes == ["GOI", "GOX"]
    assert idx.resolve("goa").codes == ["GOI", "GOX"]
    assert idx.resolve("Paris Heathrow").codes != ["LHR"]
    assert idx.resolve("London Narita").codes != ["NRT"]


def test_is_safe_http_url_blocks_credentials_and_private_hosts() -> None:
    assert is_safe_http_url("https://www.google.com/travel/flights") is True
    assert is_safe_http_url("https://trusted.com@evil.com/book") is False
    assert is_safe_http_url("http://127.0.0.1:8000/book/abc") is False
    assert is_safe_http_url("http://127.0.0.1:8000/book/abc", allow_local=True) is True
    assert is_safe_http_url("http://169.254.169.254/latest/meta-data/") is False
    assert is_safe_http_url("http://10.0.0.5/internal") is False
    assert is_safe_http_url("http://localhost:8000/x") is False
    assert is_safe_http_url("javascript:alert(1)") is False


def test_separate_ticket_price_not_summed_when_incomplete_or_mixed_currency() -> None:
    offer = _make_offer("o1", "IndiGo", "6E 201")
    inc_payload = {
        "selected_flights": [{"flights": [{"departure_airport": {"id": "DEL"}, "arrival_airport": {"id": "BOM"}, "flight_number": "6E 201"}]}],
        "booking_options": [
            {
                "separate_tickets": True,
                "departing": {"book_with": "A", "price": 4000, "currency": "INR"},
                "returning": {"book_with": "B", "currency": "INR"},
            }
        ],
    }
    res_inc = parse_booking_options_response(offer, inc_payload, currency="INR")
    assert res_inc.booking_options[0].price is None

    mix_payload = {
        "selected_flights": [{"flights": [{"departure_airport": {"id": "DEL"}, "arrival_airport": {"id": "BOM"}, "flight_number": "6E 201"}]}],
        "booking_options": [
            {
                "separate_tickets": True,
                "departing": {"book_with": "A", "price": 4000, "currency": "INR"},
                "returning": {"book_with": "B", "price": 80, "currency": "USD"},
            }
        ],
    }
    res_mix = parse_booking_options_response(offer, mix_payload, currency="INR")
    assert res_mix.booking_options[0].price is None


def test_airline_generic_token_does_not_match_all_airlines() -> None:
    offer = _make_offer("o1", "Air India", "AI 101")
    assert _airline_excluded(offer, ["air"]) is False
    assert _airline_matches(offer, ["Air India"]) is True
    assert _airline_matches(offer, ["AI"]) is True


def test_session_clear_trip_type_drops_return_date_and_exact_flight_number() -> None:
    sess = UserFlightSession(session_id="gap_sess")
    sess.update_criteria(
        origin="DEL",
        destination="BOM",
        departure_date="2027-01-15",
        return_date="2027-01-20",
        trip_type=TripType.ROUND_TRIP,
    )
    sess.update_criteria(clear_fields=["trip_type"])
    assert "return_date" not in sess.partial_criteria

    o12 = _make_offer("id_12", "IndiGo", "6E 12", price=4500)
    o123 = _make_offer("id_123", "IndiGo", "6E 123", price=5500)
    idx = get_airport_index()
    sess.last_search_result = FlightSearchResult(
        request=FlightSearchRequest(origin="DEL", destination="BOM", departure_date="2027-01-15"),
        resolved_origin=idx.resolve("DEL"),
        resolved_destination=idx.resolve("BOM"),
        offers=[o12, o123],
        unfiltered_offers=[o12, o123],
    )
    chosen = sess.select_offer("6E 123")
    assert chosen.offer_id == "id_123"


def test_date_cue_ignores_modal_verb_may() -> None:
    assert _DATE_CUE_RE.search("May I ask about baggage allowance?") is None
    assert _DATE_CUE_RE.search("Fly from Delhi to Mumbai on May 15") is not None


def test_voice_stream_buffer_holds_split_url_fragment() -> None:
    buf = VoiceStreamBuffer()
    first = buf.push("Visit https://exa")
    assert "https://" not in first
    second = buf.push("mple.com/book/123 now")
    assert "https://" not in second
    assert "example.com" not in (first + second + buf.flush())


def test_reasoning_duration_not_misparsed_as_budget() -> None:
    prompt = (
        "Compare flights for 1 traveler, duration at most 120 minutes, cheapest:\n"
        "A: 5000 INR, 150 min, 0 stops\n"
        "B: 6200 INR, 110 min, 0 stops"
    )
    ans = try_reasoning_reply(prompt, {})
    if ans is not None:
        assert "B" in ans


def test_send_sms_rejects_external_handoff_host() -> None:
    spec = BookingRequestSpec(url="https://partner.example/book", method="GET")
    rec = main_mod.handoff_store.create(
        owner_session_id="gap_sms_host",
        option=BookingOption(book_with="IndiGo", is_airline=True, price=5600, currency="INR", booking_request=spec),
        request_spec=spec,
        route_label="DEL -> BOM",
    )
    client = TestClient(main_mod.app)
    resp = client.post("/api/flights/send-sms", json={
        "phone": "+919876543210",
        "route": "DEL -> BOM",
        "provider_name": "IndiGo",
        "handoff_url": f"https://evil.example/book/{rec.handoff_id}",
        "consent": True,
    })
    assert resp.status_code == 400
    assert resp.json()["error_code"] == "invalid_handoff_origin"
    main_mod.rate_limiter.reset()


def test_flights_aviationstack_uses_https_only() -> None:
    from pathlib import Path
    src = Path(main_mod.__file__).resolve().parent / "flights.py"
    text = src.read_text(encoding="utf-8")
    assert "http://api.aviationstack.com" not in text
    assert "https://api.aviationstack.com" in text


def test_apply_search_guards_infers_explicit_currency() -> None:
    from app.flight_engine.guards import extract_explicit_currency

    assert extract_explicit_currency("Flights under $2,800 USD") == "USD"
    assert extract_explicit_currency("Round-trip up to €3,500") == "EUR"
    assert extract_explicit_currency("Nonstop strictly under £650 GBP") == "GBP"
    assert extract_explicit_currency("Under ₹15,000") == "INR"
    assert extract_explicit_currency("Budget up to CAD 2,200") == "CAD"
    assert extract_explicit_currency("Show fares in AUD") == "AUD"
    assert extract_explicit_currency("Find nonstop flights Delhi to Mumbai") is None

    sess = VoiceSession(session_id="gap_cur_guard", mode="live")
    guarded, err = sess._apply_search_guards(
        {"origin": "JFK", "destination": "ZRH", "departure_date": "2027-05-10", "max_budget": 3500},
        user_text="Round-trip from JFK to ZRH on May 10, 2027 up to €3,500",
        lang="en",
    )
    assert err is None
    assert guarded is not None
    assert guarded["currency"] == "EUR"
    assert guarded["max_budget"] == 3500

    # Even if LLM erroneously passes currency="INR", explicit "$2,800 USD" overrides it
    guarded_usd, err2 = sess._apply_search_guards(
        {"origin": "LAX", "destination": "ICN", "departure_date": "2027-11-04", "max_budget": 2800, "currency": "INR"},
        user_text="LAX to ICN on November 4, 2027 under $2,800 USD",
        lang="en",
    )
    assert err2 is None
    assert guarded_usd is not None
    assert guarded_usd["currency"] == "USD"


def test_same_metro_city_rejected_and_too_many_adults_blocked() -> None:
    import pytest
    from app.flight_engine.exceptions import ValidationError
    from app.flight_engine.guards import extract_explicit_adults
    from app.flight_engine.service import GlobalFlightSearchEngine

    eng = GlobalFlightSearchEngine()
    with pytest.raises(ValidationError):
        eng._resolve_route(
            FlightSearchRequest(origin="Warsaw", destination="Warsaw", departure_date="2027-05-04")
        )

    assert extract_explicit_adults("flights for 12 adults") == 12
    sess = VoiceSession(session_id="gap_pax_guard", mode="live")
    guarded, err = sess._apply_search_guards(
        {"origin": "SEA", "destination": "DEN", "departure_date": "2027-07-10"},
        user_text="Find flights from Seattle to Denver on July 10, 2027 for 12 adults.",
        lang="en",
    )
    assert guarded is None
    assert err is not None
    assert err["error_code"] == "too_many_passengers"


def test_one_way_flip_routes_to_search_not_reset() -> None:
    sess = VoiceSession(session_id="gap_ow_flip", mode="live")
    user_sess = sess.engine.sessions.get_or_create(sess.session_id)
    idx = get_airport_index()
    offer = _make_offer("ow1", "British Airways", "BA 101", price=200)
    user_sess.last_search_result = FlightSearchResult(
        request=FlightSearchRequest(
            origin="LHR",
            destination="CDG",
            departure_date="2027-06-06",
            return_date="2027-06-11",
            trip_type=TripType.ROUND_TRIP,
        ),
        resolved_origin=idx.resolve("LHR"),
        resolved_destination=idx.resolve("CDG"),
        offers=[offer],
        unfiltered_offers=[offer],
    )
    route = sess._resolve_deterministic_intent("Make it one-way instead.", "en")
    assert route == ("search_live_flights", {"trip_type": "one_way", "clear_fields": ["return_date"]})
