"""Regression tests for all defects uncovered by the 22f1d0d extreme stress test."""
from __future__ import annotations

from app.flight_engine.airports import AirportIndex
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
from app.llm_router import is_unsupported_language, language_instruction


def test_airport_index_resolves_compound_city_iata_and_hub_names() -> None:
    idx = AirportIndex()
    for query, expected in [
        ("New York JFK", "JFK"),
        ("Paris CDG", "CDG"),
        ("Tokyo Haneda", "HND"),
        ("Seoul Incheon", "ICN"),
        ("London Heathrow", "LHR"),
        ("London (LHR)", "LHR"),
        ("Tokyo (HND)", "HND"),
    ]:
        res = idx.resolve(query)
        assert res.status == "resolved", f"{query} failed: {res}"
        assert expected in res.codes, f"{query} resolved to {res.codes}, expected {expected}"


def test_english_only_language_policy_redirects_hinglish_and_keeps_english() -> None:
    assert "English" in language_instruction("hinglish")
    assert "Hinglish" not in language_instruction("hinglish")
    assert is_unsupported_language("Bhai Delhi se Mumbai ki flight dikha") is True
    assert is_unsupported_language("Sabse sasti flight kaunsi hai?") is True
    assert is_unsupported_language("Find Air France flights from Paris CDG to Nice") is False
    assert is_unsupported_language("Search flights from Delhi to Mumbai on 2027-02-15") is False


def test_invalid_negative_and_zero_passenger_counts_rejected() -> None:
    sess = VoiceSession(session_id="bad_pax_test", mode="live")
    r_neg = sess._try_fast_path("Find a flight for -2 adults from DEL to BOM", "en")
    assert r_neg is not None and "at least 1 adult" in r_neg.lower()
    r_zero = sess._try_fast_path("Search for 0 adults from DEL to BOM", "en")
    assert r_zero is not None and "at least 1 adult" in r_zero.lower()


def test_group_budget_math_4_times_12500_vs_45000() -> None:
    sess = VoiceSession(session_id="math_4x_test", mode="live")
    req = FlightSearchRequest(
        origin="DEL",
        destination="GOI",
        departure_date="2027-02-20",
        trip_type=TripType.ONE_WAY,
        adults=1,
        cabin=CabinClass.ECONOMY,
    )
    offer = FlightOffer(
        offer_id="goi_12500",
        price=12500,
        currency="INR",
        cabin_class=CabinClass.ECONOMY,
        total_duration_minutes=155,
        stops=0,
        airlines=["IndiGo"],
        flight_numbers=["6E-639"],
        origin_airport="DEL",
        destination_airport="GOI",
        departure_time="2027-02-20 08:20",
        arrival_time="2027-02-20 10:55",
        segments=[
            FlightSegment(
                airline="IndiGo",
                flight_number="6E-639",
                departure_airport="DEL",
                arrival_airport="GOI",
                departure_time="2027-02-20 08:20",
                arrival_time="2027-02-20 10:55",
                duration_minutes=155,
            )
        ],
    )
    us = sess.engine.sessions.get_or_create(sess.session_id)
    us.last_search_result = FlightSearchResult(
        request=req,
        resolved_origin=AirportResolutionResult(status="resolved", query="DEL", codes=["DEL"]),
        resolved_destination=AirportResolutionResult(status="resolved", query="GOI", codes=["GOI"]),
        offers=[offer],
        cheapest=offer,
        currency="INR",
        source="mock_test",
    )
    reply = sess._try_fast_path("We are four people. My total budget is 45,000 rupees. Does this fit?", "en")
    assert reply is not None
    assert "50,000" in reply
    assert "5,000" in reply
    assert "does not fit" in reply.lower()


def test_deterministic_leap_year_negative_connection_and_open_jaw_guards() -> None:
    sess = VoiceSession(session_id="r2_guards", mode="live")
    r_leap = sess._try_fast_path("Is 2028-02-29 a valid calendar date for flying?", "en")
    assert r_leap is not None and r_leap.startswith("Yes, 2028-02-29 is a valid")
    r_conn = sess._try_fast_path("Flight A lands at 14:20. Flight B departs at 13:55 same day same airport. Can I connect?", "en")
    assert r_conn is not None and "cannot make that connection" in r_conn.lower()
    r_oj = sess._try_fast_path("Book a round trip returning from Bangkok when I fly Mumbai to Singapore.", "en")
    assert r_oj is not None and "open-jaw" in r_oj.lower() and "multi-city" in r_oj.lower()
