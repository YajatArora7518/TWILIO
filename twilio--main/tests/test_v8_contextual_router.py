"""Comprehensive regression tests for Phase 1 stateful contextual intent routing,
relative date resolution, option recall, max-budget enforcement, and SMS consent replies.
"""

from __future__ import annotations

from datetime import date

import pytest

from app.flight_engine.guards import resolve_relative_date
from app.flight_engine.models import (
    AirportResolutionResult,
    CabinClass,
    FlightOffer,
    FlightSearchRequest,
    FlightSearchResult,
    PriceBasis,
    TripType,
)
from app.llm_router import (
    INTENTS_WITHOUT_TOOLS,
    classify_turn_intent,
    detect_pending_clarification,
    try_fast_followup_reply,
)


@pytest.mark.parametrize(
    ("assistant_q", "caller_reply", "expected_slot", "expected_not_no_tool"),
    [
        ("One-way or round trip?", "One way, please.", "trip_type", True),
        ("Would you like a one-way flight or a round-trip?", "Ek tarfa.", "trip_type", True),
        ("Which departure date would you prefer?", "Tomorrow", "departure_date", True),
        ("What return date would you like?", "2027-02-15", "return_date", True),
        ("Which departure city are you flying from?", "Delhi", "origin", True),
        ("Which city in Thailand would you like to fly to?", "Bangkok", "destination", True),
        ("How many passengers are traveling?", "2 adults", "passengers", True),
        ("Which cabin class do you prefer?", "Business class", "cabin", True),
        ("What is your maximum budget?", "Under 6000", "budget", True),
        ("Are nonstop flights preferred or are stops okay?", "Nonstop only", "stops", True),
        ("What time of day works best for departure?", "Morning", "time", True),
        ("Which flight option would you like to select?", "Option 2", "selection", True),
        ("Would you like the full details and booking link by SMS?", "Yes, send it", "sms_consent", True),
        ("Would you like me to text the details by SMS?", "Haan bhej do", "sms_consent", True),
        ("Would you like the details by SMS?", "No thanks", "sms_consent", True),
    ],
)
def test_stateful_clarification_routing_keeps_tools_enabled(
    assistant_q: str,
    caller_reply: str,
    expected_slot: str,
    expected_not_no_tool: bool,
) -> None:
    slot = detect_pending_clarification(assistant_q)
    assert slot == expected_slot
    intent = classify_turn_intent(caller_reply, last_assistant_text=assistant_q, pending_slot=slot)
    assert intent != "GENERAL_CONVERSATION", f"Misrouted {caller_reply!r} after {assistant_q!r}"
    if expected_not_no_tool:
        assert intent not in INTENTS_WITHOUT_TOOLS


def test_greetings_and_aviation_qa_stay_tool_free() -> None:
    assert classify_turn_intent("Hello") == "GENERAL_CONVERSATION"
    assert classify_turn_intent("Hi there!") == "GENERAL_CONVERSATION"
    assert classify_turn_intent("What is a layover?") == "FLIGHT_KNOWLEDGE"
    assert classify_turn_intent("What does PNR stand for?", last_assistant_text="One-way or round trip?") == "FLIGHT_KNOWLEDGE"
    assert classify_turn_intent("Goodbye, thanks!") == "GOODBYE"
    assert classify_turn_intent("Cancel") == "CANCEL"


def test_hinglish_flight_search_routing() -> None:
    assert classify_turn_intent("Dilli se Mumbai kal flight chahiye") not in INTENTS_WITHOUT_TOOLS
    assert classify_turn_intent("Mujhe sasti flight dikhao", has_active_results=True) not in INTENTS_WITHOUT_TOOLS


def test_relative_date_resolution_transitions_and_leap_year() -> None:
    # Standard day math
    assert resolve_relative_date("today", date(2026, 12, 26)) == date(2026, 12, 26)
    assert resolve_relative_date("tomorrow", date(2026, 12, 26)) == date(2026, 12, 27)
    assert resolve_relative_date("kal", date(2026, 12, 26)) == date(2026, 12, 27)
    assert resolve_relative_date("day after tomorrow", date(2026, 12, 26)) == date(2026, 12, 28)
    assert resolve_relative_date("parso", date(2026, 12, 26)) == date(2026, 12, 28)
    # Year transition (2026-12-31 + 1 -> 2027-01-01)
    assert resolve_relative_date("tomorrow", date(2026, 12, 31)) == date(2027, 1, 1)
    # Month transition into leap day (2028-02-28 + 1 -> 2028-02-29)
    assert resolve_relative_date("tomorrow", date(2028, 2, 28)) == date(2028, 2, 29)
    # Next Friday from Saturday 2026-12-26 -> Friday 2027-01-01
    assert resolve_relative_date("next Friday", date(2026, 12, 26)) == date(2027, 1, 1)
    # Next Friday when today IS Friday -> next week (+7 days)
    assert resolve_relative_date("next Friday", date(2027, 1, 1)) == date(2027, 1, 8)


def test_option_recall_and_max_budget_enforcement() -> None:
    req = FlightSearchRequest(
        origin="DEL",
        destination="BOM",
        departure_date=date(2027, 1, 20),
        trip_type=TripType.ONE_WAY,
        adults=1,
        cabin_class=CabinClass.ECONOMY,
        max_budget=5000.0,
        currency="INR",
    )
    cheap = FlightOffer(
        offer_id="o1", airline="Akasa Air", flight_numbers=["QP 112"],
        origin_airport="DEL", destination_airport="BOM",
        departure_time="2027-01-20 06:00", arrival_time="2027-01-20 08:15",
        total_duration_minutes=135, stops=0, price=4800.0, currency="INR",
        cabin_class=CabinClass.ECONOMY, price_basis=PriceBasis.TOTAL_ITINERARY, passenger_count=1,
    )
    over = FlightOffer(
        offer_id="o2", airline="Vistara", flight_numbers=["UK 999"],
        origin_airport="DEL", destination_airport="BOM",
        departure_time="2027-01-20 09:00", arrival_time="2027-01-20 11:00",
        total_duration_minutes=120, stops=0, price=9500.0, currency="INR",
        cabin_class=CabinClass.ECONOMY, price_basis=PriceBasis.TOTAL_ITINERARY, passenger_count=1,
    )
    res = FlightSearchResult(
        request=req,
        resolved_origin=AirportResolutionResult(status="resolved", query="DEL", codes=["DEL"], city="Delhi"),
        resolved_destination=AirportResolutionResult(status="resolved", query="BOM", codes=["BOM"], city="Mumbai"),
        offers=[cheap, over],
        cheapest=cheap,
        fastest=over,  # Over budget! Must NOT be recommended by fast follow-up
        best_overall=cheap,
    )
    assert "QP 112" in (try_fast_followup_reply("option 1", res, lang="en") or "")
    # Out-of-range option must honestly say only 1 valid matching option exists (never leak over-budget o2)
    oob = try_fast_followup_reply("option 2", res, lang="en") or ""
    assert "Only 1 matching" in oob and "UK 999" not in oob
    # Over-budget fastest offer must NOT be surfaced by fast follow-up
    assert try_fast_followup_reply("fastest", res, lang="en") is None
