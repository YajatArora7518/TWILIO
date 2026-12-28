"""Regression tests for SkyLine domain specialization, contextual dates, and URL grounding."""
from __future__ import annotations

from datetime import date

from app.domain_policy import DomainPolicyEngine, ground_booking_urls
from app.flight_engine.guards import resolve_relative_date


def test_contextual_dates_9jan_and_tom() -> None:
    ref = date(2026, 12, 28)
    assert resolve_relative_date("9jan nonstop", ref) == date(2027, 1, 9)
    assert resolve_relative_date("9 jan", ref) == date(2027, 1, 9)
    assert resolve_relative_date("jan 9", ref) == date(2027, 1, 9)
    assert resolve_relative_date("tom morning", ref) == date(2026, 12, 29)
    assert resolve_relative_date("next fri", ref) == date(2027, 1, 1)


def test_context_aware_domain_policy_mixed_words() -> None:
    eng = DomainPolicyEngine()
    # Same words, opposite context!
    assert eng.classify("What is cricket?") == "OUT_OF_SCOPE"
    assert eng.classify("Can I carry a cricket bat on a flight?") == "AIR_TRAVEL_GUIDANCE"
    assert eng.classify("Find flights to Mumbai for a cricket match.") == "FLIGHT_SEARCH"
    assert eng.classify("Write Python code.") == "OUT_OF_SCOPE"
    assert eng.classify("Can I carry my programming laptop on a flight?") == "AIR_TRAVEL_GUIDANCE"
    assert eng.classify("Who is the prime minister?") == "OUT_OF_SCOPE"
    assert eng.classify("Transfer me to a human agent") == "HUMAN_SUPPORT_REQUEST"
    assert "don't have a live human-agent transfer" in eng.human_support_message().lower()

    # Contextual short replies stay IN SCOPE during active trip
    assert eng.classify("9jan nonstop", has_pending_clarification=True) in ("FLIGHT_SEARCH", "CONTEXTUAL_CLARIFICATION", "TRIP_PREFERENCE_UPDATE")
    assert eng.classify("under 5k", has_active_trip=True) == "TRIP_PREFERENCE_UPDATE"
    assert eng.classify("actually 3 adults", has_active_trip=True) == "TRIP_PREFERENCE_UPDATE"
    assert eng.classify("the second one", has_active_results=True) == "FLIGHT_SELECTION"


def test_booking_url_grounding_blocks_fabricated_indigo_link() -> None:
    hallucinated = "Book here: https://www.indigo.com/flights/6E521?origin=JAI&destination=DEL&date=2027-01-09"
    cleaned, stripped = ground_booking_urls(hallucinated, verified_urls=[])
    assert "indigo.com" not in cleaned
    assert len(stripped) == 1

    verified = "https://www.google.com/travel/flights?q=JAI+DEL"
    cleaned2, stripped2 = ground_booking_urls(f"Fallback: {verified}", verified_urls=[verified])
    assert verified in cleaned2
    assert stripped2 == []
