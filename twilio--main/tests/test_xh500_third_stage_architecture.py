"""Comprehensive tests for the validated, typed, transactional reasoning refactor."""
from __future__ import annotations

from decimal import Decimal

from app.flight_engine.reasoning import (
    TripMemory,
    try_solve_itinerary_json,
    try_solve_math,
    try_solve_temporal,
)


def test_signed_percentages_and_no_partial_prose_matching() -> None:
    assert try_solve_math("Calculate -100 increased by 20% then decreased by 10%.") == "The result is -108."
    assert try_solve_math("Compute 2.5% of 640 - 7.5% of 320.") == "The answer is -8."
    # Partial arithmetic inside prose MUST NOT be falsely extracted
    assert try_solve_math("I think 2027-02-15 and maybe 500 + 200 is a guess, not a math prompt.") is None


def test_date_overflow_and_invalid_ranges_safe() -> None:
    ans = try_solve_temporal("Today is 9999-12-30. What exact date is 5 days later?")
    assert ans is not None and "calendar range" in ans.lower()
    ans2 = try_solve_temporal("Today is 2027-01-01. What date is 9999999 days later?")
    assert ans2 is not None and "calendar range" in ans2.lower()


def test_negative_fractional_nonfinite_and_malformed_candidates_rejected() -> None:
    bad_json = (
        'Budget cap is INR 30000. Options: ['
        '{"id": "NEG", "price": -500, "stops": 0, "airport_change": false}, '
        '{"id": "FRAC", "price": 5000, "stops": 1.5, "airport_change": false}, '
        '{"id": "NAN", "price": "NaN", "stops": 0, "airport_change": false}, '
        '{"id": "INF", "price": "Infinity", "stops": 0, "airport_change": false}, '
        '{"id": "NEGBAG", "price": 5000, "stops": 0, "bag_kg": -5}'
        ']'
    )
    ans = try_solve_itinerary_json(bad_json)
    assert ans is not None and "no valid itinerary candidates" in ans.lower()


def test_currency_mismatch_refuses_raw_comparison() -> None:
    mixed = (
        'Budget is 30000. Rule 1: cheapest no airport change. Options: ['
        '{"id": "A", "price": 500, "currency": "USD", "stops": 0, "airport_change": false, "duration_min": 300}, '
        '{"id": "B", "price": 12000, "currency": "INR", "stops": 0, "airport_change": false, "duration_min": 280}'
        ']'
    )
    ans = try_solve_itinerary_json(mixed)
    assert ans is not None and "multiple currencies" in ans.lower() and "INR" in ans and "USD" in ans


def test_missing_mandatory_fields_never_default_favorably() -> None:
    missing_ap = (
        'Budget is INR 30000. Rule 1: cheapest with NO airport change, stops <= 1. '
        'Rule 2: fastest under 660 minutes. Options: ['
        '{"id": "NO-AP-FIELD", "price": 10000, "stops": 0, "duration_min": 700}'
        ']'
    )
    ans = try_solve_itinerary_json(missing_ap)
    assert ans is not None and "NO VALID ITINERARY" in ans


def test_fallback_rule_honors_its_own_explicit_constraints() -> None:
    fb = (
        'Budget cap is INR 20000. '
        'Rule 1: cheapest with NO airport change, price <= budget, stops <= 0. '
        'Rule 2: fastest strictly under 600 minutes with price <= budget. '
        'Rule 3: NO VALID ITINERARY. Options: ['
        '{"id": "OVERBUD", "price": 25000, "stops": 0, "airport_change": true, "duration_min": 300}, '
        '{"id": "VALID-FB", "price": 18000, "stops": 1, "airport_change": true, "duration_min": 500}'
        ']'
    )
    ans = try_solve_itinerary_json(fb)
    assert ans is not None and ans.startswith("VALID-FB wins under Rule 2")


def test_trip_memory_transactional_validation_negation_and_decimal_budget() -> None:
    m = TripMemory()
    assert m.update_from_user_text("Remember: DEL to BOM, 2027-05-10, 2 adults, economy class, nonstop only, budget INR 45500.50.")
    assert m.max_budget == Decimal("45500.50")

    # Negation must NOT mutate state
    assert m.update_from_user_text("Don't change my cabin to business class.") is False
    assert m.cabin_class == "economy"

    # Invalid return_date < departure_date must roll back atomically (nothing changed!)
    assert m.update_from_user_text("Change return date to 2027-05-01 and passengers to 4 adults.") is False
    assert m.return_date is None
    assert m.adults == 2

    # Valid return date + negative budget rollback
    assert m.update_from_user_text("Change return date to 2027-05-18.") is True
    assert m.return_date == "2027-05-18"
    assert m.update_from_user_text("Set budget to -5000.") is False
    assert m.max_budget == Decimal("45500.50")

    # Clear budget
    assert m.update_from_user_text("Clear the budget limit.") is True
    assert m.max_budget is None
