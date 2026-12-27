"""Regression & property-based tests for all 11 second-stage independent audit defects."""
from __future__ import annotations

import json
import random

import pytest

from app.flight_engine.reasoning import (
    TripMemory,
    try_solve_itinerary_json,
    try_solve_math,
    try_solve_temporal,
)


@pytest.mark.parametrize("expr,expected", [
    ("Calculate -1 / 2.", "-0.5"),
    ("Evaluate -1 / 4.", "-0.25"),
    ("Compute -3 / 8.", "-0.375"),
    ("Calculate 8 × 7.", "56"),
    ("Evaluate 72 ÷ 9.", "8"),
    ("Compute 15 − 20.", "-5"),
    ("Calculate -0.25 × 2.", "-0.5"),
    ("Evaluate 100 ⋅ 3.", "300"),
])
def test_signed_decimals_and_unicode_operators(expr: str, expected: str) -> None:
    ans = try_solve_math(expr)
    assert ans is not None and f"The answer is {expected}." == ans


def test_math_error_domain_distinction() -> None:
    assert "division by zero" in (try_solve_math("Calculate 5 / 0.") or "").lower()
    assert "domain" in (try_solve_math("Calculate (-1)^0.5.") or "").lower()
    assert "domain" in (try_solve_math("Evaluate (-4)^0.25.") or "").lower()
    assert "overflow" in (try_solve_math("Calculate 99999^101.") or "").lower()


def test_property_random_negative_ratios() -> None:
    rng = random.Random(42)
    for _ in range(40):
        num = rng.randint(1, 9)
        den = rng.randint(num + 1, 16)
        ans = try_solve_math(f"Calculate -{num} / {den}.")
        assert ans is not None
        assert "The answer is -" in ans, f"Missing minus sign for -{num}/{den}: {ans}"


def test_invalid_dates_and_utc_offsets_never_raise() -> None:
    r_date = try_solve_temporal("What day of the week is 2027-02-29?")
    assert r_date is not None and "not a valid calendar date" in r_date.lower()

    r_between = try_solve_temporal("How many days are between 2027-02-29 and 2027-03-05?")
    assert r_between is not None and "not a valid calendar date" in r_between.lower()

    r_tz_hi = try_solve_temporal("Flight departs UTC+25:00 on 2027-03-01 10:00 for 2h 0m to UTC+00:00.")
    assert r_tz_hi is not None and "invalid utc offset" in r_tz_hi.lower()

    r_tz_min = try_solve_temporal("Flight departs UTC+05:75 on 2027-03-01 10:00 for 2h 0m to UTC+00:00.")
    assert r_tz_min is not None and "invalid utc offset" in r_tz_min.lower()


def test_spaced_json_coercion_and_dynamic_rule_priority() -> None:
    spaced = (
        "Budget cap is INR 30000.\n"
        "Rule 1: Choose the fastest option with NO airport change, price <= budget, stops <= 1.\n"
        "Rule 2: Else fastest under 660 minutes.\n"
        "Options:\n"
        "[\n"
        '  { "code": "SLOW-CHEAP", "price": "10,000", "stops": 0, "airport_change": false, "duration_min": 500 },\n'
        '  { "code": "FAST-PRICIER", "price": "25000", "stops": 0, "airport_change": false, "duration_min": 200 }\n'
        "]"
    )
    ans = try_solve_itinerary_json(spaced)
    assert ans is not None and ans.startswith("FAST-PRICIER wins under Rule 1")

    malformed = 'Budget cap is INR 30000. Options: [{"id": "BAD", "price_inr": "not-a-number", "bag_kg": 20, "stops": 0}]'
    ans_bad = try_solve_itinerary_json(malformed)
    assert ans_bad is not None and "no valid itinerary candidates" in ans_bad.lower()


def test_trip_memory_informational_guard_stops_and_independent_dates() -> None:
    m = TripMemory()
    m.update_from_user_text("Remember: DEL to BOM, 2027-02-15, economy class, nonstop only.")
    for q in (
        "What is business class?",
        "Explain premium economy.",
        "Define first class.",
        "What is the difference between economy and business class?",
    ):
        m.update_from_user_text(q)
    assert m.cabin_class == "economy"

    m.update_from_user_text("Actually, one stop is fine now.")
    assert m.max_stops == 1
    m.update_from_user_text("Two stops are fine.")
    assert m.max_stops == 2
    m.update_from_user_text("Any number of stops is okay now.")
    assert m.max_stops is None

    m.update_from_user_text("Change return date to 2027-02-20.")
    assert m.departure_date == "2027-02-15"
    assert m.return_date == "2027-02-20"

    m.update_from_user_text("Change departure date to 2027-02-18.")
    assert m.departure_date == "2027-02-18"
    assert m.return_date == "2027-02-20"
