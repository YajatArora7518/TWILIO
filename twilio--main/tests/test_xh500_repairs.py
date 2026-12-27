"""Unit and regression tests for deterministic reasoning, TripMemory, and XH500/W1-W5 repairs."""
from __future__ import annotations

import json

from app.flight_engine.reasoning import (
    TripMemory,
    try_solve_itinerary_json,
    try_solve_math,
    try_solve_temporal,
)
from app.llm import VoiceSession
from app.llm_router import detect_user_language, is_unsupported_language


def test_safe_decimal_math_expressions_and_percentages() -> None:
    assert try_solve_math("Calculate -3 + 14 * (8 - 5).") == "The answer is 39."
    assert try_solve_math("Evaluate 7.2 / (0.3 * 4).") == "The answer is 6."
    assert try_solve_math("Compute 3^4 - 2^5.") == "The answer is 49."
    assert try_solve_math("Evaluate -2^4 + 3^2.") == "The answer is -7."
    assert try_solve_math("Calculate 2^3^2.") == "The answer is 512."
    assert try_solve_math("What is 4 ** 3 - 2 ** 4?") == "The answer is 48."
    assert try_solve_math("What is 5 / (9 - 9)?") == "Division by zero is undefined."
    assert try_solve_math("Calculate 231 decreased by 20% then increased by 25%.") == "The result is 231."
    assert try_solve_math("A number increased by 30% then decreased by 20% becomes 156. Original number?") == "The original number is 150."
    assert try_solve_math("Compute 2.5% of 640 + 7.5% of 320.") == "The answer is 40."


def test_multi_currency_and_sequential_discount_math() -> None:
    ans = try_solve_math(
        "Ticket base is INR 20,000. Apply a 10% discount, THEN a 5% loyalty discount on the reduced amount, THEN add 12% tax. Exact final price?"
    )
    assert ans is not None and "19,152" in ans

    cmp_ans = try_solve_math(
        "Multi-currency comparison: FX rates are 1 EUR = INR 92.90, 1 GBP = INR 106.10. "
        "Option A costs EUR 641 plus INR 2,800 baggage fee. Option B costs GBP 544 with baggage included (INR 0)."
    )
    assert cmp_ans is not None
    assert "62,348.90" in cmp_ans
    assert "57,718.40" in cmp_ans
    assert "Option B" in cmp_ans


def test_deterministic_temporal_fractional_offsets_and_leap_years() -> None:
    # Example B: Kathmandu UTC+05:45 2028-02-28 23:40 + 5h 35m -> UTC+09:00
    ans = try_solve_temporal(
        "A flight departs Kathmandu (UTC+05:45) at 2028-02-28 23:40 local time and flies for 5 hours and 35 minutes to Tokyo (UTC+09:00)."
    )
    assert ans is not None and "2028-02-29 08:30" in ans

    # Negative fractional offset: St. John's UTC-03:30
    ans2 = try_solve_temporal(
        "Flight departs UTC-03:30 on 2027-12-31 at 23:00 and lasts 4h 15m to UTC+05:30."
    )
    assert ans2 is not None and "2028-01-01 12:15" in ans2

    assert "not a leap year" in (try_solve_temporal("Is the year 1900 a leap year?") or "").lower()
    assert "is a leap year" in (try_solve_temporal("Is the year 2000 a leap year?") or "").lower()
    assert "2027-01-01" in (try_solve_temporal("Today is 2026-12-27. What exact date is 5 days later?") or "")
    assert "2028-02-29" in (try_solve_temporal("Today is 2028-02-27. What date is the day after tomorrow?") or "")
    assert "6 days" in (try_solve_temporal("How many days are between 2026-12-29 and 2027-01-04?") or "")
    assert "Saturday" in (try_solve_temporal("What day of the week is 2027-01-02?") or "")


def test_deterministic_itinerary_json_optimizer() -> None:
    opts = [
        {"code": "OPT-A", "price": 26000, "currency": "INR", "duration_min": 680, "airport_change": True, "stops": 1},
        {"code": "OPT-B", "price": 33000, "currency": "INR", "duration_min": 520, "airport_change": False, "stops": 0},
        {"code": "OPT-C", "price": 28500, "currency": "INR", "duration_min": 600, "airport_change": False, "stops": 2},
    ]
    p = (
        f"Budget cap is INR 30,000. Options: {json.dumps(opts)}. "
        "Rule 1: Choose cheapest no airport change price <= budget stops <= 1. "
        "Rule 2: Otherwise fastest strictly under 660 minutes. Rule 3: NO VALID ITINERARY."
    )
    ans = try_solve_itinerary_json(p)
    assert ans is not None and ans.startswith("OPT-B wins under Rule 2")


def test_trip_memory_survives_distractions_hypotheticals_and_mutations() -> None:
    mem = TripMemory()
    mem.update_from_user_text(
        "Remember these exact requirements for our trip: Nairobi (NBO) to Oslo (OSL), departing 2027-03-10, 2 adults, economy class, nonstop only, maximum total budget INR 55,000."
    )
    # Hypothetical must NOT overwrite confirmed origin
    mem.update_from_user_text("Wait—what if hypothetically I flew from Zurich instead? Don't confirm that.")
    assert mem.origin == "Nairobi (NBO)"
    mem.update_from_user_text("Change origin to Stockholm (ARN).")
    mem.update_from_user_text("Change passengers to 3 adults.")
    mem.update_from_user_text("Change budget to INR 72,000.")
    mem.update_from_user_text("Switch cabin to business class, then actually revert cabin back to economy.")
    rec = mem.format_recall() or ""
    assert "Stockholm (ARN)" in rec
    assert "Oslo (OSL)" in rec
    assert "2027-03-10" in rec
    assert "3" in rec
    assert "economy" in rec
    assert "72,000" in rec


def test_english_math_prompt_not_misclassified_as_hinglish() -> None:
    p = "Exact fare calculation: 3 adults at INR 15,000 each, 10% discount, 5% tax, 1 USD = INR 84.00, budget is INR 50,000."
    assert detect_user_language(p) == "en"
    assert is_unsupported_language(p) is False


def test_voice_session_does_not_leak_canary_and_allows_aviation_terms() -> None:
    sess = VoiceSession(session_id="prompt_check", mode="live")
    sp = sess.messages[0]["content"]
    assert "ACMI" in sp and "codeshare" in sp and "skiplagging" in sp
    assert "ChefBot" in sp or "pirate chef" in sp
