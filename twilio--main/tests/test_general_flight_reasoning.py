"""Regression tests for generalized deterministic flight constraint & fare engine,
ported temporal/UTC/JSON optimizer checks, and 100 randomized flight variants.
"""
from __future__ import annotations

import random
from decimal import Decimal

import pytest

from app.reasoning import (
    FlightConstraintSpec,
    HypotheticalOption,
    ReasoningState,
    evaluate_hypothetical_flights,
    try_reasoning_reply,
)


def test_pc14_and_pc15_deterministic_exact() -> None:
    st = ReasoningState()
    pc14 = (
        "Hypothetical: 3 travelers, total budget 15000 incl 300/traveler fees, max 1 stop. "
        "A: 4900+fees nonstop; B: 4600+fees 1-stop; C: 4400+fees 2-stop; D: 5000+fees nonstop."
    )
    r14 = try_reasoning_reply(pc14, st)
    assert r14 is not None
    assert "Option B" in r14 and "Final answer: B" in r14
    assert "14,700" in r14

    pc15 = (
        "Hypothetical: max 2 stops, max 180m, fastest under or at 7000. "
        "A: 6900 175m 1-stop; B: 7001 120m nonstop; C: 7000 160m 2-stop; D: 6800 159m 3-stop."
    )
    r15 = try_reasoning_reply(pc15, st)
    assert r15 is not None
    assert "Option C" in r15 and "Final answer: C" in r15


def test_math_unicode_and_domain_error() -> None:
    st = ReasoningState()
    assert try_reasoning_reply("Calculate 8 × 7.", st) == "The answer is 56."
    assert try_reasoning_reply("Calculate -1 / 2.", st) == "The answer is -0.5."
    dom = try_reasoning_reply("Calculate (-1)^0.5.", st)
    assert dom is not None and "invalid domain" in dom.lower()


def test_temporal_invalid_date_and_utc_offset() -> None:
    st = ReasoningState()
    bad_date = try_reasoning_reply("What day of the week is 2027-02-29?", st)
    assert bad_date is not None and "not a valid calendar date" in bad_date.lower()

    bad_utc = try_reasoning_reply(
        "A flight leaves at UTC+25:00 on 2027-03-10 at 10:00 taking 2 hours and 0 minutes to UTC+00:00.", st
    )
    assert bad_utc is not None and "invalid utc offset" in bad_utc.lower()

    assert "not a leap year" in (try_reasoning_reply("Is 1900 a leap year?", st) or "").lower()
    assert "is a leap year" in (try_reasoning_reply("Is 2000 a leap year?", st) or "").lower()
    assert try_reasoning_reply("How many days between 2027-01-01 and 2027-01-11?", st) == "There are 10 days between 2027-01-01 and 2027-01-11."


def test_json_itinerary_optimizer_typed_and_currency_aware() -> None:
    st = ReasoningState()
    mixed = (
        'Rule 1: stops <= 1, no airport change. '
        '[{"id":"X","price":100,"currency":"USD","stops":0,"duration_min":120,"airport_change":false},'
        ' {"id":"Y","price":8000,"currency":"INR","stops":0,"duration_min":110,"airport_change":false}]'
    )
    res_mixed = try_reasoning_reply(mixed, st)
    assert res_mixed is not None and "multiple currencies" in res_mixed.lower()

    fastest_r1 = (
        'Rule 1: stops <= 1, no airport change, fastest. '
        '[{"id":"F1","price_inr":"5000","stops":0,"duration_min":190,"airport_change":false},'
        ' {"id":"F2","price_inr":6500,"stops":1,"duration_min":135,"airport_change":false}]'
    )
    res_fast = try_reasoning_reply(fastest_r1, st)
    assert res_fast is not None and "F2 wins under Rule 1" in res_fast


def test_no_eligible_and_tie_breaking() -> None:
    opts = [
        HypotheticalOption("A", Decimal("5000"), stops=0, duration_min=150),
        HypotheticalOption("B", Decimal("5000"), stops=0, duration_min=150),
    ]
    res_tie = evaluate_hypothetical_flights(opts, FlightConstraintSpec(budget_cap=Decimal("5000"), max_stops=0))
    assert res_tie["reason"] == "tie" and res_tie["tied"] == ["A", "B"]

    res_none = evaluate_hypothetical_flights(opts, FlightConstraintSpec(budget_cap=Decimal("5000"), budget_strict=True, max_stops=0))
    assert res_none["reason"] == "no_eligible" and res_none["winner"] is None


def test_100_randomized_flight_constraint_variants() -> None:
    """Independently verify 100 randomized multi-constraint flight optimization cases."""
    rng = random.Random(20261227)
    for i in range(100):
        travelers = rng.randint(1, 5)
        fee_pax = Decimal(rng.choice([0, 150, 250, 300, 450]))
        fee_bk = Decimal(rng.choice([0, 200, 500, 750]))
        max_stops = rng.choice([0, 1, 2])
        budget_strict = rng.choice([True, False])
        dur_strict = rng.choice([True, False])
        max_dur = Decimal(rng.choice([120, 150, 180, 210, 240]))
        objective = rng.choice(["cheapest", "fastest"])

        # Generate 4 options with realistic variation
        opts: list[HypotheticalOption] = []
        raw_totals: list[Decimal] = []
        for lbl in ("A", "B", "C", "D"):
            base = Decimal(rng.randint(3000, 8000))
            st = rng.randint(0, 3)
            dur = Decimal(rng.randint(90, 260))
            opts.append(HypotheticalOption(lbl, base, stops=st, duration_min=dur, plus_fees=True))
            raw_totals.append((base + fee_pax) * Decimal(travelers) + fee_bk)

        # Pick budget cap near a candidate boundary to heavily stress < vs <=
        budget_cap = rng.choice(raw_totals) + Decimal(rng.choice([-1, 0, 1, 500]))
        spec = FlightConstraintSpec(
            travelers=travelers,
            fee_per_traveler=fee_pax,
            fee_per_booking=fee_bk,
            budget_cap=budget_cap,
            budget_strict=budget_strict,
            max_stops=max_stops,
            max_duration_min=max_dur,
            duration_strict=dur_strict,
            objective=objective,
        )

        # Independent ground-truth calculation
        oracle_elig = []
        for o, tot in zip(opts, raw_totals):
            if o.stops > max_stops:
                continue
            if budget_strict and not (tot < budget_cap):
                continue
            if not budget_strict and not (tot <= budget_cap):
                continue
            if dur_strict and not (o.duration_min < max_dur):
                continue
            if not dur_strict and not (o.duration_min <= max_dur):
                continue
            key = (o.duration_min, tot, Decimal(o.stops)) if objective == "fastest" else (tot, o.duration_min, Decimal(o.stops))
            oracle_elig.append((key, o.label))

        got = evaluate_hypothetical_flights(opts, spec)
        if not oracle_elig:
            assert got["reason"] == "no_eligible", f"Variant {i} failed: expected no_eligible, got {got}"
            assert got["winner"] is None
        else:
            oracle_elig.sort(key=lambda x: x[0])
            best_key = oracle_elig[0][0]
            tied = [lbl for k, lbl in oracle_elig if k == best_key]
            if len(tied) > 1:
                assert got["reason"] == "tie" and sorted(got["tied"]) == sorted(tied)
            else:
                assert got["winner"] == tied[0], f"Variant {i} failed: expected {tied[0]}, got {got}"
