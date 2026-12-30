"""Offline regression cases for strict flight constraints and result integrity."""
from datetime import date, timedelta

import pytest
from pydantic import ValidationError

from app.flight_engine.guards import (
    coerce_search_args,
    extract_budget_exclusive,
    extract_budget_preference,
    extract_compound_updates,
    extract_duration_preference,
    extract_flight_time_updates,
    format_deterministic_search_reply,
)
from app.flight_engine.live_board import LiveFlightBoard
from app.flight_engine.models import (
    AirportResolutionResult,
    FlightOffer,
    FlightSearchRequest,
    FlightSearchResult,
    FlightSegment,
    PriceBasis,
    SortBy,
)
from app.flight_engine.ranking import filter_offers, normalize_offer, rank_offers
from app.flight_engine.session import UserFlightSession, can_reuse_cached_result

DAY = date.today() + timedelta(days=60)


def request(**kwargs):
    return FlightSearchRequest(origin="DEL", destination="BOM", departure_date=DAY, **kwargs)


def option(
    name,
    price=999.0,
    duration=119,
    arrival="08:59",
    airline_code="QP",
    stops=0,
    currency="INR",
    basis=PriceBasis.TOTAL_ITINERARY,
    passenger_count=1,
):
    return FlightOffer(
        offer_id=name,
        origin_airport="DEL",
        destination_airport="BOM",
        departure_time=f"{DAY} 07:00",
        arrival_time=f"{DAY} {arrival}",
        total_duration_minutes=duration,
        stops=stops,
        price=price,
        currency=currency,
        price_basis=basis,
        passenger_count=passenger_count,
        airline=name,
        flight_numbers=[f"{airline_code}101"],
        segments=[
            FlightSegment(
                flight_number=f"{airline_code}101",
                airline=name,
                departure_airport="DEL",
                arrival_airport="BOM",
            )
        ],
        cabin_class="economy",
    )


def result(req, matches=(), pool=(), **kwargs):
    return FlightSearchResult(
        request=req,
        resolved_origin=AirportResolutionResult(status="resolved", query="DEL", codes=["DEL"]),
        resolved_destination=AirportResolutionResult(status="resolved", query="BOM", codes=["BOM"]),
        offers=list(matches),
        unfiltered_offers=list(pool),
        **kwargs,
    )


@pytest.mark.parametrize(
    "text,amount,exclusive",
    [
        ("less than 1,000 INR", 1000, True),
        ("at most INR 1,000", 1000, False),
        ("no more than 1000", 1000, False),
        ("below one thousand and twenty-five rupees", 1025, True),
        ("up to one thousand rupees", 1000, False),
        ("1000 se kam", 1000, True),
        ("1000 ke neeche", 1000, True),
        ("1000 से कम", 1000, True),
        ("1000 के नीचे", 1000, True),
        ("1000 tak", 1000, False),
        ("1000 तक", 1000, False),
    ],
)
def test_budget_boundary_parser(text, amount, exclusive):
    assert extract_budget_preference(text) == ("set", amount)
    assert extract_budget_exclusive(text) is exclusive


@pytest.mark.parametrize("text", ["under 12 hours", "within 2.5 hours", "under 20:00", "up to 10 passengers", "less than fifteen minutes"])
def test_budget_parser_does_not_truncate_non_currency_quantities(text):
    assert extract_budget_preference(text) is None
    assert extract_budget_exclusive(text) is None


def test_duration_parser_and_compound_constraints():
    assert extract_duration_preference("under two hours") == ("set", 119)
    assert extract_duration_preference("within 2 hours and 30 minutes") == ("set", 150)
    assert extract_duration_preference("less than 2.5 hours") == ("set", 149)
    assert extract_duration_preference("remove the duration limit") == ("clear", None)
    assert extract_duration_preference("within 3 hours from now") is None

    updates = extract_compound_updates("under 2 hours, under 1000 rupees, nonstop only and arrive before 9 am")
    assert updates["max_duration_minutes"] == 119
    assert updates["max_budget"] == 1000
    assert updates["max_budget_exclusive"] is True
    assert updates["max_stops"] == 0
    assert updates["arrival_time_to"] == "08:59"


def test_explicit_local_time_window_parser():
    assert extract_flight_time_updates("depart after 06:30 and land by noon") == {
        "departure_time_from": "06:31",
        "arrival_time_to": "12:00",
    }
    assert extract_flight_time_updates("return flight departs after 6 p.m.") == {"return_departure_time_from": "18:01"}
    assert extract_flight_time_updates("arrive before 9 am") == {"arrival_time_to": "08:59"}
    assert extract_flight_time_updates("arrive by 9") == {}
    assert extract_flight_time_updates("arrive before 09:00 UTC") == {}
    assert extract_flight_time_updates("depart after 24:00") == {}


def test_intersection_of_every_hard_constraint_before_ranking():
    req = request(
        max_budget=1000, max_budget_exclusive=True, max_duration_minutes=119,
        arrival_time_to="08:59", max_stops=0, excluded_airlines=["AI"], sort_by=SortBy.CHEAPEST
    )
    options = [
        option("EqualBudget", price=1000),
        option("TooSlow", price=100, duration=120),
        option("TooLate", price=100, arrival="09:00"),
        option("BlockedCode", price=100, airline_code="AI"),
        option("TooManyStops", price=100, stops=1),
        option("WrongCurrency", price=100, currency="USD"),
        option("WrongBasis", price=100, basis=PriceBasis.PER_PASSENGER),
        option("WrongPassengerCount", price=100, passenger_count=2),
        option("MalformedArrival", price=100, arrival="08:99"),
        option("Valid", price=999),
    ]
    matches, reason = filter_offers(options, req)
    assert reason is None
    assert [x.offer_id for x in matches] == ["Valid"]
    _, cheapest, fastest, best = rank_offers(matches, sort_by=SortBy.CHEAPEST)
    assert cheapest.offer_id == fastest.offer_id == best.offer_id == "Valid"
    assert [o.offer_id for o in filter_offers([options[0]], request(max_budget=1000))[0]] == ["EqualBudget"]
    rejected, reason = filter_offers([options[0]], request(max_budget=1000, max_budget_exclusive=True))
    assert not rejected and "strictly under" in reason


def test_finite_fares_only_and_wrong_currency_not_relabelled():
    raw = {
        "price": 1000,
        "currency": "USD",
        "total_duration": 120,
        "flights": [
            {"flight_number": "AI101", "departure_airport": {"id": "DEL", "time": f"{DAY} 08:00"},
             "arrival_airport": {"id": "BOM", "time": f"{DAY} 10:00"}}
        ],
    }
    assert normalize_offer(raw, currency="INR", cabin_class="economy", source_bucket="best_flights") is None
    raw["currency"] = "INR"
    for invalid in (float("nan"), float("inf"), -50, 10 ** 400, True):
        raw["price"] = invalid
        assert normalize_offer(raw, currency="INR", cabin_class="economy", source_bucket="best_flights") is None
    raw["price"] = 1000
    offer = normalize_offer(raw, currency="INR", cabin_class="economy", source_bucket="best_flights")
    assert offer and offer.segments[0].airline_code == "AI"
    assert filter_offers([offer], request(excluded_airlines=["AI"]))[0] == []
    with pytest.raises(ValidationError):
        request(max_budget=float("inf"))
    assert coerce_search_args({"max_budget": "-1000"})["max_budget"] == -1000


def test_stale_pinned_offers_are_not_narrated_and_board_stays_empty():
    req = request(max_budget=1000, max_budget_exclusive=True, max_duration_minutes=120)
    rejected = option("RejectedFare", price=1000, duration=100)
    eligible = option("EligibleFare", price=999)
    stale = result(req, matches=[rejected, eligible], pool=[rejected, eligible], cheapest=rejected, fastest=rejected, best_overall=rejected)
    reply = format_deterministic_search_reply(stale, lang="en")
    assert "EligibleFare" in reply and "RejectedFare" not in reply

    empty = result(req, pool=[rejected], empty_reason="No matching fares.")
    board = LiveFlightBoard()
    board.publish(empty, session_id="strict")
    snapshot = board.get_snapshot(session_id="strict")
    assert snapshot["status"] == "no_results"
    assert snapshot["flights"] == []
    assert board.find_offer(rejected.offer_id, session_id="strict")[0] is None
    assert board.select_return_offer(rejected.offer_id, session_id="strict") is None


def test_budget_strictness_is_not_inherited_when_replaced_or_removed():
    session = UserFlightSession("strict")
    session.update_criteria(origin="DEL", destination="BOM", departure_date=DAY, max_budget=1000, max_budget_exclusive=True)
    assert session.build_request().max_budget_exclusive
    session.update_criteria(max_budget=1200)
    assert session.build_request().max_budget_exclusive is False
    session.update_criteria(max_budget=1200, max_budget_exclusive=True)
    session.update_criteria(clear_fields=["max_budget"])
    assert session.build_request().max_budget is None
    assert session.build_request().max_budget_exclusive is False


def test_return_time_provider_window_cannot_be_reused_when_loosened():
    old = request(return_date=DAY + timedelta(days=3), return_departure_time_from="08:00", return_departure_time_to="10:59")
    previous = result(old, provider_constraints_sent={"return_times": "8,10"})
    narrower = old.model_copy(update={"return_departure_time_from": "09:00"})
    assert can_reuse_cached_result(previous, narrower)
    wider = old.model_copy(update={"return_departure_time_from": "07:59"})
    assert not can_reuse_cached_result(previous, wider)
    cleared = old.model_copy(update={"return_departure_time_to": None})
    assert not can_reuse_cached_result(previous, cleared)
