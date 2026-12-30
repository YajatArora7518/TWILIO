"""Comprehensive unit & integration tests for the Global Flight Search Engine.

Uses mocked SerpApi responses so zero live API credits are consumed here.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import threading
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError as PydanticValidationError

from app.flight_engine import (
    AirportIndex,
    AirportResolutionError,
    AmbiguousLocationError,
    AuthenticationError,
    BookingTokenError,
    CabinClass,
    FlightSearchRequest,
    GlobalFlightSearchEngine,
    QuotaExhaustedError,
    RankingWeights,
    RequestTimeoutError,
    SerpApiFlightClient,
    SortBy,
    TripType,
    ValidationError,
    get_airport_index,
)
from app.flight_engine.airports import elapsed_minutes_between, localize_flight_timestamp
from app.flight_engine.booking import parse_booking_options_response
from app.flight_engine.client import build_search_params
from app.flight_engine.ranking import filter_offers, parse_and_dedupe_offers, rank_offers
from app.flight_engine.security import SecretRedactingFilter, is_safe_http_url, redact_secrets

FUTURE_DEP = (date.today() + timedelta(days=30)).isoformat()
FUTURE_DEP_2 = (date.today() + timedelta(days=32)).isoformat()
FUTURE_RET = (date.today() + timedelta(days=37)).isoformat()
PAST_DATE = (date.today() - timedelta(days=2)).isoformat()


def _make_raw_flight(
    *,
    flight_number: str,
    airline: str,
    dep_id: str,
    arr_id: str,
    dep_time: str,
    arr_time: str,
    duration: int,
    price: float,
    layover: tuple[str, str, int] | None = None,
    booking_token: str | None = "bk_tok_123",
    departure_token: str | None = None,
    extensions: list[str] | None = None,
) -> dict[str, Any]:
    if layover is None:
        segments = [
            {
                "departure_airport": {"id": dep_id, "name": f"{dep_id} Airport", "time": dep_time},
                "arrival_airport": {"id": arr_id, "name": f"{arr_id} Airport", "time": arr_time},
                "duration": duration,
                "airline": airline,
                "flight_number": flight_number,
                "travel_class": "Economy",
                "extensions": extensions or ["1 free checked bag"],
            }
        ]
        layovers = []
    else:
        mid_id, mid_arr_time, lay_dur = layover
        seg1_dur = max(30, (duration - lay_dur) // 2)
        seg2_dur = max(30, duration - lay_dur - seg1_dur)
        segments = [
            {
                "departure_airport": {"id": dep_id, "name": f"{dep_id} Airport", "time": dep_time},
                "arrival_airport": {"id": mid_id, "name": f"{mid_id} Airport", "time": mid_arr_time},
                "duration": seg1_dur,
                "airline": airline,
                "flight_number": f"{flight_number}A",
                "travel_class": "Economy",
                "extensions": extensions or [],
            },
            {
                "departure_airport": {"id": mid_id, "name": f"{mid_id} Airport", "time": mid_arr_time},
                "arrival_airport": {"id": arr_id, "name": f"{arr_id} Airport", "time": arr_time},
                "duration": seg2_dur,
                "airline": airline,
                "flight_number": f"{flight_number}B",
                "travel_class": "Economy",
                "extensions": [],
            },
        ]
        layovers = [{"id": mid_id, "name": f"{mid_id} Airport", "duration": lay_dur}]

    data: dict[str, Any] = {
        "flights": segments,
        "layovers": layovers,
        "total_duration": duration,
        "price": price,
        "type": "One way",
    }
    if booking_token:
        data["booking_token"] = booking_token
    if departure_token:
        data["departure_token"] = departure_token
    return data


def _sample_search_payload(dep: str = "DEL", arr: str = "BKK") -> dict[str, Any]:
    return {
        "search_metadata": {
            "id": "srch_test_001",
            "google_flights_url": f"https://www.google.com/travel/flights?q={dep}+{arr}",
        },
        "best_flights": [
            _make_raw_flight(
                flight_number="6E 1051",
                airline="IndiGo",
                dep_id=dep,
                arr_id=arr,
                dep_time=f"{FUTURE_DEP} 06:30",
                arr_time=f"{FUTURE_DEP} 12:15",
                duration=255,
                price=14500,
                booking_token="bk_indigo_1051",
            ),
            _make_raw_flight(
                flight_number="AI 332",
                airline="Air India",
                dep_id=dep,
                arr_id=arr,
                dep_time=f"{FUTURE_DEP} 09:00",
                arr_time=f"{FUTURE_DEP} 14:40",
                duration=250,
                price=18200,
                booking_token="bk_ai_332",
            ),
        ],
        "other_flights": [
            _make_raw_flight(
                flight_number="TG 316",
                airline="Thai Airways",
                dep_id=dep,
                arr_id=arr,
                dep_time=f"{FUTURE_DEP} 13:15",
                arr_time=f"{FUTURE_DEP} 19:00",
                duration=255,
                price=22000,
                booking_token="bk_tg_316",
            ),
            # Connecting flight (cheaper, longer)
            _make_raw_flight(
                flight_number="AK 204",
                airline="AirAsia",
                dep_id=dep,
                arr_id=arr,
                dep_time=f"{FUTURE_DEP} 22:00",
                arr_time=f"{FUTURE_DEP} 09:30",
                duration=600,
                price=11200,
                layover=("KUL", f"{FUTURE_DEP} 05:00", 150),
                booking_token="bk_ak_204",
            ),
            # Duplicate of IndiGo 6E 1051 (should be deduplicated!)
            _make_raw_flight(
                flight_number="6E 1051",
                airline="IndiGo",
                dep_id=dep,
                arr_id=arr,
                dep_time=f"{FUTURE_DEP} 06:30",
                arr_time=f"{FUTURE_DEP} 12:15",
                duration=255,
                price=14500,
                booking_token=None,
            ),
            # Incomplete offer (missing price — should be dropped!)
            {
                "flights": [
                    {
                        "departure_airport": {"id": dep, "time": f"{FUTURE_DEP} 10:00"},
                        "arrival_airport": {"id": arr, "time": f"{FUTURE_DEP} 15:00"},
                        "airline": "Ghost Air",
                        "flight_number": "GH 999",
                    }
                ],
                "total_duration": 240,
            },
        ],
        "price_insights": {
            "lowest_price": 11200,
            "price_level": "typical",
            "typical_price_range": [11000, 21000],
        },
    }


# ---------------------------------------------------------------------------
# 1. Airport & city intelligence
# ---------------------------------------------------------------------------


class TestAirportResolution:
    @pytest.mark.parametrize(
        "query,expected_codes",
        [
            ("Delhi", ["DEL"]),
            ("New Delhi", ["DEL"]),
            ("DEL", ["DEL"]),
            ("Mumbai", ["BOM"]),
            ("Bombay", ["BOM"]),
            ("Bangkok", ["BKK", "DMK"]),
            ("London", ["LHR", "LGW", "STN", "LTN", "LCY"]),
            ("LON", ["LHR", "LGW", "STN", "LTN", "LCY"]),
            ("New York", ["JFK", "LGA", "EWR"]),
            ("NYC", ["JFK", "LGA", "EWR"]),
            ("Paris", ["CDG", "ORY"]),
            ("Tokyo", ["HND", "NRT"]),
            ("Sydney", ["SYD"]),
            ("Toronto", ["YYZ", "YTZ"]),
            ("Los Angeles", ["LAX"]),
            ("Seoul", ["ICN", "GMP"]),
            ("Dubai", ["DXB", "DWC"]),
            ("Singapore", ["SIN"]),
            ("Goa", ["GOI", "GOX"]),
            ("Bangalore", ["BLR"]),
            ("Calcutta", ["CCU"]),
            ("Madras", ["MAA"]),
            ("JFK,LGA,EWR", ["JFK", "LGA", "EWR"]),
        ],
    )
    def test_known_cities_and_aliases(self, query: str, expected_codes: list[str]) -> None:
        idx = get_airport_index()
        res = idx.resolve(query)
        assert res.status == "resolved"
        assert res.codes == expected_codes

    @pytest.mark.parametrize(
        "city,expected_code",
        [
            ("Oslo", "OSL"),
            ("Nairobi", "NBO"),
            ("Reykjavik", "KEF"),
            ("Sapporo", "CTS"),
            ("Bergen", "BGO"),
            ("Cork", "ORK"),
            ("Faro, PT", "FAO"),
            ("Queenstown, NZ", "ZQN"),
            ("Heathrow", "LHR"),
            ("Suvarnabhumi", "BKK"),
            ("Indira Gandhi International", "DEL"),
        ],
    )
    def test_global_non_hardcoded_airports(self, city: str, expected_code: str) -> None:
        idx = get_airport_index()
        assert idx.airport_count > 7000
        res = idx.resolve(city)
        assert res.status == "resolved"
        assert expected_code in res.codes

    @pytest.mark.parametrize("country", ["Thailand", "India", "Japan", "United States", "United Kingdom"])
    def test_country_names_require_clarification(self, country: str) -> None:
        res = get_airport_index().resolve(country)
        assert res.status == "ambiguous"
        assert res.clarification_question
        assert len(res.candidates) >= 2

    @pytest.mark.parametrize("city", ["Portland", "Springfield", "San Jose", "Queenstown", "Faro"])
    def test_ambiguous_cities_detected(self, city: str) -> None:
        res = get_airport_index().resolve(city)
        assert res.status == "ambiguous"
        assert res.clarification_question
        assert len(res.candidates) >= 2

    def test_city_with_region_disambiguates(self) -> None:
        res_ca = get_airport_index().resolve("London, CA")
        assert res_ca.status == "resolved"
        assert res_ca.codes == ["YXU"]

        res_or = get_airport_index().resolve("Portland, Oregon")
        assert res_or.status == "resolved"
        assert "PDX" in res_or.codes

    def test_invalid_codes_never_fabricated(self) -> None:
        for bad in ("ZZZ", "QQQ", "Atlantis City 99"):
            res = get_airport_index().resolve(bad)
            assert res.status == "not_found"
            assert res.codes == []

    def test_timezone_localization_and_elapsed(self) -> None:
        iso_del = localize_flight_timestamp("2027-01-15 06:15", "DEL")
        assert iso_del == "2027-01-15T06:15:00+05:30"
        iso_bkk = localize_flight_timestamp("2027-01-15 11:45", "BKK")
        assert iso_bkk == "2027-01-15T11:45:00+07:00"
        # DEL (+05:30) 06:15 -> UTC 00:45; BKK (+07:00) 11:45 -> UTC 04:45 => 240 min
        assert elapsed_minutes_between("2027-01-15 06:15", "DEL", "2027-01-15 11:45", "BKK") == 240

        # Daylight saving check in New York (July = EDT -04:00 vs Jan = EST -05:00)
        assert localize_flight_timestamp("2027-01-15 09:00", "JFK").endswith("-05:00")
        assert localize_flight_timestamp("2027-07-15 09:00", "JFK").endswith("-04:00")

    def test_disk_cache_round_trip(self, tmp_path: Path) -> None:
        cache_file = tmp_path / "airports_cache.json"
        idx1 = AirportIndex(cache_path=cache_file)
        assert cache_file.exists()
        idx2 = AirportIndex(cache_path=cache_file)
        assert idx2.airport_count == idx1.airport_count
        assert idx2.resolve("Delhi").codes == ["DEL"]


# ---------------------------------------------------------------------------
# 2. Request schema validation
# ---------------------------------------------------------------------------


class TestRequestValidation:
    def test_valid_one_way_defaults(self) -> None:
        req = FlightSearchRequest(origin="Delhi", destination="Bangkok", departure_date=FUTURE_DEP)
        assert req.currency == "INR"
        assert req.trip_type == TripType.ONE_WAY
        assert req.cabin_class == CabinClass.ECONOMY
        assert req.sort_by == SortBy.BEST

    def test_valid_round_trip_inferred(self) -> None:
        req = FlightSearchRequest(
            origin="Mumbai",
            destination="London",
            departure_date=FUTURE_DEP,
            return_date=FUTURE_RET,
            currency="usd",
        )
        assert req.trip_type == TripType.ROUND_TRIP
        assert req.currency == "USD"

    def test_yesterday_allowed(self) -> None:
        from app.flight_engine.models import local_today_date

        yesterday = local_today_date() - timedelta(days=1)
        req = FlightSearchRequest(origin="DEL", destination="BOM", departure_date=yesterday)
        assert req.departure_date == yesterday

    def test_past_date_rejected(self) -> None:
        with pytest.raises(PydanticValidationError):
            FlightSearchRequest(origin="DEL", destination="BOM", departure_date=PAST_DATE)

    def test_return_before_departure_rejected(self) -> None:
        with pytest.raises(PydanticValidationError):
            FlightSearchRequest(
                origin="DEL",
                destination="LHR",
                departure_date=FUTURE_RET,
                return_date=FUTURE_DEP,
                trip_type=TripType.ROUND_TRIP,
            )

    def test_round_trip_without_return_date_rejected(self) -> None:
        with pytest.raises(PydanticValidationError):
            FlightSearchRequest(
                origin="DEL",
                destination="LHR",
                departure_date=FUTURE_DEP,
                trip_type=TripType.ROUND_TRIP,
            )

    def test_invalid_passengers_rejected(self) -> None:
        with pytest.raises(PydanticValidationError):
            FlightSearchRequest(origin="DEL", destination="BOM", departure_date=FUTURE_DEP, adults=0)
        with pytest.raises(PydanticValidationError):
            FlightSearchRequest(
                origin="DEL", destination="BOM", departure_date=FUTURE_DEP, adults=6, children=4
            )
        with pytest.raises(PydanticValidationError):
            FlightSearchRequest(
                origin="DEL",
                destination="BOM",
                departure_date=FUTURE_DEP,
                adults=1,
                infants_on_lap=2,
            )

    def test_invalid_time_range_currency_budget_and_airlines(self) -> None:
        with pytest.raises(PydanticValidationError):
            FlightSearchRequest(
                origin="DEL",
                destination="BOM",
                departure_date=FUTURE_DEP,
                departure_time_from="18:00",
                departure_time_to="06:00",
            )
        with pytest.raises(PydanticValidationError):
            FlightSearchRequest(
                origin="DEL", destination="BOM", departure_date=FUTURE_DEP, currency="RUPEE"
            )
        with pytest.raises(PydanticValidationError):
            FlightSearchRequest(
                origin="DEL", destination="BOM", departure_date=FUTURE_DEP, max_budget=-500
            )
        with pytest.raises(PydanticValidationError):
            FlightSearchRequest(
                origin="DEL",
                destination="BOM",
                departure_date=FUTURE_DEP,
                preferred_airlines=["IndiGo"],
                excluded_airlines=["indigo"],
            )

    def test_same_single_airport_rejected(self) -> None:
        client = SerpApiFlightClient(
            api_key="test_key_123456",
            sync_transport=lambda p, q, t: (200, {}),
        )
        engine = GlobalFlightSearchEngine(client=client)
        with pytest.raises(ValidationError):
            engine.search(
                FlightSearchRequest(origin="Delhi", destination="DEL", departure_date=FUTURE_DEP)
            )


# ---------------------------------------------------------------------------
# 3. Normalization, deduplication, filtering, and ranking
# ---------------------------------------------------------------------------


class TestRankingAndFiltering:
    def test_parse_dedupe_and_drop_incomplete(self) -> None:
        payload = _sample_search_payload()
        offers, total_raw, dropped, dupes = parse_and_dedupe_offers(
            payload, currency="INR", cabin_class="economy"
        )
        assert total_raw == 6
        assert dropped == 1
        assert dupes == 1
        assert len(offers) == 4
        # Deduped IndiGo flight must preserve its booking token
        indigo = next(o for o in offers if o.airline == "IndiGo")
        assert indigo.booking_token == "bk_indigo_1051"

    def test_cheapest_fastest_best_and_custom_weights(self) -> None:
        offers, _, _, _ = parse_and_dedupe_offers(
            _sample_search_payload(), currency="INR", cabin_class="economy"
        )
        ranked_cheap, cheapest, fastest, _ = rank_offers(offers, sort_by=SortBy.CHEAPEST)
        _, _, _, best = rank_offers(offers, sort_by=SortBy.BEST)
        assert cheapest is not None and cheapest.airline == "AirAsia"  # 11200
        assert fastest is not None and fastest.airline == "Air India"  # 250 min
        assert best is not None and best.airline == "IndiGo"  # balanced 60/40
        assert ranked_cheap[0].airline == "AirAsia"
        assert best.recommendation_reason and "60%" in best.recommendation_reason

        # Duration-heavy weights favor fastest / IndiGo over slow AirAsia
        _, _, _, dur_best = rank_offers(
            offers,
            sort_by=SortBy.BEST,
            weights=RankingWeights(price_weight=0.1, duration_weight=0.9),
        )
        assert dur_best is not None and dur_best.airline in ("IndiGo", "Air India")

    def test_strict_filtering_and_empty_diagnostics(self) -> None:
        offers, _, _, _ = parse_and_dedupe_offers(
            _sample_search_payload(), currency="INR", cabin_class="economy"
        )
        # Nonstop filter drops AirAsia
        req_ns = FlightSearchRequest(
            origin="DEL", destination="BKK", departure_date=FUTURE_DEP, max_stops=0
        )
        matched, reason = filter_offers(offers, req_ns)
        assert reason is None
        assert all(o.stops == 0 for o in matched)

        # Time window filter
        req_time = FlightSearchRequest(
            origin="DEL",
            destination="BKK",
            departure_date=FUTURE_DEP,
            departure_time_from="06:00",
            departure_time_to="10:00",
        )
        matched_t, _ = filter_offers(offers, req_time)
        assert {o.airline for o in matched_t} == {"IndiGo", "Air India"}

        # Budget too low -> explicit reason, NO constraint relaxation
        req_budget = FlightSearchRequest(
            origin="DEL", destination="BKK", departure_date=FUTURE_DEP, max_budget=5000
        )
        matched_b, reason_b = filter_offers(offers, req_budget)
        assert matched_b == []
        assert reason_b and "Budget too low" in reason_b

        # No nonstop flights available
        only_connecting = [o for o in offers if o.stops > 0]
        matched_ns, reason_ns = filter_offers(only_connecting, req_ns)
        assert matched_ns == []
        assert reason_ns and "nonstop" in reason_ns.lower()

        # Preferred airline filter
        req_pref = FlightSearchRequest(
            origin="DEL",
            destination="BKK",
            departure_date=FUTURE_DEP,
            preferred_airlines=["Singapore Airlines"],
        )
        matched_p, reason_p = filter_offers(offers, req_pref)
        assert matched_p == []
        assert reason_p and "airline" in reason_p.lower()

    def test_build_search_params_handles_currencies_and_classes(self) -> None:
        req = FlightSearchRequest(
            origin="New York",
            destination="Paris",
            departure_date=FUTURE_DEP,
            return_date=FUTURE_RET,
            adults=2,
            children=1,
            cabin_class=CabinClass.BUSINESS,
            max_stops=1,
            max_budget=3000,
            currency="EUR",
            preferred_airlines=["AF", "DL"],
        )
        params, sent = build_search_params(
            req, departure_ids=["JFK", "LGA", "EWR"], arrival_ids=["CDG", "ORY"]
        )
        assert params["departure_id"] == "JFK,LGA,EWR"
        assert params["arrival_id"] == "CDG,ORY"
        assert params["type"] == "1"
        assert params["travel_class"] == "3"
        assert params["stops"] == "2"
        assert params["currency"] == "EUR"
        assert params["max_price"] == "3000"
        assert params["include_airlines"] == "AF,DL"
        assert sent["max_stops"] == 1


# ---------------------------------------------------------------------------
# 4. Booking options workflow & round-trip departure_token
# ---------------------------------------------------------------------------


class TestBookingAndRoundTrip:
    def test_post_data_preserved_verbatim_and_itinerary_verified(self) -> None:
        raw_post = "u=abc%2B123%3D%3D&p=XYZ&keep_raw=1"
        offers, _, _, _ = parse_and_dedupe_offers(
            _sample_search_payload(), currency="INR", cabin_class="economy"
        )
        indigo = next(o for o in offers if o.airline == "IndiGo")

        booking_payload = {
            "selected_flights": [
                {
                    "flights": [
                        {
                            "flight_number": "6E 1051",
                            "departure_airport": {"id": "DEL"},
                            "arrival_airport": {"id": "BKK"},
                        }
                    ]
                }
            ],
            "booking_options": [
                {
                    "separate_tickets": False,
                    "together": {
                        "book_with": "IndiGo",
                        "airline": True,
                        "price": 14950,
                        "baggage_prices": ["1 free checked bag"],
                        "booking_request": {
                            "url": "https://www.google.com/travel/clk/f",
                            "post_data": raw_post,
                        },
                    },
                }
            ],
        }
        res = parse_booking_options_response(indigo, booking_payload, currency="INR")
        assert res.itinerary_verified is True
        assert res.direct_booking_available is True
        assert res.price_changed is True
        assert res.price_difference == 450.0
        assert res.best_option is not None
        assert res.best_option.booking_request is not None
        assert res.best_option.booking_request.method == "POST"
        assert res.best_option.booking_request.post_data == raw_post

    def test_get_booking_and_separate_tickets(self) -> None:
        offers, _, _, _ = parse_and_dedupe_offers(
            _sample_search_payload(), currency="INR", cabin_class="economy"
        )
        indigo = next(o for o in offers if o.airline == "IndiGo")
        payload = {
            "selected_flights": [
                {
                    "flights": [
                        {
                            "flight_number": "6E 1051",
                            "departure_airport": {"id": "DEL"},
                            "arrival_airport": {"id": "BKK"},
                        }
                    ]
                }
            ],
            "booking_options": [
                {
                    "separate_tickets": True,
                    "departing": {
                        "book_with": "Airline A",
                        "price": 7500,
                        "booking_request": {"url": "https://partner-a.example/book?id=1"},
                    },
                    "returning": {
                        "book_with": "Airline B",
                        "price": 7000,
                        "booking_request": {"url": "https://partner-b.example/book?id=2"},
                    },
                }
            ],
        }
        res = parse_booking_options_response(indigo, payload, currency="INR")
        assert res.direct_booking_available is True
        assert res.best_option is not None
        assert res.best_option.separate_tickets is True
        assert res.best_option.price == 14500.0
        assert res.best_option.leg_booking_requests["departing"].method == "GET"
        assert res.best_option.leg_booking_requests["returning"].method == "GET"

    def test_missing_booking_token_and_unsafe_urls(self) -> None:
        assert is_safe_http_url("https://example.com/book") is True
        assert is_safe_http_url("javascript:alert(1)") is False
        assert is_safe_http_url("data:text/html,<script>") is False

        offers, _, _, _ = parse_and_dedupe_offers(
            _sample_search_payload(), currency="INR", cabin_class="economy"
        )
        no_tok = offers[0].model_copy(update={"booking_token": None, "departure_token": None})
        client = SerpApiFlightClient(
            api_key="test_key_123456",
            sync_transport=lambda p, q, t: (200, {}),
        )
        engine = GlobalFlightSearchEngine(client=client)
        res = engine.get_booking_options(
            no_tok,
            fallback_search_url="https://www.google.com/travel/flights",
        )
        assert res.booking_token_present is False
        assert res.direct_booking_available is False
        assert res.fallback_search_url == "https://www.google.com/travel/flights"
        assert engine.get_usage_metrics().booking_option_calls == 0

    def test_mismatched_itinerary_flagged_and_missing_direct_url(self) -> None:
        offers, _, _, _ = parse_and_dedupe_offers(
            _sample_search_payload(), currency="INR", cabin_class="economy"
        )
        indigo = next(o for o in offers if o.airline == "IndiGo")
        payload = {
            "selected_flights": [
                {
                    "flights": [
                        {
                            "flight_number": "XX 999",
                            "departure_airport": {"id": "DEL"},
                            "arrival_airport": {"id": "SIN"},
                        }
                    ]
                }
            ],
            "booking_options": [
                {
                    "together": {
                        "book_with": "ExampleOTA",
                        "price": 14500,
                        "booking_request": {"url": "javascript:alert(1)"},
                    }
                }
            ],
            "search_metadata": {"google_flights_url": "https://www.google.com/travel/flights"},
        }
        res = parse_booking_options_response(indigo, payload, currency="INR")
        assert res.itinerary_verified is False
        assert res.direct_booking_available is False
        assert res.fallback_search_url == "https://www.google.com/travel/flights"
        assert res.unavailable_reason is not None

    def test_round_trip_departure_token_flow(self) -> None:
        seen_params: list[dict[str, Any]] = []

        def transport(path: str, params: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any]]:
            seen_params.append(dict(params))
            if "departure_token" in params:
                return 200, {
                    "best_flights": [
                        _make_raw_flight(
                            flight_number="BA 143",
                            airline="British Airways",
                            dep_id="LHR",
                            arr_id="DEL",
                            dep_time=f"{FUTURE_RET} 21:00",
                            arr_time=f"{FUTURE_RET} 10:30",
                            duration=510,
                            price=64000,
                            booking_token="bk_rt_final",
                        )
                    ],
                    "other_flights": [],
                }
            return 200, {
                "best_flights": [
                    _make_raw_flight(
                        flight_number="BA 142",
                        airline="British Airways",
                        dep_id="DEL",
                        arr_id="LHR",
                        dep_time=f"{FUTURE_DEP} 02:30",
                        arr_time=f"{FUTURE_DEP} 07:30",
                        duration=570,
                        price=64000,
                        booking_token=None,
                        departure_token="dep_tok_outbound_1",
                    )
                ],
                "other_flights": [],
            }

        engine = GlobalFlightSearchEngine(
            client=SerpApiFlightClient(
                api_key="test_key_123456",
                sync_transport=transport,
                min_request_interval_seconds=0.0,
            )
        )
        req = FlightSearchRequest(
            origin="Delhi",
            destination="London",
            departure_date=FUTURE_DEP,
            return_date=FUTURE_RET,
            departure_time_from="01:00",
            departure_time_to="06:00",
        )
        out_res = engine.search(req)
        assert len(out_res.offers) == 1
        assert out_res.offers[0].departure_token == "dep_tok_outbound_1"

        ret_res = engine.select_outbound_and_search_return(req, out_res.offers[0])
        assert ret_res.is_return_leg is True
        assert ret_res.offers[0].booking_token == "bk_rt_final"
        assert "departure_token" in seen_params[1]
        assert "outbound_times" not in seen_params[1]


# ---------------------------------------------------------------------------
# 5. Session memory, follow-ups, and multi-user isolation
# ---------------------------------------------------------------------------


class TestSessionMemoryAndIsolation:
    def test_multi_turn_follow_up_and_smart_cache_reuse(self) -> None:
        calls: list[dict[str, Any]] = []

        def transport(path: str, params: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any]]:
            calls.append(dict(params))
            if params.get("booking_token"):
                return 200, {
                    "selected_flights": [
                        {
                            "flights": [
                                {
                                    "flight_number": "AI 161",
                                    "departure_airport": {"id": "DEL"},
                                    "arrival_airport": {"id": "LHR"},
                                }
                            ]
                        }
                    ],
                    "booking_options": [
                        {
                            "together": {
                                "book_with": "Air India",
                                "airline": True,
                                "price": 46500,
                                "booking_request": {"url": "https://airindia.example/checkout"},
                            }
                        }
                    ],
                }
            return 200, {
                "best_flights": [
                    _make_raw_flight(
                        flight_number="AI 161",
                        airline="Air India",
                        dep_id="DEL",
                        arr_id="LHR",
                        dep_time=f"{params['outbound_date']} 02:30",
                        arr_time=f"{params['outbound_date']} 07:30",
                        duration=570,
                        price=46500,
                        booking_token="bk_ai_161",
                    ),
                    _make_raw_flight(
                        flight_number="EK 511",
                        airline="Emirates",
                        dep_id="DEL",
                        arr_id="LHR",
                        dep_time=f"{params['outbound_date']} 10:00",
                        arr_time=f"{params['outbound_date']} 20:00",
                        duration=870,
                        price=42000,
                        layover=("DXB", f"{params['outbound_date']} 12:30", 180),
                        booking_token="bk_ek_511",
                    ),
                ],
                "other_flights": [],
            }

        engine = GlobalFlightSearchEngine(
            client=SerpApiFlightClient(
                api_key="test_key_123456",
                sync_transport=transport,
                min_request_interval_seconds=0.0,
            )
        )
        sid = "user_alice"

        # Turn 1: route only -> missing date
        with pytest.raises(ValidationError) as exc:
            engine.search_in_session(sid, origin="Delhi", destination="London")
        assert "departure_date" in exc.value.details["missing_fields"]

        # Turn 2: date added -> 1st API call
        r1 = engine.search_in_session(sid, departure_date=FUTURE_DEP)
        assert len(r1.offers) == 2
        assert len(calls) == 1

        # Turn 3: nonstop only -> reuses unfiltered pool (NO new API call!)
        r2 = engine.search_in_session(sid, max_stops=0)
        assert len(r2.offers) == 1
        assert r2.cache_hit is True
        assert len(calls) == 1

        # Turn 4: under INR 50,000 -> reuses pool (NO new API call!)
        r3 = engine.search_in_session(sid, max_budget=50000)
        assert len(r3.offers) == 1
        assert len(calls) == 1

        # Turn 5: change date -> MUST call API again (2nd API call)
        r4 = engine.search_in_session(sid, departure_date=FUTURE_DEP_2)
        assert r4.cache_hit is False
        assert len(calls) == 2

        # Turn 6: sort cheapest -> reuses pool (NO new API call!)
        r5 = engine.search_in_session(sid, sort_by=SortBy.CHEAPEST)
        assert r5.cache_hit is True
        assert len(calls) == 2

        # Turn 7: fetch booking link -> 3rd API call (booking_options only!)
        bk = engine.get_session_booking_options(sid, "cheapest")
        assert bk.direct_booking_available is True
        assert bk.itinerary_verified is True
        assert len(calls) == 3

        # Widening max_stops after a provider-capped nonstop search MUST hit API again
        r6 = engine.search_in_session(sid, max_stops=None)
        assert r6.cache_hit is False
        assert len(calls) == 4

    def test_session_isolation_between_users(self) -> None:
        def transport(path: str, params: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any]]:
            return 200, _sample_search_payload(
                params["departure_id"].split(",")[0], params["arrival_id"].split(",")[0]
            )

        engine = GlobalFlightSearchEngine(
            client=SerpApiFlightClient(
                api_key="test_key_123456",
                sync_transport=transport,
                min_request_interval_seconds=0.0,
            )
        )
        engine.search_in_session("alice", origin="DEL", destination="BKK", departure_date=FUTURE_DEP, max_stops=0)
        engine.search_in_session("bob", origin="JFK", destination="CDG", departure_date=FUTURE_DEP, currency="USD")

        alice = engine.sessions.get_or_create("alice")
        bob = engine.sessions.get_or_create("bob")
        assert alice.current_request.origin == "DEL"
        assert alice.current_request.max_stops == 0
        assert alice.current_request.currency == "INR"
        assert bob.current_request.origin == "JFK"
        assert bob.current_request.max_stops is None
        assert bob.current_request.currency == "USD"


# ---------------------------------------------------------------------------
# 6. Caching, coalescing, retries, async, error classification & security
# ---------------------------------------------------------------------------


class TestClientOptimizationAndErrors:
    def test_cache_prevents_duplicate_calls(self) -> None:
        call_count = 0

        def transport(path: str, params: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any]]:
            nonlocal call_count
            call_count += 1
            return 200, _sample_search_payload()

        engine = GlobalFlightSearchEngine(
            client=SerpApiFlightClient(
                api_key="secret_key_xyz987",
                sync_transport=transport,
                min_request_interval_seconds=0.0,
            )
        )
        req = FlightSearchRequest(origin="DEL", destination="BKK", departure_date=FUTURE_DEP)
        r1 = engine.search(req)
        r2 = engine.search(req)
        assert call_count == 1
        assert r1.cache_hit is False
        assert r2.cache_hit is True
        assert engine.get_usage_metrics().cache_hits == 1

    def test_sync_and_async_request_coalescing(self) -> None:
        sync_calls = 0

        def slow_sync(path: str, params: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any]]:
            nonlocal sync_calls
            sync_calls += 1
            time.sleep(0.15)
            return 200, _sample_search_payload()

        client = SerpApiFlightClient(
            api_key="secret_key_xyz987",
            sync_transport=slow_sync,
            min_request_interval_seconds=0.0,
        )
        engine = GlobalFlightSearchEngine(client=client)
        req = FlightSearchRequest(origin="DEL", destination="BKK", departure_date=FUTURE_DEP)

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda _: engine.search(req), range(4)))

        assert sync_calls == 1
        assert len(results) == 4
        assert client.get_metrics().coalesced_requests >= 1

        async_calls = 0

        async def slow_async(path: str, params: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any]]:
            nonlocal async_calls
            async_calls += 1
            await asyncio.sleep(0.1)
            return 200, _sample_search_payload()

        aclient = SerpApiFlightClient(
            api_key="secret_key_xyz987",
            async_transport=slow_async,
            min_request_interval_seconds=0.0,
        )
        aengine = GlobalFlightSearchEngine(client=aclient)

        async def run_parallel() -> list[Any]:
            return await asyncio.gather(*[aengine.asearch(req) for _ in range(4)])

        ares = asyncio.run(run_parallel())
        assert async_calls == 1
        assert len(ares) == 4
        assert aclient.get_metrics().coalesced_requests == 3

    def test_retries_on_transient_500_then_succeeds(self) -> None:
        attempts = 0

        def flaky(path: str, params: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any]]:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return 503, {"error": "Temporary upstream outage"}
            return 200, _sample_search_payload()

        client = SerpApiFlightClient(
            api_key="secret_key_xyz987",
            max_retries=2,
            backoff_base_seconds=0.05,
            sync_transport=flaky,
            min_request_interval_seconds=0.0,
        )
        payload, _, _, _, _ = client.search_flights({"engine": "google_flights", "departure_id": "DEL"})
        assert attempts == 2
        assert payload["best_flights"]
        assert client.get_metrics().retries == 1

    def test_auth_quota_timeout_and_booking_token_errors_redacted(self) -> None:
        secret = "SUPER_SECRET_API_KEY_99999"

        # 401 Auth failure -> NOT retried, secret redacted
        auth_calls = 0

        def auth_fail(path: str, params: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any]]:
            nonlocal auth_calls
            auth_calls += 1
            return 401, {"error": f"Invalid API key: {secret}"}

        c_auth = SerpApiFlightClient(api_key=secret, max_retries=2, sync_transport=auth_fail, min_request_interval_seconds=0.0)
        with pytest.raises(AuthenticationError) as exc_info:
            c_auth.search_flights({"engine": "google_flights"})
        assert auth_calls == 1
        assert secret not in str(exc_info.value)

        # Quota exhausted -> NOT retried
        def quota_fail(path: str, params: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any]]:
            return 429, {"error": "Your account has run out of searches."}

        c_quota = SerpApiFlightClient(api_key=secret, max_retries=2, sync_transport=quota_fail, min_request_interval_seconds=0.0)
        with pytest.raises(QuotaExhaustedError):
            c_quota.search_flights({"engine": "google_flights"})

        # Expired booking token
        def tok_fail(path: str, params: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any]]:
            return 400, {"error": "Invalid or expired booking_token"}

        c_tok = SerpApiFlightClient(api_key=secret, max_retries=1, sync_transport=tok_fail, min_request_interval_seconds=0.0)
        with pytest.raises(BookingTokenError):
            c_tok.fetch_booking_options({"engine": "google_flights", "booking_token": "old"})

        # Timeout
        def timeout_fail(path: str, params: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any]]:
            raise RequestTimeoutError(f"Request timed out with api_key={secret}")

        c_to = SerpApiFlightClient(api_key=secret, max_retries=1, backoff_base_seconds=0.05, sync_transport=timeout_fail, min_request_interval_seconds=0.0)
        with pytest.raises(RequestTimeoutError) as to_exc:
            c_to.search_flights({"engine": "google_flights"})
        assert secret not in str(to_exc.value)

    def test_secret_redacting_filter(self) -> None:
        secret = "MY_PRIVATE_SERP_KEY_1234"
        assert "[REDACTED]" in redact_secrets(f"https://serpapi.com/search?api_key={secret}&engine=google_flights")
        flt = SecretRedactingFilter(secrets=[secret])
        rec = logging.LogRecord("test", logging.INFO, "", 1, f"Calling with key {secret}", (), None)
        flt.filter(rec)
        assert secret not in rec.msg
        assert "[REDACTED]" in rec.msg

    def test_ambiguous_location_stored_in_session(self) -> None:
        client = SerpApiFlightClient(api_key="test_key_123456", sync_transport=lambda p, q, t: (200, {}))
        engine = GlobalFlightSearchEngine(client=client)
        with pytest.raises(AmbiguousLocationError):
            engine.search_in_session("u1", origin="Delhi", destination="Thailand", departure_date=FUTURE_DEP)
        sess = engine.sessions.get_or_create("u1")
        assert sess.pending_clarification is not None
        assert sess.pending_clarification["query"] == "Thailand"

    def test_invalid_airport_raises_resolution_error(self) -> None:
        client = SerpApiFlightClient(api_key="test_key_123456", sync_transport=lambda p, q, t: (200, {}))
        engine = GlobalFlightSearchEngine(client=client)
        with pytest.raises(AirportResolutionError):
            engine.search(
                FlightSearchRequest(origin="Delhi", destination="ZZZ", departure_date=FUTURE_DEP)
            )
