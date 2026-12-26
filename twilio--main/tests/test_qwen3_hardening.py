"""Phase 4 hardening regression tests: missing-date guard, price basis, deterministic templates, Qwen3 local default."""

from __future__ import annotations

import json
from datetime import date, timedelta
from typing import Any

import pytest

from app.flight_engine import GlobalFlightSearchEngine, PriceBasis, SerpApiFlightClient
from app.flight_engine.guards import (
    coerce_search_args,
    format_deterministic_booking_reply,
    format_deterministic_search_reply,
    format_money,
    has_explicit_date_cue,
    is_allowed_live_tool,
    resolve_explicit_relative_date,
)
from app.flight_engine.handoff import BookingHandoffStore
from app.llm import VoiceSession
from app.llm_router import LLMRouter, get_ai_provider_mode

FUTURE_DEP = (date.today() + timedelta(days=30)).isoformat()
FUTURE_DEP_2 = (date.today() + timedelta(days=35)).isoformat()
FUTURE_RET = (date.today() + timedelta(days=40)).isoformat()


def _make_engine(price: float = 15000.0):
    calls: list[dict[str, Any]] = []

    def handler(path: str, params: dict[str, Any], timeout: float):
        calls.append(dict(params))
        if params.get("booking_token"):
            return 200, {
                "selected_flights": [
                    {
                        "flights": [
                            {
                                "flight_number": "6E 201",
                                "departure_airport": {"id": params.get("departure_id", "DEL").split(",")[0]},
                                "arrival_airport": {"id": params.get("arrival_id", "BOM").split(",")[0]},
                            }
                        ]
                    }
                ],
                "booking_options": [
                    {
                        "together": {
                            "book_with": "IndiGo",
                            "airline": True,
                            "price": price - 500,
                            "baggage_prices": ["1 free carry-on"],
                            "booking_request": {
                                "url": "https://www.google.com/travel/clk/f",
                                "post_data": "u=abc&p=def",
                            },
                        }
                    }
                ],
                "search_metadata": {"google_flights_url": "https://www.google.com/travel/flights?q=fb"},
            }
        dep = params.get("departure_id", "DEL").split(",")[0]
        arr = params.get("arrival_id", "BOM").split(",")[0]
        dt = params.get("outbound_date", FUTURE_DEP)
        if params.get("departure_token"):
            return 200, {
                "best_flights": [
                    {
                        "flights": [
                            {
                                "departure_airport": {"id": arr, "time": f"{params.get('return_date', FUTURE_RET)} 19:00"},
                                "arrival_airport": {"id": dep, "time": f"{params.get('return_date', FUTURE_RET)} 22:00"},
                                "duration": 180,
                                "airline": "Air India",
                                "flight_number": "AI 806",
                                "travel_class": "Economy",
                            }
                        ],
                        "total_duration": 180,
                        "price": price,
                        "booking_token": "bk_rt_ok",
                    }
                ],
                "other_flights": [],
            }
        return 200, {
            "best_flights": [
                {
                    "flights": [
                        {
                            "departure_airport": {"id": dep, "time": f"{dt} 08:00"},
                            "arrival_airport": {"id": arr, "time": f"{dt} 10:15"},
                            "duration": 135,
                            "airline": "IndiGo",
                            "flight_number": "6E 201",
                            "travel_class": "Economy",
                        }
                    ],
                    "total_duration": 135,
                    "price": price,
                    "booking_token": None if params.get("type") == "1" else "bk_6e_201",
                    "departure_token": "dep_tok_1" if params.get("type") == "1" else None,
                }
            ],
            "other_flights": [],
        }

    engine = GlobalFlightSearchEngine(
        client=SerpApiFlightClient(
            api_key="test_local_key_0001",
            sync_transport=handler,
            min_request_interval_seconds=0.0,
        )
    )
    return engine, calls


class TestMissingDateAndGuards:
    @pytest.mark.parametrize(
        "text,expected",
        [
            ("Find flights from Delhi to Bangkok", False),
            ("Mumbai se Dubai ki flight dikhao", False),
            ("दिल्ली से बैंकॉक की फ्लाइट", False),
            ("Find flights from Delhi to Bangkok on 2027-01-20", True),
            ("Flights on 20 January", True),
            ("Tomorrow morning DEL to BOM", True),
            ("Kal subah Delhi se Mumbai", True),
            ("परसों दिल्ली से मुंबई", True),
            ("25/01/2027", True),
            ("next Friday", True),
        ],
    )
    def test_has_explicit_date_cue(self, text: str, expected: bool) -> None:
        assert has_explicit_date_cue(text) is expected

    def test_missing_date_blocks_api_even_if_model_invents_today(self) -> None:
        engine, calls = _make_engine()
        sess = VoiceSession(session_id="md1", engine=engine, mode="live")

        # Simulate Qwen3 hallucinating today's date when user gave NO date!
        res = sess.execute_tool(
            "search_live_flights",
            {
                "origin": "Mumbai",
                "destination": "Dubai",
                "departure_date": date.today().isoformat(),
            },
            user_text="Find flights from Mumbai to Dubai.",
        )
        assert res["status"] == "needs_date"
        assert len(calls) == 0  # ZERO API calls executed!

        # Same check in Hinglish
        res_hi = sess.execute_tool(
            "search_live_flights",
            {"origin": "Delhi", "destination": "Goa", "departure_date": date.today().isoformat()},
            user_text="Delhi se Goa ki flight dikhao",
        )
        assert res_hi["status"] == "needs_date"
        assert "departure date" in res_hi["message"].lower()
        assert len(calls) == 0

    def test_followup_without_date_preserves_saved_date(self) -> None:
        engine, calls = _make_engine()
        sess = VoiceSession(session_id="md2", engine=engine, mode="live")

        # First valid search with explicit date
        r1 = sess.execute_tool(
            "search_live_flights",
            {"origin": "Delhi", "destination": "Bangkok", "departure_date": FUTURE_DEP},
            user_text=f"Find flights Delhi to Bangkok on {FUTURE_DEP}",
        )
        assert r1["status"] == "ok"
        assert len(calls) == 1

        # Follow-up changes destination WITHOUT mentioning date; simulate model wrongly passing tomorrow!
        wrong_date = (date.today() + timedelta(days=1)).isoformat()
        r2 = sess.execute_tool(
            "search_live_flights",
            {"destination": "Singapore", "departure_date": wrong_date},
            user_text="Actually change destination to Singapore",
        )
        assert r2["status"] == "ok"
        assert r2["active_criteria"]["departure_date"] == FUTURE_DEP  # Preserved!
        assert calls[-1]["outbound_date"] == FUTURE_DEP

    def test_relative_date_resolution_local_tz(self) -> None:
        tom = resolve_explicit_relative_date("tomorrow", "Asia/Kolkata")
        assert tom is not None and tom >= date.today().isoformat()
        assert resolve_explicit_relative_date("kal", "Asia/Kolkata") == tom
        assert resolve_explicit_relative_date("Delhi to Mumbai", "Asia/Kolkata") is None

    def test_coerce_search_args_and_disallowed_tool(self) -> None:
        coerced = coerce_search_args(
            {
                "adults": "2",
                "max_stops": "0",
                "max_budget": "₹15,000",
                "currency": "usd",
                "cabin_class": "Business Class",
                "sort_by": "CHEAPEST",
            }
        )
        assert coerced["adults"] == 2
        assert coerced["max_stops"] == 0
        assert coerced["max_budget"] == 15000.0
        assert coerced["currency"] == "USD"
        assert coerced["cabin_class"] == "business_class"
        assert coerced["sort_by"] == "cheapest"
        assert is_allowed_live_tool("search_live_flights") is True
        assert is_allowed_live_tool("drop_database") is False


class TestPriceBasisAndDeterministicTemplates:
    @pytest.mark.parametrize(
        "pax,currency,basis,expected_substr",
        [
            (1, "INR", PriceBasis.TOTAL_ITINERARY, "INR 15,000"),
            (2, "INR", PriceBasis.TOTAL_ITINERARY, "total for 2 passenger(s)"),
            (3, "USD", PriceBasis.TOTAL_ITINERARY, "USD 15,000 total for 3 passenger(s)"),
            (2, "EUR", PriceBasis.PER_PASSENGER, "per passenger"),
            (2, "INR", PriceBasis.UNKNOWN, "price basis unconfirmed"),
        ],
    )
    def test_format_money_never_multiplies(
        self, pax: int, currency: str, basis: PriceBasis, expected_substr: str
    ) -> None:
        formatted = format_money(15000.0, currency, price_basis=basis, passenger_count=pax)
        assert "30,000" not in formatted and "45,000" not in formatted
        assert expected_substr in formatted

    def test_multiple_passengers_round_trip_and_revalidation_basis(self) -> None:
        engine, _ = _make_engine(price=24000.0)
        sess = VoiceSession(session_id="pb1", engine=engine, mode="live")
        sess.execute_tool(
            "search_live_flights",
            {
                "origin": "DEL",
                "destination": "BOM",
                "departure_date": FUTURE_DEP,
                "adults": 2,
                "children": 1,
                "currency": "INR",
            },
            user_text=f"DEL to BOM on {FUTURE_DEP} for 2 adults and 1 child",
        )
        sr = engine.sessions.get_or_create("pb1").last_search_result
        assert sr is not None and sr.offers[0].passenger_count == 3
        assert sr.offers[0].price_basis == PriceBasis.TOTAL_ITINERARY
        assert sr.offers[0].price == 24000.0

        # Deterministic EN / HI / Hinglish search reply NEVER multiplies 24,000 × 3
        for lang in ("en", "hi", "hinglish"):
            reply = format_deterministic_search_reply(sr, lang=lang, voice=False)
            assert "24,000" in reply
            assert "72,000" not in reply
            assert "3 passenger" in reply

        # Voice mode has no Markdown
        v_reply = format_deterministic_search_reply(sr, lang="en", voice=True)
        assert "**" not in v_reply

        # Booking revalidation preserves basis & passenger_count
        bk_payload = sess.execute_tool("get_booking_options", {"selection": "1"})
        assert bk_payload["price_basis"] == PriceBasis.TOTAL_ITINERARY.value
        assert bk_payload["passenger_count"] == 3
        bk_txt = format_deterministic_booking_reply(
            bk_payload, offer_label="IndiGo (6E 201)", lang="en", voice=False
        )
        assert "23,500" in bk_txt
        assert "decreased" in bk_txt.lower()
        assert "70,500" not in bk_txt

    def test_stale_selection_cleared_and_round_trip_lifecycle(self) -> None:
        engine, _ = _make_engine(price=55000.0)
        sess = VoiceSession(session_id="rt1", engine=engine, mode="live")
        sess.execute_tool(
            "search_live_flights",
            {
                "origin": "DEL",
                "destination": "LHR",
                "departure_date": FUTURE_DEP,
                "return_date": FUTURE_RET,
            },
            user_text=f"Round trip DEL to LHR departing {FUTURE_DEP} returning {FUTURE_RET}",
        )
        r_ret = sess.execute_tool("select_return_flights", {"selection": "1"})
        assert r_ret["status"] == "ok" and r_ret["is_return_leg"] is True
        bk = sess.execute_tool("get_booking_options", {"selection": "1"})
        assert bk["direct_booking_available"] is True

        # Modifying criteria clears stale selection & booking options
        sess.execute_tool(
            "search_live_flights",
            {"departure_date": FUTURE_DEP_2},
            user_text=f"Actually make it {FUTURE_DEP_2}",
        )
        us = engine.sessions.get_or_create("rt1")
        assert us.selected_offer is None
        assert us.last_booking_options is None

    def test_local_is_default_and_gemini_inactive(self, monkeypatch) -> None:
        monkeypatch.delenv("AI_PROVIDER_MODE", raising=False)
        assert get_ai_provider_mode() == "local"
        router = LLMRouter()
        snap = router.status_snapshot()
        assert snap["provider_mode"] == "local"
        assert snap["default_provider"] == "local"
        assert snap["gemini_active"] is False
        assert [ep.name for ep in router.candidate_providers()] == ["local"]

    def test_city_recovery_budget_adults_and_flight_number_selection(self) -> None:
        from app.flight_engine.guards import (
            extract_explicit_adults,
            extract_explicit_budget,
            recover_user_city_from_text,
        )
        from app.flight_engine.airports import get_airport_index

        idx = get_airport_index()
        assert (
            recover_user_city_from_text(
                "Find flights from Delhi to Mumbai on 2027-01-23", "MUM", idx, role="destination"
            )
            == "Mumbai"
        )
        assert (
            recover_user_city_from_text(
                "Search Reykjavik to Sydney on 2027-01-23", "REY", idx, role="origin"
            )
            == "Reykjavik"
        )
        assert (
            recover_user_city_from_text(
                "Flights from Sydney to Queenstown, NZ on 2027-01-23", "QFE", idx, role="destination"
            )
            == "Queenstown, NZ"
        )
        # Explicit IATA code typed by user MUST NOT be overridden
        assert (
            recover_user_city_from_text("Flights from DEL to BOM", "BOM", idx, role="destination")
            is None
        )
        assert extract_explicit_budget("under 2000 INR") == 2000.0
        assert extract_explicit_budget("under ₹15,000") == 15000.0
        assert extract_explicit_adults("Make it for 2 adults") == 2

        engine, _ = _make_engine(price=13477.0)
        sess = VoiceSession(session_id="sel_fn", engine=engine, mode="live")
        sess.execute_tool(
            "search_live_flights",
            {"origin": "DEL", "destination": "BOM", "departure_date": FUTURE_DEP},
            user_text=f"DEL to BOM on {FUTURE_DEP}",
        )
        # Selecting by flight number & airline string MUST succeed!
        bk = sess.execute_tool("get_booking_options", {"selection": "IndiGo 6E 201"})
        assert bk["status"] == "ok" and bk["direct_booking_available"] is True
