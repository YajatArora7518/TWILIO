"""Final stabilization regression tests for Failures A, B, C, round-trip, and WS validation."""

from __future__ import annotations

import json
from datetime import date, timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient

import app.main as main_mod
from app.flight_engine import GlobalFlightSearchEngine, SerpApiFlightClient
from app.flight_engine.guards import (
    extract_booking_selection,
    extract_origin_change,
    extract_stop_preference,
)
from app.flight_engine.handoff import BookingHandoffStore
from app.llm import VoiceSession

D1 = (date.today() + timedelta(days=30)).isoformat()
D2 = (date.today() + timedelta(days=35)).isoformat()
D_RET = (date.today() + timedelta(days=40)).isoformat()


def _make_engine(mode: str = "normal"):
    calls: list[dict[str, Any]] = []

    def handler(path: str, params: dict[str, Any], timeout: float):
        calls.append(dict(params))
        if params.get("booking_token"):
            if mode == "expired_token":
                return 400, {"error": "Invalid or expired booking_token"}
            return 200, {
                "selected_flights": [
                    {
                        "flights": [
                            {
                                "flight_number": "6E 1304",
                                "departure_airport": {"id": params.get("departure_id", "DEL").split(",")[0]},
                                "arrival_airport": {"id": params.get("arrival_id", "BKK").split(",")[0]},
                            }
                        ]
                    }
                ],
                "booking_options": [
                    {
                        "together": {
                            "book_with": "IndiGo",
                            "airline": True,
                            "price": 13188,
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
        arr = params.get("arrival_id", "BKK").split(",")[0]
        dt = params.get("outbound_date", D1)
        if params.get("departure_token"):
            return 200, {
                "best_flights": [
                    {
                        "flights": [
                            {
                                "departure_airport": {"id": arr, "time": f"{params.get('return_date', D_RET)} 18:00"},
                                "arrival_airport": {"id": dep, "time": f"{params.get('return_date', D_RET)} 22:00"},
                                "duration": 240,
                                "airline": "Air India",
                                "flight_number": "AI 333",
                                "travel_class": "Economy",
                            }
                        ],
                        "total_duration": 240,
                        "price": 28500,
                        "booking_token": "bk_rt_final",
                    }
                ],
                "other_flights": [],
            }
        is_rt = params.get("type") == "1"
        return 200, {
            "best_flights": [
                {
                    "flights": [
                        {
                            "departure_airport": {"id": dep, "time": f"{dt} 08:00"},
                            "arrival_airport": {"id": arr, "time": f"{dt} 13:30"},
                            "duration": 255,
                            "airline": "IndiGo",
                            "flight_number": "6E 1304",
                            "travel_class": "Economy",
                        }
                    ],
                    "total_duration": 255,
                    "price": 14000 if not is_rt else 28500,
                    "booking_token": None if (is_rt or mode == "missing_token") else "bk_6e_1304",
                    "departure_token": "dep_tok_1" if is_rt else None,
                },
                {
                    "flights": [
                        {
                            "departure_airport": {"id": dep, "time": f"{dt} 20:00"},
                            "arrival_airport": {"id": "KUL", "time": f"{dt} 01:00"},
                            "duration": 240,
                            "airline": "AirAsia",
                            "flight_number": "AK 204A",
                            "travel_class": "Economy",
                        },
                        {
                            "departure_airport": {"id": "KUL", "time": f"{dt} 03:00"},
                            "arrival_airport": {"id": arr, "time": f"{dt} 04:15"},
                            "duration": 75,
                            "airline": "AirAsia",
                            "flight_number": "AK 204B",
                            "travel_class": "Economy",
                        },
                    ],
                    "layovers": [{"id": "KUL", "duration": 120}],
                    "total_duration": 435,
                    "price": 11200 if not is_rt else 24500,
                    "booking_token": None if (is_rt or mode == "missing_token") else "bk_ak_204",
                    "departure_token": "dep_tok_2" if is_rt else None,
                },
            ],
            "other_flights": [],
        }

    eng = GlobalFlightSearchEngine(
        client=SerpApiFlightClient(
            api_key="test_final_0001",
            sync_transport=handler,
            max_retries=0,
            min_request_interval_seconds=0.0,
        )
    )
    return eng, calls


class TestFailureABCFixes:
    def test_failure_a_expired_missing_repeated_booking(self) -> None:
        # Expired booking token -> deterministic route (0 LLM, 0 search calls!)
        eng, calls = _make_engine(mode="expired_token")
        sess = VoiceSession(session_id="fa1", engine=eng, mode="live", handoff_store=BookingHandoffStore())
        sess.execute_tool(
            "search_live_flights",
            {"origin": "DEL", "destination": "BKK", "departure_date": D1, "max_stops": 0},
            user_text=f"DEL to BKK nonstop on {D1}",
        )
        assert len(calls) == 1
        reply = sess.chat("Give me the booking link for IndiGo 6E 1304")
        assert sess.last_turn_metrics["provider"] == "deterministic_route"
        assert "expired" in reply.lower()
        assert "fresh" in reply.lower()
        assert "/book/" not in reply
        assert len(calls) == 2  # 1 search + 1 booking_options (NO unnecessary re-search!)

        # Missing booking token
        eng2, calls2 = _make_engine(mode="missing_token")
        sess2 = VoiceSession(session_id="fa2", engine=eng2, mode="live")
        sess2.execute_tool(
            "search_live_flights",
            {"origin": "DEL", "destination": "BKK", "departure_date": D1},
            user_text=f"DEL to BKK on {D1}",
        )
        r_miss = sess2.chat("Give me the booking link for cheapest")
        assert "/book/" not in r_miss
        assert "booking_token" in r_miss.lower() or "unavailable" in r_miss.lower()
        assert len(calls2) == 1  # No wasted provider booking call when token missing!

        # Repeated valid booking request hits cache (0 duplicate API call!)
        eng3, calls3 = _make_engine(mode="normal")
        sess3 = VoiceSession(session_id="fa3", engine=eng3, mode="live", handoff_store=BookingHandoffStore())
        sess3.execute_tool(
            "search_live_flights",
            {"origin": "DEL", "destination": "BKK", "departure_date": D1, "max_stops": 0},
            user_text=f"DEL to BKK nonstop on {D1}",
        )
        b1 = sess3.chat("Give me the booking link for IndiGo 6E 1304")
        b2 = sess3.chat("Send me the booking link for IndiGo 6E 1304 again")
        assert "/book/" in b1 and "/book/" in b2
        assert len(calls3) == 2  # 1 search + 1 booking_options (2nd served from cache!)

    def test_failure_b_origin_change_preserves_all_and_handles_ambiguity(self) -> None:
        assert extract_origin_change("Change origin to Mumbai") == "Mumbai"
        assert extract_origin_change("Depart from Bengaluru instead") == "Bengaluru"
        assert extract_origin_change("Origin badal kar Kolkata karo") == "Kolkata"
        assert extract_origin_change("Change origin to Portland, Oregon") == "Portland, Oregon"

        eng, calls = _make_engine()
        sess = VoiceSession(session_id="fb1", engine=eng, mode="live")
        sess.execute_tool(
            "search_live_flights",
            {
                "origin": "DEL",
                "destination": "DXB",
                "departure_date": D1,
                "adults": 2,
                "max_stops": 0,
                "max_budget": 40000,
                "currency": "INR",
            },
            user_text=f"DEL to DXB on {D1} for 2 adults nonstop under 40000",
        )
        # Select flight first to verify stale selection is invalidated on origin change
        eng.sessions.get_or_create("fb1").select_offer(1)
        assert eng.sessions.get_or_create("fb1").selected_offer is not None

        reply = sess.chat("Change origin to Mumbai")
        us = eng.sessions.get_or_create("fb1")
        assert sess.last_turn_metrics["provider"] == "deterministic_route"
        assert us.current_request is not None
        assert us.current_request.destination == "DXB"
        assert us.current_request.departure_date.isoformat() == D1
        assert us.current_request.adults == 2
        assert us.current_request.max_stops == 0
        assert us.current_request.max_budget == 40000
        assert us.selected_offer is None  # stale selection cleared!
        assert us.last_search_result is not None
        assert us.last_search_result.resolved_origin.codes == ["BOM"]
        assert "BOM" in reply and "MUM" not in reply

        # Ambiguous origin change must ask for clarification without guessing
        r_amb = sess.chat("Change origin to Portland")
        assert "portland" in r_amb.lower() and ("pdx" in r_amb.lower() or "pwm" in r_amb.lower())

    @pytest.mark.parametrize(
        "utterance,expected",
        [
            ("nonstop only", ("set", 0)),
            ("direct flights only please", ("set", 0)),
            ("bina ruke flight", ("set", 0)),
            ("नॉनस्टॉप फ्लाइट", ("set", 0)),
            ("max 1 stop", ("set", 1)),
            ("connecting ok, up to 1 stop", ("set", 1)),
            ("1 stop or fewer", ("set", 1)),
            ("max 2 stops", ("set", 2)),
            ("Actually connecting flights are fine too", ("clear", None)),
            ("Any number of stops", ("clear", None)),
            ("halt chalega", ("clear", None)),
            ("स्टॉप चलेगा", ("clear", None)),
            ("कनेक्टिंग फ्लाइट ठीक है", ("clear", None)),
        ],
    )
    def test_failure_c_stop_preference_multilingual(self, utterance: str, expected: Any) -> None:
        assert extract_stop_preference(utterance) == expected

    def test_failure_c_clears_nonstop_in_session(self) -> None:
        eng, calls = _make_engine()
        sess = VoiceSession(session_id="fc1", engine=eng, mode="live")
        sess.execute_tool(
            "search_live_flights",
            {"origin": "DEL", "destination": "BKK", "departure_date": D1, "max_stops": 0},
            user_text=f"DEL to BKK nonstop on {D1}",
        )
        assert len(sess.last_search_results) == 1
        reply = sess.chat("Actually connecting flights are fine too")
        us = eng.sessions.get_or_create("fc1")
        assert us.current_request is not None and us.current_request.max_stops is None
        assert "AirAsia" in reply and "11,200" in reply

    def test_round_trip_clears_selected_outbound_on_change(self) -> None:
        eng, _ = _make_engine()
        sess = VoiceSession(session_id="rt_cl", engine=eng, mode="live")
        sess.execute_tool(
            "search_live_flights",
            {"origin": "DEL", "destination": "BKK", "departure_date": D1, "return_date": D_RET},
            user_text=f"Round trip DEL to BKK departing {D1} returning {D_RET}",
        )
        r_ret = sess.execute_tool("select_return_flights", {"selection": "1"})
        assert r_ret["is_return_leg"] is True
        us = eng.sessions.get_or_create("rt_cl")
        assert us.selected_outbound is not None

        # Changing outbound date clears stale selected_outbound!
        sess.execute_tool(
            "search_live_flights",
            {"departure_date": D2},
            user_text=f"Actually change departure to {D2}",
        )
        assert us.selected_outbound is None
        assert us.selected_offer is None


class TestWebSocketSecurityValidation:
    def test_malformed_json_nondict_and_oversized_prompt(self) -> None:
        client = TestClient(main_mod.app)
        with client.websocket_connect("/ws") as ws:
            def collect() -> str:
                parts: list[str] = []
                while True:
                    msg = json.loads(ws.receive_text())
                    if msg.get("type") == "text":
                        parts.append(msg.get("token", ""))
                        if msg.get("last"):
                            return "".join(parts).strip()

            ws.send_text("{not-json")
            assert "Invalid message format" in collect()

            ws.send_text(json.dumps(["array", "payload"]))
            assert "Invalid message payload" in collect()

            ws.send_text(json.dumps({"type": "prompt", "voicePrompt": "x" * 2500}))
            assert "under 2000 characters" in collect()

            # Socket stays healthy after invalid frames (must not reference nonexistent flights!)
            ws.send_text(json.dumps({"type": "dtmf", "digit": "0"}))
            reply0 = collect()
            assert "Sure, go ahead." in reply0
            assert "these flights" not in reply0.lower()
