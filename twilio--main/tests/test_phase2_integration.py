"""Phase 2 integration & regression tests for Gemini + GlobalFlightSearchEngine + FastAPI/WS.

All provider and LLM calls here are mocked so zero SerpApi or Gemini credits are spent.
"""

from __future__ import annotations

import asyncio
import json
import time
from datetime import date, timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

import app.main as main_mod
from app.flight_engine import (
    BookingOption,
    BookingRequestSpec,
    GlobalFlightSearchEngine,
    SerpApiFlightClient,
)
from app.flight_engine.handoff import BookingHandoffStore
from app.llm import VoiceSession

FUTURE_DEP = (date.today() + timedelta(days=35)).isoformat()
FUTURE_DEP_2 = (date.today() + timedelta(days=37)).isoformat()
FUTURE_RET = (date.today() + timedelta(days=42)).isoformat()


def _flight(
    *,
    fno: str,
    airline: str,
    dep: str,
    arr: str,
    dep_time: str,
    arr_time: str,
    duration: int,
    price: float,
    layover: tuple[str, str, int] | None = None,
    booking_token: str | None = "bk_tok_secret_value",
    departure_token: str | None = None,
) -> dict[str, Any]:
    if layover is None:
        segments = [
            {
                "departure_airport": {"id": dep, "time": dep_time},
                "arrival_airport": {"id": arr, "time": arr_time},
                "duration": duration,
                "airline": airline,
                "flight_number": fno,
                "travel_class": "Economy",
                "extensions": ["1 free carry-on"],
            }
        ]
        layovers = []
    else:
        mid, mid_t, lay_d = layover
        s1 = max(30, (duration - lay_d) // 2)
        s2 = max(30, duration - lay_d - s1)
        segments = [
            {
                "departure_airport": {"id": dep, "time": dep_time},
                "arrival_airport": {"id": mid, "time": mid_t},
                "duration": s1,
                "airline": airline,
                "flight_number": f"{fno}A",
                "travel_class": "Economy",
            },
            {
                "departure_airport": {"id": mid, "time": mid_t},
                "arrival_airport": {"id": arr, "time": arr_time},
                "duration": s2,
                "airline": airline,
                "flight_number": f"{fno}B",
                "travel_class": "Economy",
            },
        ]
        layovers = [{"id": mid, "duration": lay_d}]
    out: dict[str, Any] = {
        "flights": segments,
        "layovers": layovers,
        "total_duration": duration,
        "price": price,
    }
    if booking_token:
        out["booking_token"] = booking_token
    if departure_token:
        out["departure_token"] = departure_token
    return out


def _make_engine(
    handler=None,
) -> tuple[GlobalFlightSearchEngine, list[dict[str, Any]]]:
    calls: list[dict[str, Any]] = []

    def default_handler(path: str, params: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any]]:
        if params.get("booking_token"):
            return 200, {
                "selected_flights": [
                    {
                        "flights": [
                            {
                                "flight_number": "6E 201",
                                "departure_airport": {"id": "DEL"},
                                "arrival_airport": {"id": "BOM"},
                            }
                        ]
                    }
                ],
                "booking_options": [
                    {
                        "together": {
                            "book_with": "IndiGo",
                            "airline": True,
                            "price": 5100,
                            "baggage_prices": ["1 free carry-on", "15kg checked bag"],
                            "booking_request": {
                                "url": "https://www.google.com/travel/clk/f",
                                "post_data": "u=abc123&p=xyz789",
                            },
                        }
                    }
                ],
                "search_metadata": {"google_flights_url": "https://www.google.com/travel/flights?q=DEL+BOM"},
            }
        dep = params.get("departure_id", "DEL").split(",")[0]
        arr = params.get("arrival_id", "BOM").split(",")[0]
        dt = params.get("outbound_date", FUTURE_DEP)
        if params.get("departure_token"):
            return 200, {
                "best_flights": [
                    _flight(
                        fno="BA 143",
                        airline="British Airways",
                        dep=arr,
                        arr=dep,
                        dep_time=f"{params['return_date']} 20:00",
                        arr_time=f"{params['return_date']} 09:30",
                        duration=510,
                        price=58000,
                        booking_token="bk_rt_final",
                    )
                ],
                "other_flights": [],
            }
        if params.get("type") == "1":
            return 200, {
                "best_flights": [
                    _flight(
                        fno="BA 142",
                        airline="British Airways",
                        dep=dep,
                        arr=arr,
                        dep_time=f"{dt} 03:00",
                        arr_time=f"{dt} 08:00",
                        duration=570,
                        price=58000,
                        booking_token=None,
                        departure_token="dep_tok_123",
                    )
                ],
                "other_flights": [],
            }
        return 200, {
            "search_metadata": {"google_flights_url": f"https://www.google.com/travel/flights?q={dep}+{arr}"},
            "best_flights": [
                _flight(
                    fno="6E 201",
                    airline="IndiGo",
                    dep=dep,
                    arr=arr,
                    dep_time=f"{dt} 07:30",
                    arr_time=f"{dt} 09:45",
                    duration=135,
                    price=5200,
                    booking_token="bk_6e_201",
                ),
                _flight(
                    fno="AI 805",
                    airline="Air India",
                    dep=dep,
                    arr=arr,
                    dep_time=f"{dt} 18:15",
                    arr_time=f"{dt} 20:25",
                    duration=130,
                    price=6400,
                    booking_token="bk_ai_805",
                ),
            ],
            "other_flights": [
                _flight(
                    fno="QP 112",
                    airline="Akasa Air",
                    dep=dep,
                    arr=arr,
                    dep_time=f"{dt} 19:00",
                    arr_time=f"{dt} 23:10",
                    duration=250,
                    price=4100,
                    layover=("AMD", f"{dt} 20:30", 80),
                    booking_token="bk_qp_112",
                ),
            ],
        }

    def sync_t(path: str, params: dict[str, Any], timeout: float):
        calls.append(dict(params))
        return (handler or default_handler)(path, params, timeout)

    async def async_t(path: str, params: dict[str, Any], timeout: float):
        calls.append(dict(params))
        return (handler or default_handler)(path, params, timeout)

    client = SerpApiFlightClient(
        api_key="test_serp_secret_key_0001",
        sync_transport=sync_t,
        async_transport=async_t,
        min_request_interval_seconds=0.0,
    )
    return GlobalFlightSearchEngine(client=client), calls


# ---------------------------------------------------------------------------
# 1. Booking handoff store & HTML interstitial
# ---------------------------------------------------------------------------


class TestBookingHandoff:
    def test_post_round_trip_and_security_headers(self, monkeypatch) -> None:
        store = BookingHandoffStore(ttl_seconds=300)
        monkeypatch.setattr(main_mod, "handoff_store", store)
        rec = store.create(
            owner_session_id="s1",
            option=BookingOption(book_with="IndiGo", is_airline=True, price=5100.0, currency="INR"),
            request_spec=BookingRequestSpec(
                method="POST",
                url="https://www.google.com/travel/clk/f",
                post_data="u=abc123&p=xyz789",
            ),
            route_label="DEL -> BOM",
            fallback_search_url="https://www.google.com/travel/flights",
        )
        client = TestClient(main_mod.app)
        resp = client.get(f"/book/{rec.handoff_id}")
        assert resp.status_code == 200
        assert "no-store" in resp.headers.get("cache-control", "")
        assert resp.headers.get("referrer-policy") == "no-referrer"
        assert resp.headers.get("x-content-type-options") == "nosniff"
        assert 'method="POST"' in resp.text
        assert "No ticket is purchased automatically" in resp.text
        assert 'name="u" value="abc123"' in resp.text
        assert "onload=" not in resp.text.lower()  # no auto-submit!

    def test_post_non_roundtrip_warns_and_shows_fallback(self, monkeypatch) -> None:
        store = BookingHandoffStore(ttl_seconds=300)
        monkeypatch.setattr(main_mod, "handoff_store", store)
        # Raw payload with unescaped chars whose urlencode(parse_qsl(...)) differs
        rec = store.create(
            owner_session_id="s1",
            option=BookingOption(book_with="OTA Test", is_airline=False, price=14000.0, currency="INR"),
            request_spec=BookingRequestSpec(
                method="POST",
                url="https://www.google.com/travel/clk/f",
                post_data="f.rw=raw:value/with/slashes",
            ),
            route_label="DEL -> BKK",
            fallback_search_url="https://www.google.com/travel/flights?q=DEL+BKK",
        )
        assert rec.exact_form_fields is None
        resp = TestClient(main_mod.app).get(f"/book/{rec.handoff_id}")
        assert resp.status_code == 200
        assert "raw POST payload" in resp.text
        assert "Fallback" in resp.text
        assert 'method="POST"' not in resp.text

    def test_get_link_404_and_410_expired(self, monkeypatch) -> None:
        store = BookingHandoffStore(ttl_seconds=30)
        monkeypatch.setattr(main_mod, "handoff_store", store)
        rec_get = store.create(
            owner_session_id="s1",
            option=BookingOption(book_with="Airline GET", is_airline=True, price=9000.0, currency="INR"),
            request_spec=BookingRequestSpec(method="GET", url="https://airline.example/checkout?id=1"),
            route_label="DEL -> BKK",
        )
        client = TestClient(main_mod.app)
        assert client.get(f"/book/{rec_get.handoff_id}").status_code == 200
        assert "https://airline.example/checkout?id=1" in client.get(f"/book/{rec_get.handoff_id}").text
        assert client.get("/book/nonexistent_id").status_code == 404

        # Force expiry
        expired_rec = rec_get.model_copy(update={"expires_at_epoch": time.time() - 5})
        store._records[rec_get.handoff_id] = expired_rec
        assert client.get(f"/book/{rec_get.handoff_id}").status_code == 410


# ---------------------------------------------------------------------------
# 2. VoiceSession live tools, memory, errors, mock mode, and isolation
# ---------------------------------------------------------------------------


class TestVoiceSessionLiveIntegration:
    def test_memory_filters_budget_passengers_and_cache_reuse(self) -> None:
        engine, calls = _make_engine()
        store = BookingHandoffStore()
        session = VoiceSession(
            session_id="u_alice", engine=engine, handoff_store=store, mode="live"
        )

        # Domestic search
        r1 = session.execute_tool(
            "search_live_flights",
            {"origin": "Delhi", "destination": "Mumbai", "departure_date": FUTURE_DEP},
        )
        assert r1["status"] == "ok"
        assert r1["mode"] == "live"
        assert r1["matching_count"] == 3
        assert "Akasa Air" in r1["ranking_guardrails"]["cheapest"]
        assert "Air India" in r1["ranking_guardrails"]["fastest"]
        assert len(calls) == 1

        # Morning filter (05:00 - 11:59) -> reuses cache (0 extra API calls!)
        r_morn = session.execute_tool(
            "search_live_flights",
            {"departure_time_from": "05:00", "departure_time_to": "11:59"},
        )
        assert r_morn["matching_count"] == 1
        assert r_morn["offers"][0]["airline"] == "IndiGo"
        assert r_morn["cache_hit"] is True
        assert len(calls) == 1

        # Evening filter + clear previous morning window -> reuses cache!
        r_eve = session.execute_tool(
            "search_live_flights",
            {"departure_time_from": "17:00", "departure_time_to": "21:59"},
        )
        assert {o["airline"] for o in r_eve["offers"]} == {"Air India", "Akasa Air"}
        assert len(calls) == 1

        # Nonstop filter + budget change -> reuses cache!
        r_ns = session.execute_tool(
            "search_live_flights", {"max_stops": 0, "max_budget": 7000}
        )
        assert [o["airline"] for o in r_ns["offers"]] == ["Air India"]
        assert len(calls) == 1

        # Remove stops & time filters via clear_fields -> reuses cache!
        r_all = session.execute_tool(
            "search_live_flights",
            {
                "clear_fields": [
                    "max_stops",
                    "departure_time_from",
                    "departure_time_to",
                ]
            },
        )
        assert r_all["matching_count"] == 3
        assert len(calls) == 1

        # Passenger count change MUST hit SerpApi again while preserving route/date!
        r_pax = session.execute_tool("search_live_flights", {"adults": 2})
        assert r_pax["active_criteria"]["origin"] == "Delhi"
        assert r_pax["active_criteria"]["adults"] == 2
        assert r_pax["cache_hit"] is False
        assert len(calls) == 2

    def test_booking_options_uses_handoff_and_hides_raw_tokens(self) -> None:
        engine, calls = _make_engine()
        store = BookingHandoffStore()
        session = VoiceSession(
            session_id="u_book",
            engine=engine,
            handoff_store=store,
            public_base_url="http://localhost:8000",
            mode="live",
        )
        session.execute_tool(
            "search_live_flights",
            {"origin": "Delhi", "destination": "Mumbai", "departure_date": FUTURE_DEP},
        )
        bk = session.execute_tool("get_booking_options", {"selection": "1"})
        assert bk["status"] == "ok"
        assert bk["itinerary_verified"] is True
        assert bk["direct_booking_available"] is True
        assert bk["price_changed"] is True
        opt = bk["verified_partner_options"][0]
        assert opt["link_kind"] == "secure_handoff_interstitial"
        assert opt["url"].startswith("http://localhost:8000/book/")
        assert bk["fallback_search_url"] is not None
        assert "NOT a direct airline booking link" in bk["fallback_notice"]
        # Raw tokens & post_data MUST NOT leak into LLM tool output!
        dumped = json.dumps(bk)
        assert "bk_6e_201" not in dumped
        assert "u=abc123" not in dumped
        assert len(calls) == 2

    def test_ambiguous_location_and_round_trip_return_leg(self) -> None:
        engine, _ = _make_engine()
        session = VoiceSession(session_id="u_amb", engine=engine, mode="live")

        res_amb = session.execute_tool(
            "search_live_flights",
            {"origin": "Delhi", "destination": "Thailand", "departure_date": FUTURE_DEP},
        )
        assert res_amb["status"] == "needs_clarification"
        assert "Thailand" in res_amb["clarification_question"]
        assert len(res_amb["candidates"]) >= 2

        # Round-trip flow with departure_token
        r_out = session.execute_tool(
            "search_live_flights",
            {
                "origin": "Delhi",
                "destination": "London",
                "departure_date": FUTURE_DEP,
                "return_date": FUTURE_RET,
            },
        )
        assert r_out["status"] == "ok"
        assert r_out["offers"][0]["has_departure_token"] is True

        r_ret = session.execute_tool("select_return_flights", {"selection": "1"})
        assert r_ret["status"] == "ok"
        assert r_ret["is_return_leg"] is True
        assert r_ret["offers"][0]["has_booking_token"] is True

    def test_quota_error_never_falls_back_to_mock_and_redacts_secret(self) -> None:
        secret = "test_serp_secret_key_0001"

        def quota_fail(path: str, params: dict[str, Any], timeout: float):
            return 429, {"error": f"Your account has run out of searches ({secret})"}

        engine, _ = _make_engine(handler=quota_fail)
        session = VoiceSession(session_id="u_err", engine=engine, mode="live")
        res = session.execute_tool(
            "search_live_flights",
            {"origin": "Delhi", "destination": "Mumbai", "departure_date": FUTURE_DEP},
        )
        assert res["status"] == "provider_error"
        assert res["error_code"] == "quota_exhausted"
        assert secret not in json.dumps(res)
        assert "offers" not in res  # NO mock fallback!

    def test_cross_session_isolation_and_mock_mode(self) -> None:
        engine, _ = _make_engine()
        alice = VoiceSession(session_id="alice", engine=engine, mode="live")
        bob = VoiceSession(session_id="bob", engine=engine, mode="live")

        alice.execute_tool(
            "search_live_flights",
            {"origin": "DEL", "destination": "BOM", "departure_date": FUTURE_DEP, "max_stops": 0},
        )
        bob.execute_tool(
            "search_live_flights",
            {"origin": "JFK", "destination": "CDG", "departure_date": FUTURE_DEP_2, "currency": "USD"},
        )
        assert alice.last_search_results[0]["origin_airport"] == "DEL"
        assert bob.last_search_results[0]["origin_airport"] == "JFK"
        assert bob.last_search_results[0]["currency"] == "USD"

        alice.execute_tool("reset_flight_search", {})
        assert alice.last_search_results == []
        assert len(bob.last_search_results) > 0

        # Explicit mock mode check
        mock_sess = VoiceSession(session_id="mock_u", engine=engine, mode="mock")
        mock_res = mock_sess.execute_tool(
            "search_mock_flights",
            {"origin": "Delhi", "dest": "Mumbai", "date": "2026-12-24"},
        )
        assert mock_res["mode"] == "mock_testing_only"

    def test_gemini_async_tool_loop_and_multilingual_prompt(self, monkeypatch) -> None:
        monkeypatch.setenv("LLM_MODEL", "gemini-3.5-flash-lite")
        engine, _ = _make_engine()
        session = VoiceSession(
            session_id="u_llm", engine=engine, mode="live", enable_deterministic_replies=False
        )
        sys_prompt = session.messages[0]["content"]
        assert "Hindi" in sys_prompt and "Hinglish" in sys_prompt and "English" in sys_prompt

        step = {"n": 0}

        class FakeCompletions:
            async def create(self, **kwargs):
                step["n"] += 1
                if step["n"] == 1:
                    tc = SimpleNamespace(
                        id="call_1",
                        type="function",
                        function=SimpleNamespace(
                            name="search_live_flights",
                            arguments=json.dumps(
                                {
                                    "origin": "Delhi",
                                    "destination": "Mumbai",
                                    "departure_date": FUTURE_DEP,
                                    "max_stops": 0,
                                }
                            ),
                        ),
                        model_dump=lambda exclude_none=True: {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "search_live_flights",
                                "arguments": json.dumps(
                                    {
                                        "origin": "Delhi",
                                        "destination": "Mumbai",
                                        "departure_date": FUTURE_DEP,
                                        "max_stops": 0,
                                    }
                                ),
                            },
                        },
                    )
                    msg = SimpleNamespace(
                        role="assistant",
                        content=None,
                        tool_calls=[tc],
                        model_dump=lambda exclude_none=True: {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    **tc.model_dump(),
                                    "extra_content": {"google": {"thought_signature": "sig_test_123"}},
                                }
                            ],
                        },
                    )
                else:
                    # Regression check: Gemini thought_signature / extra_content MUST be preserved!
                    assistant_tool_msg = next(m for m in kwargs["messages"] if m.get("tool_calls"))
                    assert assistant_tool_msg["tool_calls"][0]["extra_content"]["google"]["thought_signature"] == "sig_test_123"
                    msg = SimpleNamespace(
                        role="assistant",
                        content="DEL se BOM ki sabse sasti nonstop matching flight IndiGo 6E 201 hai (INR 5,200).",
                        tool_calls=None,
                    )
                return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
        reply = asyncio.run(
            session.achat(f"Delhi se Mumbai {FUTURE_DEP} nonstop flights dikhao", client=fake_client)
        )
        assert "IndiGo 6E 201" in reply
        assert len(session.last_search_results) == 2


# ---------------------------------------------------------------------------
# 3. FastAPI HTTP & WebSocket integration tests
# ---------------------------------------------------------------------------


class TestFastApiAndWebSocket:
    def test_existing_routes_and_engine_status_intact(self) -> None:
        client = TestClient(main_mod.app)
        assert client.get("/").status_code == 200
        assert client.get("/health").status_code == 200
        assert client.get("/api/flights").status_code == 200
        assert client.get("/api/bookings").status_code == 200
        assert client.get("/api/sms-log").status_code == 200
        status = client.get("/api/engine/status")
        assert status.status_code == 200
        data = status.json()
        assert data["mode"] in ("live", "mock")
        assert data["airports_loaded"] > 7000
        assert "api_key" not in json.dumps(data).lower()
        twiml = client.post("/twiml")
        assert twiml.status_code == 200
        assert "<ConversationRelay" in twiml.text

    def test_websocket_prompt_dtmf_and_session_isolation(self, monkeypatch) -> None:
        async def fake_achat_stream(self: VoiceSession, user_text: str, **kwargs):
            if not self.last_search_results:
                self.last_search_results = [
                    {
                        "airline": "IndiGo",
                        "flight_id": "6E 201",
                        "origin_airport": "DEL",
                        "dest_airport": "BOM",
                        "departure_local": f"{FUTURE_DEP} 07:30",
                        "currency": "INR",
                        "price": 5200,
                    }
                ]
            yield f"[{self.session_id}] "
            yield user_text

        monkeypatch.setattr(VoiceSession, "achat_stream", fake_achat_stream)

        def collect_turn(ws) -> str:
            parts: list[str] = []
            while True:
                msg = json.loads(ws.receive_text())
                if msg.get("type") == "text":
                    parts.append(msg.get("token", ""))
                    if msg.get("last"):
                        return "".join(parts).strip()

        client = TestClient(main_mod.app)
        with client.websocket_connect("/ws") as ws1, client.websocket_connect("/ws") as ws2:
            ws1.send_text(json.dumps({"type": "setup", "callSid": "sess_A", "from": "+911"}))
            ws2.send_text(json.dumps({"type": "setup", "callSid": "sess_B", "from": "+912"}))

            ws1.send_text(json.dumps({"type": "prompt", "voicePrompt": "DEL to BOM"}))
            assert "[sess_A] DEL to BOM" in collect_turn(ws1)

            ws2.send_text(json.dumps({"type": "prompt", "voicePrompt": "JFK to CDG"}))
            assert "[sess_B] JFK to CDG" in collect_turn(ws2)

            ws1.send_text(json.dumps({"type": "dtmf", "digit": "1"}))
            dtmf_reply = collect_turn(ws1)
            assert "[sess_A]" in dtmf_reply and "6E 201" in dtmf_reply

            ws1.send_text(json.dumps({"type": "dtmf", "digit": "0"}))
            assert "What would you like to know" in collect_turn(ws1)

            ws1.send_text(json.dumps({"type": "interrupt", "utteranceUntilInterrupt": "stop"}))
