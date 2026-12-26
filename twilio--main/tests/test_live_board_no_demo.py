"""Automated regression tests verifying ZERO demo flights & real SerpApi Live Flight Search."""

from __future__ import annotations

import json
import sqlite3
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

import app.main as main_mod
from app.flight_engine.client import SerpApiFlightClient
from app.flight_engine.exceptions import NetworkError, QuotaExhaustedError, RequestTimeoutError
from app.flight_engine.live_board import EMPTY_FLIGHTS_MESSAGE, LiveFlightBoard
from app.flight_engine.service import GlobalFlightSearchEngine
from app.flights import get_live_flight_status
from app.llm import VoiceSession
from app.seed import init_db

FUTURE_DATE = (date.today() + timedelta(days=30)).isoformat()
PAST_DATE = (date.today() - timedelta(days=10)).isoformat()


def _sample_google_flights_payload() -> dict[str, Any]:
    return {
        "search_metadata": {
            "id": "test_search_001",
            "google_flights_url": "https://www.google.com/travel/flights?q=DEL+BOM",
        },
        "best_flights": [
            {
                "flights": [
                    {
                        "airline": "IndiGo",
                        "airline_logo": "https://www.gstatic.com/flights/airline_logos/70px/6E.png",
                        "flight_number": "6E 201",
                        "travel_class": "Economy",
                        "departure_airport": {"id": "DEL", "name": "Indira Gandhi", "time": f"{FUTURE_DATE} 07:00"},
                        "arrival_airport": {"id": "BOM", "name": "Chhatrapati Shivaji", "time": f"{FUTURE_DATE} 09:15"},
                        "duration": 135,
                    }
                ],
                "total_duration": 135,
                "price": 5420,
                "booking_token": "tok_direct_secret_123",
            }
        ],
        "other_flights": [
            {
                "flights": [
                    {
                        "airline": "Air India",
                        "flight_number": "AI 471",
                        "travel_class": "Economy",
                        "departure_airport": {"id": "DEL", "name": "Indira Gandhi", "time": f"{FUTURE_DATE} 10:00"},
                        "arrival_airport": {"id": "AMD", "name": "Ahmedabad", "time": f"{FUTURE_DATE} 11:30"},
                        "duration": 90,
                    },
                    {
                        "airline": "Air India",
                        "flight_number": "AI 614",
                        "travel_class": "Economy",
                        "departure_airport": {"id": "AMD", "name": "Ahmedabad", "time": f"{FUTURE_DATE} 13:00"},
                        "arrival_airport": {"id": "BOM", "name": "Chhatrapati Shivaji", "time": f"{FUTURE_DATE} 14:20"},
                        "duration": 80,
                    },
                ],
                "layovers": [{"id": "AMD", "name": "Ahmedabad", "duration": 90}],
                "total_duration": 260,
                "price": 4390,
                "booking_token": "tok_1stop_secret_456",
            }
        ],
    }


def _make_engine_and_counter(async_fn=None, sync_fn=None):
    calls = {"count": 0}

    async def _atr(path, params, timeout):
        calls["count"] += 1
        if async_fn is not None:
            return await async_fn(path, params, timeout)
        return 200, _sample_google_flights_payload()

    def _str(path, params, timeout):
        calls["count"] += 1
        if sync_fn is not None:
            return sync_fn(path, params, timeout)
        return 200, _sample_google_flights_payload()

    client = SerpApiFlightClient(
        api_key="test_key_for_unit_tests_only",
        async_transport=_atr,
        sync_transport=_str,
        max_retries=0,
        min_request_interval_seconds=0.0,
    )
    return GlobalFlightSearchEngine(client=client), calls


def test_seed_init_db_does_not_insert_demo_flights_by_default(tmp_path: Path) -> None:
    db = tmp_path / "clean.db"
    count = init_db(db_path=db)
    assert count == 0
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM flights").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM bookings").fetchone()[0] == 0


def test_live_flight_status_never_silently_returns_mock(monkeypatch) -> None:
    monkeypatch.delenv("AVIATIONSTACK_API_KEY", raising=False)
    res = get_live_flight_status("6E-201")
    assert res["source"] == "unavailable"
    assert res["status"] == "unavailable"
    assert "departure_gate" not in res


def test_initial_api_flights_is_empty_with_zero_demo_data(monkeypatch) -> None:
    fresh_board = LiveFlightBoard()
    monkeypatch.setattr(main_mod, "live_board", fresh_board)
    client = TestClient(main_mod.app)
    r = client.get("/api/flights")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "empty"
    assert body["count"] == 0
    assert body["flights"] == []
    assert body["message"] == EMPTY_FLIGHTS_MESSAGE

    html = client.get("/").text
    assert "Live Flight Search" in html
    assert "Seats Left" not in html
    assert "Available Flights" not in html


def test_dashboard_search_sorting_filtering_and_zero_extra_credits(monkeypatch) -> None:
    eng, calls = _make_engine_and_counter()
    board = LiveFlightBoard()
    monkeypatch.setattr(main_mod, "flight_engine", eng)
    monkeypatch.setattr(main_mod, "live_board", board)
    monkeypatch.delenv("ADMIN_API_TOKEN", raising=False)

    client = TestClient(main_mod.app)
    r = client.post("/api/flights/search", json={
        "origin": "Delhi",
        "destination": "Mumbai",
        "departure_date": FUTURE_DATE,
        "adults": 1,
        "cabin_class": "economy",
        "direct_only": False,
        "sort_by": "best",
        "currency": "INR",
    })
    assert r.status_code == 200
    assert calls["count"] == 1
    data = r.json()
    assert data["count"] == 2
    assert data["search_channel"] == "dashboard"
    assert data["data_source"] == "Google Flights via SerpApi"
    blob = json.dumps(data)
    assert "seats_left" not in blob
    assert "tok_direct_secret_123" not in blob  # raw booking tokens never exposed!

    # Local sorting & filtering MUST consume ZERO additional API calls!
    r_cheap = client.get("/api/flights?sort_by=cheapest")
    assert r_cheap.status_code == 200
    assert r_cheap.json()["flights"][0]["price"] == 4390
    assert calls["count"] == 1

    r_fast = client.get("/api/flights?sort_by=fastest")
    assert r_fast.json()["flights"][0]["total_duration_minutes"] == 135
    assert calls["count"] == 1

    r_dir = client.get("/api/flights?direct_only=true")
    assert r_dir.json()["count"] == 1
    assert r_dir.json()["flights"][0]["stops"] == 0
    assert calls["count"] == 1


def test_error_states_never_fabricate_or_return_demo_flights(monkeypatch) -> None:
    board = LiveFlightBoard()
    monkeypatch.setattr(main_mod, "live_board", board)
    monkeypatch.delenv("ADMIN_API_TOKEN", raising=False)

    # Past date -> 400
    client = TestClient(main_mod.app)
    r_past = client.post("/api/flights/search", json={
        "origin": "DEL", "destination": "BOM", "departure_date": PAST_DATE,
    })
    assert r_past.status_code == 400
    assert r_past.json()["flights"] == []

    # Ambiguous country -> 409
    r_amb = client.post("/api/flights/search", json={
        "origin": "DEL", "destination": "Thailand", "departure_date": FUTURE_DATE,
    })
    assert r_amb.status_code == 409
    assert r_amb.json()["error_code"] == "ambiguous_location"

    # Exhausted quota -> 429
    async def q_fail(path, params, timeout):
        return 429, {"error": "Your account has run out of searches."}

    eng_q, _ = _make_engine_and_counter(async_fn=q_fail)
    monkeypatch.setattr(main_mod, "flight_engine", eng_q)
    r_q = client.post("/api/flights/search", json={
        "origin": "DEL", "destination": "BOM", "departure_date": FUTURE_DATE,
    })
    assert r_q.status_code == 429
    assert r_q.json()["error_code"] == "quota_exhausted"
    assert r_q.json()["flights"] == []

    # Timeout -> 504
    async def t_fail(path, params, timeout):
        raise RequestTimeoutError("Timed out")

    eng_t, _ = _make_engine_and_counter(async_fn=t_fail)
    monkeypatch.setattr(main_mod, "flight_engine", eng_t)
    r_t = client.post("/api/flights/search", json={
        "origin": "DEL", "destination": "BOM", "departure_date": FUTURE_DATE,
    })
    assert r_t.status_code == 504
    assert r_t.json()["error_code"] == "timeout"

    # Network failure -> 502
    async def n_fail(path, params, timeout):
        raise NetworkError("Connection reset")

    eng_n, _ = _make_engine_and_counter(async_fn=n_fail)
    monkeypatch.setattr(main_mod, "flight_engine", eng_n)
    r_n = client.post("/api/flights/search", json={
        "origin": "DEL", "destination": "BOM", "departure_date": FUTURE_DATE,
    })
    assert r_n.status_code == 502
    assert r_n.json()["error_code"] == "network_error"


def test_voice_search_syncs_to_live_board_without_caller_pii(monkeypatch) -> None:
    eng, _ = _make_engine_and_counter()
    board = LiveFlightBoard()
    sess = VoiceSession(
        caller_phone="+919876543210",
        session_id="CA_PRIVATE_SESSION_XYZ",
        engine=eng,
        mode="live",
        on_search_result=lambda res, ch: board.publish(res, channel=ch),
    )
    sess.execute_tool("search_live_flights", {
        "origin": "DEL", "destination": "BOM", "departure_date": FUTURE_DATE,
    })
    monkeypatch.setattr(main_mod, "live_board", board)
    client = TestClient(main_mod.app)
    # New browser tab without include_voice MUST NOT see caller's private search!
    r_iso = client.get("/api/flights?session_id=new_tab_xyz")
    assert r_iso.status_code == 200
    assert r_iso.json()["count"] == 0
    assert r_iso.json()["status"] == "empty"

    # Authorized sync opt-in sees voice results without caller PII.
    r = client.get("/api/flights?include_voice=true&session_id=new_tab_xyz")
    assert r.status_code == 200
    body = r.json()
    assert body["search_channel"] == "voice"
    assert body["count"] == 2
    blob = json.dumps(body)
    assert "+919876543210" not in blob
    assert "CA_PRIVATE_SESSION_XYZ" not in blob


def test_booking_options_endpoint_distinguishes_handoff_from_confirmed_booking(monkeypatch) -> None:
    async def handler(path, params, timeout):
        if params.get("booking_token"):
            return 200, {
                "selected_flights": [{"flights": _sample_google_flights_payload()["best_flights"][0]["flights"]}],
                "booking_options": [{
                    "together": {
                        "book_with": "IndiGo",
                        "airline": True,
                        "price": 5420,
                        "booking_request": {"url": "https://www.goindigo.in/book?ref=ok"},
                    }
                }],
            }
        return 200, _sample_google_flights_payload()

    eng, _ = _make_engine_and_counter(async_fn=handler)
    board = LiveFlightBoard()
    monkeypatch.setattr(main_mod, "flight_engine", eng)
    monkeypatch.setattr(main_mod, "live_board", board)
    monkeypatch.delenv("ADMIN_API_TOKEN", raising=False)

    client = TestClient(main_mod.app)
    s = client.post("/api/flights/search", json={
        "origin": "DEL", "destination": "BOM", "departure_date": FUTURE_DATE,
    }).json()
    offer_id = s["flights"][0]["offer_id"]
    bk = client.post("/api/flights/booking-options", json={"offer_id": offer_id})
    assert bk.status_code == 200
    bkj = bk.json()
    assert bkj["is_confirmed_booking"] is False
    assert "NOT confirmed" in bkj["disclaimer"]
    assert bkj["booking_options"][0]["handoff_url"].startswith("http")
