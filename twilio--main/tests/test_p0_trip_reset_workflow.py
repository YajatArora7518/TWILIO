"""Comprehensive tests for Final P0 Refinement: One-Way/Round-Trip, Reset, Session Isolation, Autocomplete & Booking."""

from __future__ import annotations

import asyncio
import json
from datetime import date, timedelta
from typing import Any

from fastapi.testclient import TestClient

import app.main as main_mod
from app.flight_engine.client import SerpApiFlightClient
from app.flight_engine.live_board import LiveFlightBoard
from app.flight_engine.service import GlobalFlightSearchEngine

DEP = (date.today() + timedelta(days=20)).isoformat()
RET = (date.today() + timedelta(days=27)).isoformat()


def _outbound_payload(trip_round: bool = False) -> dict[str, Any]:
    offer = {
        "flights": [
            {
                "airline": "IndiGo",
                "airline_logo": "https://www.gstatic.com/flights/airline_logos/70px/6E.png",
                "flight_number": "6E 201",
                "travel_class": "Economy",
                "departure_airport": {"id": "DEL", "time": f"{DEP} 07:00"},
                "arrival_airport": {"id": "BOM", "time": f"{DEP} 09:15"},
                "duration": 135,
            }
        ],
        "total_duration": 135,
        "price": 11200 if trip_round else 5600,
    }
    if trip_round:
        offer["departure_token"] = "dep_tok_outbound_123"
    else:
        offer["booking_token"] = "bk_tok_oneway_123"
    return {"best_flights": [offer], "other_flights": [], "search_metadata": {"google_flights_url": "https://www.google.com/travel/flights"}}


def _return_payload() -> dict[str, Any]:
    return {
        "best_flights": [
            {
                "flights": [
                    {
                        "airline": "IndiGo",
                        "flight_number": "6E 208",
                        "travel_class": "Economy",
                        "departure_airport": {"id": "BOM", "time": f"{RET} 18:00"},
                        "arrival_airport": {"id": "DEL", "time": f"{RET} 20:20"},
                        "duration": 140,
                    }
                ],
                "total_duration": 140,
                "price": 11200,
                "booking_token": "bk_tok_roundtrip_999",
            }
        ],
        "other_flights": [],
    }


def _booking_payload(price: int = 5600) -> dict[str, Any]:
    return {
        "selected_flights": [{"flights": _outbound_payload()["best_flights"][0]["flights"]}],
        "booking_options": [
            {
                "together": {
                    "book_with": "IndiGo",
                    "airline": True,
                    "price": price,
                    "booking_request": {"url": "https://www.goindigo.in/checkout?ok=1"},
                }
            }
        ],
    }


def _make_engine(seen_params: list[dict[str, Any]] | None = None):
    calls = {"n": 0}

    async def handler(path, params, timeout):
        calls["n"] += 1
        if seen_params is not None:
            seen_params.append(dict(params))
        if params.get("booking_token"):
            p = 11200 if params["booking_token"] == "bk_tok_roundtrip_999" else 5600
            return 200, _booking_payload(p)
        if params.get("departure_token"):
            return 200, _return_payload()
        is_rt = params.get("type") == "1"
        return 200, _outbound_payload(trip_round=is_rt)

    client = SerpApiFlightClient(
        api_key="unit_test_key_only",
        async_transport=handler,
        max_retries=0,
        min_request_interval_seconds=0.0,
    )
    return GlobalFlightSearchEngine(client=client), calls


def test_one_way_does_not_send_return_date_and_allows_direct_booking(monkeypatch) -> None:
    seen: list[dict[str, Any]] = []
    eng, _ = _make_engine(seen)
    board = LiveFlightBoard()
    monkeypatch.setattr(main_mod, "flight_engine", eng)
    monkeypatch.setattr(main_mod, "live_board", board)
    monkeypatch.delenv("ADMIN_API_TOKEN", raising=False)

    client = TestClient(main_mod.app)
    r = client.post("/api/flights/search", json={
        "origin": "DEL", "destination": "BOM", "departure_date": DEP,
        "return_date": RET,  # MUST be ignored & stripped for one_way!
        "trip_type": "one_way", "session_id": "dash_ow",
    })
    assert r.status_code == 200
    assert seen[0]["type"] == "2"
    assert "return_date" not in seen[0]
    offer = r.json()["flights"][0]
    assert offer["has_booking_token"] is True
    assert offer["has_departure_token"] is False

    bk = client.post("/api/flights/booking-options", json={"offer_id": offer["offer_id"], "session_id": "dash_ow"})
    assert bk.status_code == 200
    assert bk.json()["is_confirmed_booking"] is False
    assert bk.json()["booking_options"][0]["handoff_url"] is not None


def test_round_trip_requires_return_date_and_completes_full_workflow(monkeypatch) -> None:
    seen: list[dict[str, Any]] = []
    eng, calls = _make_engine(seen)
    board = LiveFlightBoard()
    monkeypatch.setattr(main_mod, "flight_engine", eng)
    monkeypatch.setattr(main_mod, "live_board", board)
    monkeypatch.delenv("ADMIN_API_TOKEN", raising=False)

    client = TestClient(main_mod.app)
    # Missing return_date rejected
    r_miss = client.post("/api/flights/search", json={
        "origin": "DEL", "destination": "BOM", "departure_date": DEP,
        "trip_type": "round_trip", "session_id": "dash_rt",
    })
    assert r_miss.status_code == 400
    assert r_miss.json()["error_code"] == "missing_return_date"

    # Earlier return_date rejected
    r_bad = client.post("/api/flights/search", json={
        "origin": "DEL", "destination": "BOM", "departure_date": RET,
        "return_date": DEP, "trip_type": "round_trip", "session_id": "dash_rt",
    })
    assert r_bad.status_code == 400

    # Step 1: Outbound search
    r_out = client.post("/api/flights/search", json={
        "origin": "DEL", "destination": "BOM", "departure_date": DEP,
        "return_date": RET, "trip_type": "round_trip", "session_id": "dash_rt",
    })
    assert r_out.status_code == 200
    assert seen[0]["type"] == "1"
    assert seen[0]["return_date"] == RET
    out_offer = r_out.json()["flights"][0]
    assert out_offer["has_departure_token"] is True

    # Step 2: Select outbound -> fetch return flights via departure_token
    r_ret = client.post("/api/flights/select-return", json={
        "outbound_offer_id": out_offer["offer_id"], "session_id": "dash_rt",
    })
    assert r_ret.status_code == 200
    ret_data = r_ret.json()
    assert ret_data["is_return_leg"] is True
    assert ret_data["selected_outbound"]["offer_id"] == out_offer["offer_id"]
    assert seen[1]["departure_token"] == "dep_tok_outbound_123"
    ret_offer = ret_data["flights"][0]
    assert ret_offer["price"] == 11200

    # Step 3: Retrieve booking options after both flights selected
    r_bk = client.post("/api/flights/booking-options", json={
        "offer_id": ret_offer["offer_id"], "session_id": "dash_rt",
    })
    assert r_bk.status_code == 200
    bkj = r_bk.json()
    assert bkj["is_return_leg"] is True
    assert bkj["is_confirmed_booking"] is False
    assert "<->" in bkj["route"]
    assert bkj["latest_price"] == 11200
    assert calls["n"] == 3


def test_reset_clears_only_target_session_and_discards_late_stale_response(monkeypatch) -> None:
    eng, calls = _make_engine()
    board = LiveFlightBoard()
    monkeypatch.setattr(main_mod, "flight_engine", eng)
    monkeypatch.setattr(main_mod, "live_board", board)
    monkeypatch.delenv("ADMIN_API_TOKEN", raising=False)

    client = TestClient(main_mod.app)
    # Tab A searches; Tab B searches separately
    client.post("/api/flights/search", json={"origin": "DEL", "destination": "BOM", "departure_date": DEP, "session_id": "tab_a"})
    client.post("/api/flights/search", json={"origin": "DEL", "destination": "BOM", "departure_date": DEP, "session_id": "tab_b"})
    # Voice session holds its own search
    res_v = asyncio.run(eng.asearch(main_mod.FlightSearchRequest(origin="DEL", destination="BOM", departure_date=DEP)))
    board.publish(res_v, channel="voice")

    # Reset ONLY tab_a
    r_rst = client.post("/api/flights/reset", json={"session_id": "tab_a"})
    assert r_rst.status_code == 200
    assert client.get("/api/flights?session_id=tab_a").json()["status"] == "empty"
    assert client.get("/api/flights?session_id=tab_b").json()["count"] == 1  # untouched!
    assert client.get("/api/flights?session_id=tab_a&include_voice=true").json()["search_channel"] == "voice"  # voice untouched!

    # Simulate late async response from before reset -> MUST be dropped!
    accepted, _ = board.publish(res_v, channel="dashboard", session_id="tab_a", expected_generation=0)
    assert accepted is False
    assert client.get("/api/flights?session_id=tab_a").json()["status"] == "empty"

    # Global API cache preserved across reset (new tab gets cached result with 0 extra provider calls!)
    before_calls = calls["n"]
    r_cached = client.post("/api/flights/search", json={"origin": "DEL", "destination": "BOM", "departure_date": DEP, "session_id": "tab_c"})
    assert r_cached.json()["cached"] is True
    assert calls["n"] == before_calls


def test_airport_autocomplete_zero_credits() -> None:
    client = TestClient(main_mod.app)
    r_del = client.get("/api/airports/suggest?q=DEL")
    assert r_del.status_code == 200
    assert any(s["iata"] == "DEL" for s in r_del.json()["suggestions"])

    r_lon = client.get("/api/airports/suggest?q=London")
    assert r_lon.status_code == 200
    assert any(s.get("is_metro") for s in r_lon.json()["suggestions"])

    r_short = client.get("/api/airports/suggest?q=a")
    assert r_short.json()["suggestions"] == []


def test_sms_handoff_requires_explicit_consent(monkeypatch) -> None:
    monkeypatch.delenv("ADMIN_API_TOKEN", raising=False)
    monkeypatch.delenv("TWILIO_ACCOUNT_SID", raising=False)
    monkeypatch.delenv("TWILIO_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("TWILIO_PHONE_NUMBER", raising=False)
    client = TestClient(main_mod.app)
    from app.flight_engine.models import BookingOption, BookingRequestSpec
    spec = BookingRequestSpec(url="https://partner.example/book", method="GET")
    rec = main_mod.handoff_store.create(
        owner_session_id="test_p0",
        option=BookingOption(book_with="IndiGo", is_airline=True, price=5600, currency="INR", booking_request=spec),
        request_spec=spec,
        route_label="DEL -> BOM",
    )
    valid_url = f"http://127.0.0.1:8000/book/{rec.handoff_id}"
    r_no = client.post("/api/flights/send-sms", json={
        "phone": "+919876543210", "route": "DEL -> BOM", "provider_name": "IndiGo",
        "price_label": "INR 5,600", "handoff_url": valid_url, "consent": False,
    })
    assert r_no.status_code == 400
    assert r_no.json()["error_code"] == "consent_required"

    r_yes = client.post("/api/flights/send-sms", json={
        "phone": "+919876543210", "route": "DEL -> BOM", "provider_name": "IndiGo",
        "price_label": "INR 5,600", "handoff_url": valid_url, "consent": True,
    })
    assert r_yes.status_code == 200
    assert r_yes.json()["sent"] is True


def test_dashboard_html_has_trip_modes_reset_routes_and_no_stale_storage() -> None:
    client = TestClient(main_mod.app)
    html = client.get("/").text
    assert 'data-trip="one_way"' in html
    assert 'data-trip="round_trip"' in html
    assert 'id="lfResetBtn"' in html
    assert "Select Return First" not in html
    assert "Seats Left" not in html
    assert "Delhi → Mumbai" in html and "Delhi → Phuket" in html
    assert "localStorage" not in html
    assert "AbortController" in html
    assert "crypto.randomUUID" in html
    assert "api/airports/suggest" in html
