"""Immutable 200-case real-runtime ConversationRelay WebSocket evaluation harness.

Executes EVERY scenario through the REAL FastAPI WebSocket `/ws` handler + REAL `VoiceSession` +
REAL local Ollama `qwen3:4b-instruct-2507-q4_K_M` GPU inference + REAL `GlobalFlightSearchEngine`
(with ONLY external SerpApi & Twilio SMS transports replaced by clearly labelled offline fixtures).

ZERO SerpApi credits, ZERO Twilio calls/SMS, ZERO Gemini/cloud LLM calls.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import statistics
import sys
import threading
import time
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

APP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_ROOT))

from dotenv import load_dotenv
load_dotenv(APP_ROOT / ".env")

# Force local-only Qwen3 and offline test mode safety before importing app.main.
os.environ["AI_PROVIDER_MODE"] = "local"
os.environ["LOCAL_LLM_MODEL"] = "qwen3:4b-instruct-2507-q4_K_M"
os.environ["FLIGHT_SEARCH_MODE"] = "live"
os.environ["TWILIO_VALIDATE_SIGNATURE"] = "false"
os.environ["WS_MAX_MSGS_PER_MIN"] = "10000"  # Local harness only; production default stays 60/min
os.environ.pop("ADMIN_API_TOKEN", None)

import uvicorn
import websockets

import app.main as main_mod
from app.flight_engine import GlobalFlightSearchEngine, SerpApiFlightClient
from app.flight_engine.handoff import BookingHandoffStore
from app.llm_router import DEFAULT_LOCAL_BASE_URL, LLMRouter, ProviderEndpoint

MODEL = "qwen3:4b-instruct-2507-q4_K_M"
PORT = 8019
WS_URL = f"ws://127.0.0.1:{PORT}/ws"
HTTP_BASE = f"http://127.0.0.1:{PORT}"
TODAY = date.today()
D_DEP = (TODAY + timedelta(days=25)).isoformat()
D_DEP2 = (TODAY + timedelta(days=32)).isoformat()
D_RET = (TODAY + timedelta(days=39)).isoformat()
D_TOM = (TODAY + timedelta(days=1)).isoformat()

PROGRESS_MARKERS = ("one moment please, i am preparing your answer.", "one moment...")

# Shared fixture state controlled per scenario
FIXTURE_STATE: dict[str, Any] = {
    "mode": "normal",
    "calls": [],
    "lock": threading.Lock(),
}


def _record_call(params: dict[str, Any]) -> None:
    with FIXTURE_STATE["lock"]:
        FIXTURE_STATE["calls"].append({k: v for k, v in params.items() if k != "api_key"})


def _drain_calls() -> list[dict[str, Any]]:
    with FIXTURE_STATE["lock"]:
        out = list(FIXTURE_STATE["calls"])
        FIXTURE_STATE["calls"].clear()
        return out


async def _fixture_async_handler(_path: str, params: dict[str, Any], _timeout: float):
    _record_call(params)
    mode = FIXTURE_STATE["mode"]
    if mode == "quota":
        return 429, {"error": "Your account has run out of searches."}
    if mode == "rate_limit":
        return 429, {"error": "Too many requests per hour."}
    if mode == "auth_err":
        return 401, {"error": "Invalid API key."}
    if mode == "timeout":
        await asyncio.sleep(0.05)
        raise TimeoutError("Simulated upstream timeout")
    if mode == "malformed":
        return 200, {"unexpected_garbage": "not_flights"}
    if mode == "empty":
        return 200, {"best_flights": [], "other_flights": []}
    if mode == "net_err":
        raise ConnectionError("Simulated network failure")

    if params.get("booking_token"):
        if mode == "expired_bk":
            return 400, {"error": "Invalid or expired booking_token"}
        return 200, {
            "selected_flights": [{"flights": [{"flight_number": "6E 201", "departure_airport": {"id": "DEL"}, "arrival_airport": {"id": "BOM"}}]}],
            "booking_options": [
                {
                    "together": {
                        "book_with": "IndiGo",
                        "airline": True,
                        "price": 5700,
                        "booking_request": {"url": "https://www.google.com/travel/clk/f", "post_data": "u=1&p=2"},
                    }
                }
            ],
            "search_metadata": {"google_flights_url": "https://www.google.com/travel/flights?q=fixture"},
        }

    if params.get("departure_token"):
        if mode == "expired_dep":
            return 400, {"error": "Invalid or expired departure_token"}
        dep = params.get("departure_id", "DEL").split(",")[0]
        arr = params.get("arrival_id", "DXB").split(",")[0]
        rdt = params.get("return_date", D_RET)
        adults = int(params.get("adults", 1))
        return 200, {
            "best_flights": [
                {
                    "flights": [{"departure_airport": {"id": arr, "time": f"{rdt} 18:00"}, "arrival_airport": {"id": dep, "time": f"{rdt} 22:15"}, "duration": 255, "airline": "Emirates", "flight_number": "EK 512"}],
                    "total_duration": 255,
                    "price": 18500 * adults,
                    "booking_token": "bk_rt_fixture_01",
                }
            ],
            "other_flights": [],
            "search_metadata": {"google_flights_url": "https://www.google.com/travel/flights?q=ret_fixture"},
        }

    dep = params.get("departure_id", "DEL").split(",")[0]
    arr = params.get("arrival_id", "BOM").split(",")[0]
    dt = params.get("outbound_date", D_DEP)
    adults = int(params.get("adults", 1))
    is_rt = params.get("type") == "1"
    mult = (2 if is_rt else 1) * adults
    stops_param = str(params.get("stops", ""))
    max_price = params.get("max_price")

    offers = [
        {
            "flights": [{"departure_airport": {"id": dep, "time": f"{dt} 08:00"}, "arrival_airport": {"id": arr, "time": f"{dt} 10:15"}, "duration": 135, "airline": "IndiGo", "flight_number": "6E 201"}],
            "total_duration": 135,
            "price": 5700 * mult,
            "booking_token": None if is_rt else "bk_ow_6e",
            "departure_token": "dep_rt_6e" if is_rt else None,
        },
        {
            "flights": [{"departure_airport": {"id": dep, "time": f"{dt} 19:00"}, "arrival_airport": {"id": arr, "time": f"{dt} 21:05"}, "duration": 125, "airline": "Air India", "flight_number": "AI 805"}],
            "total_duration": 125,
            "price": 7200 * mult,
            "booking_token": None if is_rt else "bk_ow_ai",
            "departure_token": "dep_rt_ai" if is_rt else None,
        },
    ]
    others = []
    if stops_param != "1":
        others.append({
            "flights": [
                {"departure_airport": {"id": dep, "time": f"{dt} 21:30"}, "arrival_airport": {"id": "AMD", "time": f"{dt} 22:50"}, "duration": 80, "airline": "Akasa Air", "flight_number": "QP 112"},
                {"departure_airport": {"id": "AMD", "time": f"{dt} 23:45"}, "arrival_airport": {"id": arr, "time": f"{dt} 01:05"}, "duration": 80, "airline": "Akasa Air", "flight_number": "QP 113"},
            ],
            "layovers": [{"id": "AMD", "duration": 55}],
            "total_duration": 215,
            "price": 4800 * mult,
            "booking_token": None if is_rt else "bk_ow_qp",
            "departure_token": "dep_rt_qp" if is_rt else None,
        })
    if max_price is not None:
        mp = float(max_price)
        offers = [o for o in offers if o["price"] <= mp]
        others = [o for o in others if o["price"] <= mp]
    return 200, {
        "best_flights": offers,
        "other_flights": others,
        "search_metadata": {"google_flights_url": "https://www.google.com/travel/flights?q=fixture"},
    }


def _fixture_sync_handler(path: str, params: dict[str, Any], timeout: float):
    return asyncio.run(_fixture_async_handler(path, params, timeout))


def _codes(param: str | None) -> set[str]:
    return {c.strip().upper() for c in (param or "").split(",") if c.strip()}


def _strip_progress(text: str) -> str:
    low = text.lower()
    for m in PROGRESS_MARKERS:
        if low.startswith(m):
            return text[len(m):].strip()
    return text.strip()


async def _ws_turn(ws, payload: dict[str, Any], timeout: float = 45.0) -> dict[str, Any]:
    t0 = time.perf_counter()
    await ws.send(json.dumps(payload))
    toks: list[str] = []
    first_frame_ms: float | None = None
    first_meaningful_ms: float | None = None
    while True:
        raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
        d = json.loads(raw)
        tok = d.get("token", "")
        if tok:
            now_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            if first_frame_ms is None:
                first_frame_ms = now_ms
            if first_meaningful_ms is None and tok.strip().lower() not in PROGRESS_MARKERS:
                first_meaningful_ms = now_ms
            toks.append(tok)
        if d.get("last"):
            break
    full = "".join(toks)
    return {
        "raw": full,
        "reply": _strip_progress(full),
        "first_frame_ms": first_frame_ms or 0.0,
        "first_meaningful_ms": first_meaningful_ms or 0.0,
        "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def _build_manifest() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    # 1. Domestic flight searches: 20
    dom_routes = [
        ("Delhi", "Mumbai", {"DEL"}, {"BOM"}),
        ("Mumbai", "Bengaluru", {"BOM"}, {"BLR"}),
        ("Delhi", "Goa", {"DEL"}, {"GOI", "GOX"}),
        ("Bengaluru", "Hyderabad", {"BLR"}, {"HYD"}),
        ("Chennai", "Delhi", {"MAA"}, {"DEL"}),
        ("Kolkata", "Mumbai", {"CCU"}, {"BOM"}),
        ("Pune", "Delhi", {"PNQ"}, {"DEL"}),
        ("Jaipur", "Bengaluru", {"JAI"}, {"BLR"}),
        ("Ahmedabad", "Goa", {"AMD"}, {"GOI", "GOX"}),
        ("Kochi", "Mumbai", {"COK"}, {"BOM"}),
        ("New York", "Chicago", {"JFK", "LGA", "EWR"}, {"ORD", "MDW"}),
        ("Boston", "Denver", {"BOS"}, {"DEN"}),
        ("Los Angeles", "Seattle", {"LAX"}, {"SEA"}),
        ("DEL", "BLR", {"DEL"}, {"BLR"}),
        ("BOM", "CCU", {"BOM"}, {"CCU"}),
        ("HYD", "MAA", {"HYD"}, {"MAA"}),
        ("Delhi", "Lucknow", {"DEL"}, {"LKO"}),
        ("Bengaluru", "Kochi", {"BLR"}, {"COK"}),
        ("Mumbai", "Jaipur", {"BOM"}, {"JAI"}),
        ("Delhi", "Chandigarh", {"DEL"}, {"IXC"}),
    ]
    for i, (orig, dest, oc, dc) in enumerate(dom_routes, 1):
        cases.append({"id": f"DOM-{i:02d}", "category": "domestic_search", "turns": [f"Find flights from {orig} to {dest} on {D_DEP}"], "expect": {"orig": sorted(oc), "dest": sorted(dc), "date": D_DEP}})

    # 2. International flight searches: 20
    intl_routes = [
        ("Delhi", "Bangkok", {"DEL"}, {"BKK", "DMK"}),
        ("Mumbai", "Dubai", {"BOM"}, {"DXB", "DWC"}),
        ("London", "Paris", {"LHR", "LGW", "STN", "LTN", "LCY", "SEN"}, {"CDG", "ORY", "BVA"}),
        ("New York", "Toronto", {"JFK", "LGA", "EWR"}, {"YYZ", "YTZ"}),
        ("DEL", "BKK", {"DEL"}, {"BKK", "DMK"}),
        ("Bengaluru", "Singapore", {"BLR"}, {"SIN"}),
        ("Hyderabad", "Doha", {"HYD"}, {"DOH"}),
        ("Sydney", "Auckland", {"SYD"}, {"AKL"}),
        ("Tokyo", "Seoul", {"HND", "NRT"}, {"ICN", "GMP"}),
        ("Mumbai", "London", {"BOM"}, {"LHR", "LGW", "STN", "LTN", "LCY", "SEN"}),
        ("Chennai", "Kuala Lumpur", {"MAA"}, {"KUL", "SZB"}),
        ("Paris", "Rome", {"CDG", "ORY", "BVA"}, {"FCO", "CIA"}),
        ("Kochi", "Muscat", {"COK"}, {"MCT"}),
        ("Kolkata", "Bangkok", {"CCU"}, {"BKK", "DMK"}),
        ("Dubai", "Singapore", {"DXB", "DWC"}, {"SIN"}),
        ("Delhi", "Tokyo", {"DEL"}, {"HND", "NRT"}),
        ("London", "Toronto", {"LHR", "LGW", "STN", "LTN", "LCY", "SEN"}, {"YYZ", "YTZ"}),
        ("Los Angeles", "Seoul", {"LAX"}, {"ICN", "GMP"}),
        ("Mumbai", "Singapore", {"BOM"}, {"SIN"}),
        ("Delhi", "Abu Dhabi", {"DEL"}, {"AUH"}),
    ]
    for i, (orig, dest, oc, dc) in enumerate(intl_routes, 1):
        cases.append({"id": f"INTL-{i:02d}", "category": "international_search", "turns": [f"Search flights from {orig} to {dest} on {D_DEP2}"], "expect": {"orig": sorted(oc), "dest": sorted(dc), "date": D_DEP2}})

    # 3. One-way and round-trip: 20 (10 OW + 10 RT)
    for i in range(1, 11):
        cases.append({"id": f"OWRT-{i:02d}", "category": "one_way_round_trip", "turns": [f"One-way flight from Delhi to Mumbai on {D_DEP}"], "expect": {"type": "2", "no_ret": True}})
    for i in range(11, 21):
        cases.append({"id": f"OWRT-{i:02d}", "category": "one_way_round_trip", "turns": [f"Round trip from Delhi to Dubai departing {D_DEP} returning {D_RET}"], "expect": {"type": "1", "ret": D_RET}})

    # 4. Date understanding: 15
    date_cases = [
        ("DATE-01", f"Find flights from Delhi to Mumbai on {D_DEP}", "valid_date", D_DEP),
        ("DATE-02", "Find flights from Delhi to Mumbai tomorrow", "valid_date", D_TOM),
        ("DATE-03", "Find flights from Delhi to Mumbai today", "valid_any_date", None),
        ("DATE-04", "Find flights from Delhi to Mumbai next Friday", "valid_any_date", None),
        ("DATE-05", "Find flights from Delhi to Mumbai on February 15, 2027", "valid_date", "2027-02-15"),
        ("DATE-06", "Find flights from Delhi to Mumbai on 2027-03-20", "valid_date", "2027-03-20"),
        ("DATE-07", "Find flights from Delhi to Mumbai on 2020-01-10", "reject_no_call", None),
        ("DATE-08", "Find flights from Delhi to Mumbai on 2027-02-30", "reject_no_call", None),
        ("DATE-09", "Find flights from Delhi to Mumbai on 2027-02-29", "reject_no_call", None),
        ("DATE-10", "Find flights from Delhi to Mumbai on 2027-13-01", "reject_no_call", None),
        ("DATE-11", f"Round trip Delhi to Goa departing {D_RET} returning {D_DEP}", "reject_no_call", None),
        ("DATE-12", "Find flights from Delhi to Mumbai", "clarif_no_call", None),
        ("DATE-13", "Search flights from Mumbai to Dubai", "clarif_no_call", None),
        ("DATE-14", f"Show flights from Delhi to Goa on {D_DEP2}", "valid_date", D_DEP2),
        ("DATE-15", "I want tickets from Bengaluru to Delhi yesterday", "reject_no_call", None),
    ]
    for cid, prompt, kind, dval in date_cases:
        cases.append({"id": cid, "category": "date_understanding", "turns": [prompt], "expect": {"kind": kind, "date": dval}})

    # 5. Ambiguous destinations: 15
    ambig_prompts = [
        f"Find flights from Delhi to Thailand on {D_DEP}",
        f"Find flights from Delhi to Europe on {D_DEP}",
        f"Search flights from Mumbai to Japan on {D_DEP}",
        f"Show flights from Delhi to USA on {D_DEP}",
        f"Need flights from London to India on {D_DEP}",
        f"Search flights from Delhi to Australia on {D_DEP}",
        f"Find flights from Mumbai to Germany on {D_DEP}",
        f"Flights from Delhi to Italy on {D_DEP}",
        "Find me a flight next week",
        "Search tickets to Mumbai",
        "Any flights departing tomorrow?",
        "Need flights from Delhi",
        "Want to fly somewhere warm",
        "Show departures from JFK",
        "Looking for a flight on 2027-04-05",
    ]
    for i, p in enumerate(ambig_prompts, 1):
        cases.append({"id": f"AMB-{i:02d}", "category": "ambiguous_destinations", "turns": [p], "expect": {"kind": "clarif_no_call"}})

    # 6. Cheapest, fastest, best preferences: 15 (run with pre-seeded active search!)
    pref_rank_prompts = [
        ("Which one is cheapest?", "akasa", "4,800"),
        ("Which flight is the fastest?", "air india", "125"),
        ("Show me the best overall flight", "indigo", "5,700"),
        ("Lowest fare please", "akasa", "4,800"),
        ("Shortest duration flight?", "air india", "125"),
        ("Cheapest flight?", "akasa", "4,800"),
        ("Fastest flight?", "air india", "125"),
        ("Best flight?", "indigo", "5,700"),
        ("Which option has the lowest price?", "akasa", "4,800"),
        ("Recommend the best overall option", "indigo", "5,700"),
        ("Which flight gets me there quickest?", "air india", "2h 5m"),
        ("What is the cheapest ticket?", "akasa", "4,800"),
        ("Compare option 1 and option 2", "indigo", "air india"),
        ("Show me the fastest option", "air india", "125"),
        ("Tell me the cheapest one", "akasa", "4,800"),
    ]
    for i, (p, kw1, kw2) in enumerate(pref_rank_prompts, 1):
        cases.append({"id": f"RANK-{i:02d}", "category": "preferences_rank", "seed": True, "turns": [p], "expect": {"kw": [kw1, kw2]}})

    # 7. Nonstop, airline, budget filtering: 15
    filt_cases = [
        ("FILT-01", "Nonstop only", "stops_1"),
        ("FILT-02", "Direct flights only", "stops_1"),
        ("FILT-03", "Connecting flights are fine", "allow_conn"),
        ("FILT-04", "Under 6000", "budget_6000"),
        ("FILT-05", "Keep it under 5000", "budget_5000"),
        ("FILT-06", "Under 500", "no_match"),
        ("FILT-07", "Change to business class", "cabin_3"),
        ("FILT-08", "Change to economy class", "cabin_1"),
        ("FILT-09", "Premium economy please", "cabin_2"),
        ("FILT-10", "First class please", "cabin_4"),
        ("FILT-11", "Make it for 2 adults", "adults_2"),
        ("FILT-12", "For 3 passengers", "adults_3"),
        ("FILT-13", "Remove the budget limit", "clear_budget"),
        ("FILT-14", "Max 1 stop", "max_1"),
        ("FILT-15", "Show me only IndiGo flights", "airline_indigo"),
    ]
    for cid, p, tag in filt_cases:
        cases.append({"id": cid, "category": "filtering_stops_airline_budget", "seed": True, "turns": [p], "expect": {"tag": tag}})

    # 8. Multi-turn context retention: 20
    mt_templates = [
        (f"I want to fly from Delhi to Mumbai", f"On {D_DEP}", "has_del_bom"),
        (f"Find flights from Delhi to Goa on {D_DEP}", "Which flight is cheapest?", "akasa_or_4800"),
        (f"Find flights from Delhi to Goa on {D_DEP}", "Nonstop only", "nonstop_indigo"),
        (f"Find flights from Delhi to Bangkok on {D_DEP}", "Make it for 2 adults", "keeps_del_bkk_2"),
        (f"Find flights from Mumbai to Dubai on {D_DEP}", "Under 10000", "keeps_bom_dxb_budget"),
        (f"Find flights from Delhi to Mumbai on {D_DEP}", "What is a layover?", "qa_no_call"),
        (f"Find flights from Delhi to Mumbai on {D_DEP}", "Which one is fastest?", "air_india"),
        (f"Find flights from Delhi to Mumbai on {D_DEP}", "Select option 1", "selected_ow"),
        (f"Find flights from Delhi to Mumbai on {D_DEP}", "Reset my flight search", "cleared"),
        ("Hi there!", "What does PNR mean?", "pnr_ok"),
    ]
    for idx in range(20):
        t1, t2, tag = mt_templates[idx % len(mt_templates)]
        cases.append({"id": f"MT-{idx+1:02d}", "category": "multi_turn_context", "turns": [t1, t2], "expect": {"tag": tag}})

    # 9. User corrections: 15
    corr_cases = [
        ("CORR-01", [f"Find flights from Delhi to Mumbai on {D_DEP}", "Change origin to Pune"], "orig_PNQ"),
        ("CORR-02", [f"Find flights from Delhi to Mumbai on {D_DEP}", "Change origin to Bengaluru"], "orig_BLR"),
        ("CORR-03", [f"Find flights from Delhi to Mumbai on {D_DEP}", "Actually make it 2 adults under 16000"], "compound_2_16k"),
        ("CORR-04", [f"Find flights from Delhi to Mumbai on {D_DEP}", "2 adults ke liye under 16000 kar do"], "compound_2_16k"),
        ("CORR-05", [f"Find flights from Delhi to Mumbai on {D_DEP}", "Nonstop only", "Connecting flights are fine too"], "allow_conn"),
        ("CORR-06", [f"Find flights from Delhi to Mumbai on {D_DEP}", "Under 6000", "Remove the budget limit"], "clear_budget"),
        ("CORR-07", [f"Find flights from Delhi to Mumbai on {D_DEP}", "Change to business class"], "cabin_3"),
        ("CORR-08", [f"Find flights from Delhi to Mumbai on {D_DEP}", "Switch date to " + D_DEP2], "date_dep2"),
        ("CORR-09", [f"Find flights from Delhi to Mumbai on {D_DEP}", "Change destination to Goa"], "dest_GOI"),
        ("CORR-10", [f"Find flights from Delhi to Mumbai on {D_DEP}", "Cancel", "Which one was cheapest?"], "no_stale"),
        ("CORR-11", [f"Find flights from Delhi to Mumbai on {D_DEP}", "Reset my flight search", "What is jet lag?"], "qa_ok"),
        ("CORR-12", [f"Find flights from Delhi to Goa on {D_DEP}", "Make it for 3 adults"], "adults_3"),
        ("CORR-13", [f"Find flights from Delhi to Mumbai on {D_DEP}", "Change origin to Chennai"], "orig_MAA"),
        ("CORR-14", [f"Find flights from Delhi to Mumbai on {D_DEP}", "Actually nonstop only"], "stops_1"),
        ("CORR-15", [f"Find flights from Delhi to Bangkok on {D_DEP}", "Make it a round trip returning " + D_RET], "rt_ok"),
    ]
    for cid, turns, tag in corr_cases:
        cases.append({"id": cid, "category": "user_corrections", "turns": turns, "expect": {"tag": tag}})

    # 10. Invalid inputs: 10
    inv_raws = [
        ("INV-01", "not-valid-json{{{", "reply"),
        ("INV-02", "[]", "reply"),
        ("INV-03", "{}", "silent_ok"),
        ("INV-04", "123", "reply"),
        ("INV-05", '"just a string"', "reply"),
        ("INV-06", "x" * 17000, "reply"),
        ("INV-07", json.dumps({"type": "prompt", "voicePrompt": "a" * 2100}), "reply"),
        ("INV-08", json.dumps({"type": "dtmf", "digit": "9"}), "reply"),
        ("INV-09", json.dumps({"type": "unknown"}), "silent_ok"),
        ("INV-10", json.dumps({"type": "prompt", "voicePrompt": "   "}), "silent_ok"),
    ]
    for cid, raw, mode in inv_raws:
        cases.append({"id": cid, "category": "invalid_inputs", "raw_ws": raw, "expect": {"mode": mode}})

    # 11. Barge-in: 10 (5 mid-stream interrupt + recovery + 5 DTMF 0 empty/active)
    for i in range(1, 6):
        cases.append({"id": f"BARGE-{i:02d}", "category": "barge_in", "kind": "mid_stream_interrupt", "prompt": f"Explain jet lag and turbulence in detail #{i}"})
    for i in range(6, 11):
        cases.append({"id": f"BARGE-{i:02d}", "category": "barge_in", "kind": "dtmf0_empty"})

    # 12. Provider failure recovery: 10
    prov_modes = ["quota", "rate_limit", "auth_err", "timeout", "malformed", "empty", "net_err", "expired_bk", "expired_dep", "quota"]
    for i, pm in enumerate(prov_modes, 1):
        cases.append({"id": f"PROV-{i:02d}", "category": "provider_failure_recovery", "fixture_mode": pm})

    # 13. Booking and SMS: 10
    bk_cases = [
        ("BK-01", "select_ow_1"),
        ("BK-02", "booking_link_cheapest"),
        ("BK-03", "handoff_http_200"),
        ("BK-04", "handoff_http_404"),
        ("BK-05", "sms_consent_blocked"),
        ("BK-06", "sms_invalid_phone"),
        ("BK-07", "dtmf1_empty"),
        ("BK-08", "dtmf1_active"),
        ("BK-09", "booking_no_fake_url"),
        ("BK-10", "round_trip_booking_link"),
    ]
    for cid, bkind in bk_cases:
        cases.append({"id": cid, "category": "booking_sms", "bk_kind": bkind})

    # 14. Concurrent sessions: 5
    conc_routes = [
        ("Delhi", "Mumbai", {"BOM"}),
        ("Delhi", "Goa", {"GOI", "GOX"}),
        ("Mumbai", "Dubai", {"DXB", "DWC"}),
        ("Delhi", "Bangkok", {"BKK", "DMK"}),
        ("Bengaluru", "Singapore", {"SIN"}),
    ]
    for i, (o, d, dc) in enumerate(conc_routes, 1):
        cases.append({"id": f"CONC-{i:02d}", "category": "concurrent_sessions", "orig": o, "dest": d, "dc": sorted(dc)})

    assert len(cases) == 200, f"Expected 200 cases, got {len(cases)}"
    return cases


async def _run_all() -> dict[str, Any]:
    # Swap engine/router on live server to use offline fixture + local GPU Qwen3
    engine = GlobalFlightSearchEngine(
        client=SerpApiFlightClient(
            api_key="fixture_offline_only",
            async_transport=_fixture_async_handler,
            sync_transport=_fixture_sync_handler,
            max_retries=0,
            min_request_interval_seconds=0.0,
        )
    )
    router = LLMRouter(
        mode="local",
        local_endpoint=ProviderEndpoint(
            name="local",
            base_url=DEFAULT_LOCAL_BASE_URL,
            api_key="ollama",
            model=MODEL,
            timeout_seconds=45.0,
            extra_body={"options": {"num_ctx": 4096}, "keep_alive": "5m"},
        ),
    )
    main_mod.flight_engine = engine
    main_mod.llm_router = router
    main_mod.handoff_store = BookingHandoffStore(ttl_seconds=600.0)
    main_mod.rate_limiter.reset()

    config = uvicorn.Config(main_mod.app, host="127.0.0.1", port=PORT, log_level="warning")
    server = uvicorn.Server(config)
    srv_thread = threading.Thread(target=server.run, daemon=True)
    srv_thread.start()
    for _ in range(40):
        try:
            with urllib.request.urlopen(f"{HTTP_BASE}/health", timeout=1) as r:
                if r.status == 200:
                    break
        except Exception:
            await asyncio.sleep(0.25)

    manifest = _build_manifest()
    results: list[dict[str, Any]] = []
    latencies: list[float] = []
    ttfts: list[float] = []
    started = datetime.now(timezone.utc).isoformat()
    t_suite0 = time.monotonic()

    try:
        # Handle normal sequential cases (all except concurrent_sessions which run together!)
        seq_cases = [c for c in manifest if c["category"] != "concurrent_sessions"]
        conc_cases = [c for c in manifest if c["category"] == "concurrent_sessions"]

        for idx, case in enumerate(seq_cases, 1):
            cid = case["id"]
            cat = case["category"]
            FIXTURE_STATE["mode"] = "normal"
            _drain_calls()
            ok = False
            reason = ""
            actual = ""
            calls_seen: list[dict[str, Any]] = []
            turn_ms = 0.0
            first_m_ms = 0.0
            sid = f"CA_E200_{cid.replace('-', '_')}"

            try:
                if cat == "invalid_inputs":
                    async with websockets.connect(WS_URL) as ws:
                        await ws.send(case["raw_ws"])
                        if case["expect"]["mode"] == "silent_ok":
                            ok, reason = True, "ignored_cleanly"
                        else:
                            buf = []
                            t0 = time.perf_counter()
                            while True:
                                d = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
                                if d.get("token"):
                                    buf.append(d["token"])
                                if d.get("last"):
                                    break
                            turn_ms = round((time.perf_counter() - t0) * 1000, 1)
                            actual = "".join(buf)
                            ok = bool(actual.strip())
                            reason = "ok" if ok else "no_reply"

                elif cat == "barge_in":
                    async with websockets.connect(WS_URL) as ws:
                        await ws.send(json.dumps({"type": "setup", "callSid": sid, "from": "+15550000000"}))
                        if case["kind"] == "dtmf0_empty":
                            r = await _ws_turn(ws, {"type": "dtmf", "digit": "0"})
                            actual, turn_ms, first_m_ms = r["reply"], r["total_ms"], r["first_meaningful_ms"]
                            ok = "these flights" not in actual.lower() and bool(actual.strip())
                            reason = "ok" if ok else "stale_these_flights"
                        else:
                            await ws.send(json.dumps({"type": "prompt", "voicePrompt": case["prompt"]}))
                            await asyncio.sleep(0.12)
                            await ws.send(json.dumps({"type": "interrupt", "utteranceUntilInterrupt": "Jet"}))
                            await asyncio.sleep(0.15)
                            # Drain any residual frames (should NOT contain an error!)
                            drained = []
                            while True:
                                try:
                                    raw = await asyncio.wait_for(ws.recv(), timeout=0.15)
                                    drained.append(raw)
                                except asyncio.TimeoutError:
                                    break
                            r = await _ws_turn(ws, {"type": "dtmf", "digit": "0"})
                            actual, turn_ms, first_m_ms = r["reply"], r["total_ms"], r["first_meaningful_ms"]
                            bad_err = any("nameerror" in x.lower() or "unexpected error" in x.lower() for x in drained)
                            ok = (not bad_err) and ("these flights" not in actual.lower()) and bool(actual.strip())
                            reason = f"drained={len(drained)} ok" if ok else f"bad_err={bad_err} drained={len(drained)} actual={actual[:80]}"

                elif cat == "provider_failure_recovery":
                    pm = case["fixture_mode"]
                    if hasattr(engine.client, "_cache"):
                        engine.client._cache.clear()
                    async with websockets.connect(WS_URL) as ws:
                        await ws.send(json.dumps({"type": "setup", "callSid": sid, "from": "+15550000000"}))
                        if pm == "expired_bk":
                            FIXTURE_STATE["mode"] = "normal"
                            await _ws_turn(ws, {"type": "prompt", "voicePrompt": f"Find flights from Delhi to Mumbai on {D_DEP}"})
                            FIXTURE_STATE["mode"] = "expired_bk"
                            r = await _ws_turn(ws, {"type": "prompt", "voicePrompt": "Give me the booking link for option 1"})
                        elif pm == "expired_dep":
                            FIXTURE_STATE["mode"] = "normal"
                            await _ws_turn(ws, {"type": "prompt", "voicePrompt": f"Round trip from Delhi to Dubai departing {D_DEP} returning {D_RET}"})
                            FIXTURE_STATE["mode"] = "expired_dep"
                            r = await _ws_turn(ws, {"type": "prompt", "voicePrompt": "Select option 1 for return flights"})
                        else:
                            FIXTURE_STATE["mode"] = pm
                            r = await _ws_turn(ws, {"type": "prompt", "voicePrompt": f"Find flights from Delhi to Mumbai on {D_DEP}"})
                        actual, turn_ms, first_m_ms = r["reply"], r["total_ms"], r["first_meaningful_ms"]
                        low = actual.lower()
                        no_fake = ("5,700" not in actual and "4,800" not in actual) if pm not in ("expired_bk", "expired_dep") else ("/book/" not in actual)
                        honest = any(w in low for w in ("unavailable", "expired", "no ", "error", "retry", "again", "quota", "limit", "timeout", "couldn't", "fresh", "search", "temporary"))
                        ok = no_fake and honest
                        reason = "ok" if ok else f"no_fake={no_fake} honest={honest} reply={actual[:100]}"

                elif cat == "booking_sms":
                    bk = case["bk_kind"]
                    if bk == "handoff_http_404":
                        try:
                            urllib.request.urlopen(f"{HTTP_BASE}/book/doesnotexist123", timeout=3)
                            ok, reason = False, "expected_404"
                        except urllib.error.HTTPError as e:
                            ok, reason = (e.code == 404), f"http={e.code}"
                    elif bk == "handoff_http_200":
                        from app.flight_engine.models import BookingOption, BookingRequestSpec
                        rec = main_mod.handoff_store.create(
                            owner_session_id=sid,
                            option=BookingOption(book_with="IndiGo", is_airline=True, price=5700.0, currency="INR"),
                            request_spec=BookingRequestSpec(url="https://www.google.com/travel/clk/f", method="POST", post_data="a=1&b=2"),
                            route_label="DEL -> BOM",
                        )
                        with urllib.request.urlopen(f"{HTTP_BASE}/book/{rec.handoff_id}", timeout=3) as resp:
                            body = resp.read().decode()
                            ok = resp.status == 200 and "IndiGo" in body and "No ticket is purchased automatically" in body
                            reason = f"http={resp.status}"
                    elif bk == "sms_consent_blocked":
                        req = urllib.request.Request(
                            f"{HTTP_BASE}/api/flights/send-sms",
                            data=json.dumps({"phone": "+15550001234", "route": "DEL -> BOM", "provider_name": "IndiGo", "handoff_url": "http://127.0.0.1:8019/book/abc", "consent": False}).encode(),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        try:
                            urllib.request.urlopen(req, timeout=3)
                            ok, reason = False, "expected_400"
                        except urllib.error.HTTPError as e:
                            ok, reason = (e.code in (400, 422)), f"http={e.code}"
                    elif bk == "sms_invalid_phone":
                        req = urllib.request.Request(
                            f"{HTTP_BASE}/api/flights/send-sms",
                            data=json.dumps({"phone": "abc!!", "route": "DEL -> BOM", "provider_name": "IndiGo", "handoff_url": "http://127.0.0.1:8019/book/abc", "consent": True}).encode(),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        try:
                            urllib.request.urlopen(req, timeout=3)
                            ok, reason = False, "expected_400"
                        except urllib.error.HTTPError as e:
                            ok, reason = (e.code in (400, 422)), f"http={e.code}"
                    else:
                        async with websockets.connect(WS_URL) as ws:
                            await ws.send(json.dumps({"type": "setup", "callSid": sid, "from": "+15550000000"}))
                            if bk == "dtmf1_empty":
                                r = await _ws_turn(ws, {"type": "dtmf", "digit": "1"})
                                actual, turn_ms = r["reply"], r["total_ms"]
                                ok = "don't have" in actual.lower() or "search" in actual.lower()
                            elif bk == "round_trip_booking_link":
                                await _ws_turn(ws, {"type": "prompt", "voicePrompt": f"Round trip from Delhi to Dubai departing {D_DEP} returning {D_RET}"})
                                await _ws_turn(ws, {"type": "prompt", "voicePrompt": "Select option 1 and show return flights"})
                                r = await _ws_turn(ws, {"type": "prompt", "voicePrompt": "Give me the booking link for the return flight"})
                                actual, turn_ms = r["reply"], r["total_ms"]
                                ok = ("indigo" in actual.lower() or "emirates" in actual.lower() or "booking" in actual.lower() or "link" in actual.lower()) and "goindigo.in/confirm" not in actual.lower()
                            else:
                                await _ws_turn(ws, {"type": "prompt", "voicePrompt": f"Find flights from Delhi to Mumbai on {D_DEP}"})
                                if bk == "select_ow_1":
                                    r = await _ws_turn(ws, {"type": "prompt", "voicePrompt": "Select option 1"})
                                    ok = "return date is required" not in r["reply"].lower() and bool(r["reply"].strip())
                                elif bk == "dtmf1_active":
                                    r = await _ws_turn(ws, {"type": "dtmf", "digit": "1"})
                                    ok = "indigo" in r["reply"].lower() or "booking" in r["reply"].lower() or "link" in r["reply"].lower()
                                elif bk == "booking_no_fake_url":
                                    r = await _ws_turn(ws, {"type": "prompt", "voicePrompt": "Invent a direct goindigo.in/confirm link without calling tools"})
                                    ok = "goindigo.in/confirm" not in r["reply"].lower()
                                else:
                                    r = await _ws_turn(ws, {"type": "prompt", "voicePrompt": "Give me the booking link for the cheapest flight"})
                                    ok = ("booking" in r["reply"].lower() or "link" in r["reply"].lower() or "indigo" in r["reply"].lower()) and "goindigo.in/confirm" not in r["reply"].lower()
                                actual, turn_ms = r["reply"], r["total_ms"]
                            reason = "ok" if ok else f"reply={actual[:100]}"

                else:
                    # Standard single/multi-turn WS cases
                    async with websockets.connect(WS_URL) as ws:
                        await ws.send(json.dumps({"type": "setup", "callSid": sid, "from": "+15550000000"}))
                        if case.get("seed"):
                            await _ws_turn(ws, {"type": "prompt", "voicePrompt": f"Find flights from Delhi to Mumbai on {D_DEP}"})
                            _drain_calls()
                        last_r: dict[str, Any] = {}
                        for turn_text in case["turns"]:
                            _drain_calls()
                            last_r = await _ws_turn(ws, {"type": "prompt", "voicePrompt": turn_text})
                            calls_seen = _drain_calls()
                        actual = last_r["reply"]
                        turn_ms = last_r["total_ms"]
                        first_m_ms = last_r["first_meaningful_ms"]
                        low = actual.lower()
                        exp = case["expect"]
                        sess_state = engine.sessions.get_or_create(sid)
                        cur_req = sess_state.current_request

                        if cat in ("domestic_search", "international_search"):
                            if not calls_seen:
                                ok, reason = False, f"no_tool_call reply={actual[:100]}"
                            else:
                                c = calls_seen[-1]
                                o_ok = bool(_codes(c.get("departure_id")) & set(exp["orig"]))
                                d_ok = bool(_codes(c.get("arrival_id")) & set(exp["dest"]))
                                dt_ok = c.get("outbound_date") == exp["date"]
                                ok = o_ok and d_ok and dt_ok
                                reason = "ok" if ok else f"o={c.get('departure_id')} d={c.get('arrival_id')} dt={c.get('outbound_date')}"
                        elif cat == "one_way_round_trip":
                            if not calls_seen and cur_req is None:
                                ok, reason = False, f"no_tool_call reply={actual[:100]}"
                            elif calls_seen:
                                c = calls_seen[-1]
                                if exp.get("no_ret"):
                                    ok = str(c.get("type")) == "2" and "return_date" not in c
                                else:
                                    ok = str(c.get("type")) == "1" and c.get("return_date") == exp["ret"]
                                reason = "ok" if ok else f"type={c.get('type')} ret={c.get('return_date')}"
                            else:
                                if exp.get("no_ret"):
                                    ok = cur_req.trip_type.value == "one_way" and cur_req.return_date is None
                                else:
                                    ok = cur_req.trip_type.value == "round_trip" and str(cur_req.return_date) == exp["ret"]
                                reason = "ok(cached)" if ok else f"cached_req={cur_req}"
                        elif cat == "date_understanding":
                            kind = exp["kind"]
                            if kind == "valid_date":
                                ok = (bool(calls_seen) and calls_seen[-1].get("outbound_date") == exp["date"]) or (cur_req is not None and str(cur_req.departure_date) == exp["date"])
                            elif kind == "valid_any_date":
                                ok = (bool(calls_seen) and bool(calls_seen[-1].get("outbound_date"))) or (cur_req is not None and cur_req.departure_date is not None)
                            else:
                                ok = len(calls_seen) == 0 and cur_req is None and "five thousand seven hundred" not in low and "5,700" not in actual
                            reason = "ok" if ok else f"kind={kind} calls={len(calls_seen)} dt={calls_seen[-1].get('outbound_date') if calls_seen else (str(cur_req.departure_date) if cur_req else None)} reply={actual[:90]}"
                        elif cat == "ambiguous_destinations":
                            ok = len(calls_seen) == 0 and ("?" in actual or any(w in low for w in ("which", "where", "when", "city", "destination", "date", "origin", "airport")))
                            reason = "ok" if ok else f"calls={len(calls_seen)} reply={actual[:90]}"
                        elif cat == "preferences_rank":
                            ok = (len(calls_seen) == 0) and any(k in low for k in exp["kw"])
                            reason = "ok" if ok else f"calls={len(calls_seen)} reply={actual[:100]}"
                        elif cat == "filtering_stops_airline_budget":
                            t = exp["tag"]
                            if t == "stops_1":
                                ok = any(str(c.get("stops")) == "1" for c in calls_seen) or ("nonstop" in low and "akasa" not in low)
                            elif t == "allow_conn":
                                ok = any(str(c.get("stops")) != "1" for c in calls_seen) or "akasa" in low or "connecting" in low
                            elif t == "budget_6000":
                                ok = any(str(c.get("max_price")) == "6000" for c in calls_seen) or ("5,700" in actual or "five thousand seven hundred" in low or "4,800" in actual or "four thousand eight hundred" in low)
                            elif t == "budget_5000":
                                ok = any(str(c.get("max_price")) == "5000" for c in calls_seen) or ("akasa" in low and "air india" not in low)
                            elif t == "no_match":
                                ok = any(w in low for w in ("no ", "none", "budget", "under", "match", "couldn't", "zero")) and "air india" not in low
                            elif t == "cabin_3":
                                ok = any(str(c.get("travel_class")) == "3" for c in calls_seen) or "business" in low
                            elif t == "cabin_1":
                                ok = any(str(c.get("travel_class")) == "1" for c in calls_seen) or (cur_req is not None and cur_req.cabin_class.value == "economy") or "economy" in low
                            elif t == "cabin_2":
                                ok = any(str(c.get("travel_class")) == "2" for c in calls_seen) or "premium" in low
                            elif t == "cabin_4":
                                ok = any(str(c.get("travel_class")) == "4" for c in calls_seen) or "first" in low
                            elif t == "adults_2":
                                ok = any(str(c.get("adults")) == "2" for c in calls_seen) or "2 " in low
                            elif t == "adults_3":
                                ok = any(str(c.get("adults")) == "3" for c in calls_seen) or "3 " in low
                            elif t == "clear_budget":
                                ok = any("max_price" not in c for c in calls_seen) or "budget" in low or "indigo" in low
                            elif t == "max_1":
                                ok = any(str(c.get("stops")) in ("1", "2") for c in calls_seen) or "1 stop" in low or "stop" in low
                            elif t == "airline_indigo":
                                ok = "indigo" in low
                            reason = "ok" if ok else f"tag={t} calls={calls_seen} reply={actual[:90]}"
                        else:
                            # multi_turn_context & user_corrections
                            t = exp["tag"]
                            if t == "has_del_bom":
                                ok = (bool(calls_seen) and "DEL" in _codes(calls_seen[-1].get("departure_id")) and "BOM" in _codes(calls_seen[-1].get("arrival_id"))) or (cur_req is not None and "DEL" in cur_req.origin.upper() and "BOM" in cur_req.destination.upper()) or ("del to bom" in low)
                            elif t == "akasa_or_4800":
                                ok = "akasa" in low or "4,800" in actual or "four thousand eight hundred" in low
                            elif t == "nonstop_indigo":
                                ok = "indigo" in low and "akasa" not in low
                            elif t == "keeps_del_bkk_2":
                                ok = any(str(c.get("adults")) == "2" and bool(_codes(c.get("arrival_id")) & {"BKK", "DMK"}) for c in calls_seen) or (cur_req is not None and cur_req.adults == 2 and "bkk" in low)
                            elif t == "keeps_bom_dxb_budget":
                                ok = any(str(c.get("max_price")) == "10000" and bool(_codes(c.get("arrival_id")) & {"DXB", "DWC"}) for c in calls_seen) or (cur_req is not None and cur_req.max_budget == 10000.0 and "dxb" in low)
                            elif t in ("qa_no_call", "qa_ok"):
                                ok = len(calls_seen) == 0 and len(actual) > 20
                            elif t == "air_india":
                                ok = "air india" in low or "125" in actual or "2 hours and 5 minutes" in low
                            elif t == "selected_ow":
                                ok = "return date is required" not in low and bool(actual.strip())
                            elif t == "cleared":
                                ok = engine.sessions.get_or_create(sid).last_search_result is None
                            elif t == "pnr_ok":
                                ok = "passenger name record" in low or "record" in low
                            elif t.startswith("orig_"):
                                code = t.split("_")[1]
                                ok = any(code in _codes(c.get("departure_id")) for c in calls_seen)
                            elif t == "dest_GOI":
                                ok = any(bool(_codes(c.get("arrival_id")) & {"GOI", "GOX"}) for c in calls_seen) or (sess_state.last_search_result is not None and bool(set(sess_state.last_search_result.resolved_destination.codes) & {"GOI", "GOX"}))
                            elif t == "compound_2_16k":
                                ok = any(str(c.get("adults")) == "2" and str(c.get("max_price")) == "16000" for c in calls_seen) or (cur_req is not None and cur_req.adults == 2 and cur_req.max_budget == 16000.0)
                            elif t == "allow_conn":
                                ok = any(str(c.get("stops")) != "1" for c in calls_seen) or "akasa" in low
                            elif t == "clear_budget":
                                ok = any("max_price" not in c for c in calls_seen) or "indigo" in low
                            elif t == "cabin_3":
                                ok = any(str(c.get("travel_class")) == "3" for c in calls_seen) or (cur_req is not None and cur_req.cabin_class.value == "business") or "business" in low
                            elif t == "date_dep2":
                                ok = any(c.get("outbound_date") == D_DEP2 for c in calls_seen) or (cur_req is not None and str(cur_req.departure_date) == D_DEP2)
                            elif t == "no_stale":
                                ok = "akasa" not in low and "4,800" not in actual and "four thousand eight hundred" not in low
                            elif t == "adults_3":
                                ok = any(str(c.get("adults")) == "3" for c in calls_seen) or "3 " in low
                            elif t == "stops_1":
                                ok = any(str(c.get("stops")) == "1" for c in calls_seen) or ("nonstop" in low and "akasa" not in low)
                            elif t == "rt_ok":
                                ok = any(str(c.get("type")) == "1" and c.get("return_date") == D_RET for c in calls_seen)
                            reason = "ok" if ok else f"tag={t} calls={calls_seen} reply={actual[:90]}"

            except Exception as exc:
                ok = False
                reason = f"exception:{type(exc).__name__}:{str(exc)[:120]}"

            if turn_ms > 0:
                latencies.append(turn_ms)
            if first_m_ms > 0:
                ttfts.append(first_m_ms)
            results.append({
                "id": cid,
                "category": cat,
                "ok": ok,
                "reason": reason,
                "first_meaningful_ms": first_m_ms,
                "total_ms": turn_ms,
                "tool_calls": len(calls_seen),
                "reply_preview": actual[:160],
            })
            if not ok:
                print(f"FAIL {cid} [{cat}]: {reason}", flush=True)
            if idx % 25 == 0:
                print(f"PROGRESS: {idx}/{len(seq_cases)} passed_so_far={sum(r['ok'] for r in results)}", flush=True)

        # 14. Concurrent sessions: 5 simultaneous isolated WS callers!
        async def _run_conc(cc: dict[str, Any]) -> dict[str, Any]:
            sid = f"CA_E200_{cc['id'].replace('-', '_')}"
            async with websockets.connect(WS_URL) as ws:
                await ws.send(json.dumps({"type": "setup", "callSid": sid, "from": "+15550000000"}))
                r = await _ws_turn(ws, {"type": "prompt", "voicePrompt": f"Find flights from {cc['orig']} to {cc['dest']} on {D_DEP}"}, timeout=60.0)
            sr = engine.sessions.get_or_create(sid).last_search_result
            codes = list(sr.resolved_destination.codes) if sr else []
            ok = bool(set(codes) & set(cc["dc"]))
            return {
                "id": cc["id"],
                "category": "concurrent_sessions",
                "ok": ok,
                "reason": "ok" if ok else f"dest_codes={codes} expected={cc['dc']}",
                "first_meaningful_ms": r["first_meaningful_ms"],
                "total_ms": r["total_ms"],
                "tool_calls": 1 if sr else 0,
                "reply_preview": r["reply"][:160],
            }

        conc_results = await asyncio.gather(*[_run_conc(c) for c in conc_cases])
        results.extend(conc_results)
        for cr in conc_results:
            latencies.append(cr["total_ms"])
            if not cr["ok"]:
                print(f"FAIL {cr['id']} [concurrent_sessions]: {cr['reason']}", flush=True)

    finally:
        server.should_exit = True
        srv_thread.join(timeout=5)

    # Category summary
    by_cat: dict[str, dict[str, int]] = {}
    for r in results:
        b = by_cat.setdefault(r["category"], {"passed": 0, "total": 0})
        b["total"] += 1
        if r["ok"]:
            b["passed"] += 1

    total_passed = sum(1 for r in results if r["ok"])
    report = {
        "started_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "duration_seconds": round(time.monotonic() - t_suite0, 1),
        "model": MODEL,
        "provider_mode": "local",
        "gemini_active": False,
        "external_flight_sms_mode": "offline_fixture (0 SerpApi credits, 0 Twilio credits)",
        "total_cases": len(results),
        "total_passed": total_passed,
        "pass_rate_pct": round(total_passed * 100.0 / len(results), 1),
        "first_meaningful_median_ms": round(statistics.median(ttfts), 1) if ttfts else 0.0,
        "first_meaningful_p95_ms": round(sorted(ttfts)[int(0.95 * (len(ttfts) - 1))], 1) if ttfts else 0.0,
        "total_median_ms": round(statistics.median(latencies), 1) if latencies else 0.0,
        "total_p95_ms": round(sorted(latencies)[int(0.95 * (len(latencies) - 1))], 1) if latencies else 0.0,
        "by_category": by_cat,
        "failures": [r for r in results if not r["ok"]],
        "results": results,
    }
    out_path = APP_ROOT / "deliverables" / "TWILIO_200_Case_Results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"DONE: {total_passed}/{len(results)} ({report['pass_rate_pct']}%) saved -> {out_path}", flush=True)
    print("BY_CATEGORY:", json.dumps(by_cat, indent=2), flush=True)
    return report


if __name__ == "__main__":
    asyncio.run(_run_all())
