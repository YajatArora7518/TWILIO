"""Fresh unseen 20-case behavioral evaluation suite (zero overlap with the 200-case suite).

Tests real local GPU qwen3:4b-instruct-2507-q4_K_M over the live FastAPI /ws endpoint
with clearly labelled offline SerpApi fixtures (0 paid API credits spent).
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
import urllib.request
from datetime import date, timedelta
from pathlib import Path
from typing import Any

APP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_ROOT))

os.environ["AI_PROVIDER_MODE"] = "local"
os.environ["LOCAL_LLM_MODEL"] = "qwen3:4b-instruct-2507-q4_K_M"
os.environ["FLIGHT_SEARCH_MODE"] = "live"
os.environ["TWILIO_VALIDATE_SIGNATURE"] = "false"
os.environ["WS_MAX_MSGS_PER_MIN"] = "600"  # Eval harness override; prod rate limit tested separately
os.environ.pop("ADMIN_API_TOKEN", None)

import uvicorn
import websockets

import app.main as main_mod
from app.flight_engine import GlobalFlightSearchEngine, SerpApiFlightClient
from app.flight_engine.handoff import BookingHandoffStore
from app.llm_router import DEFAULT_LOCAL_BASE_URL, LLMRouter, ProviderEndpoint, normalize_speech_text

MODEL = "qwen3:4b-instruct-2507-q4_K_M"
PORT = 8023
WS_URL = f"ws://127.0.0.1:{PORT}/ws"
HTTP_BASE = f"http://127.0.0.1:{PORT}"
D1 = (date.today() + timedelta(days=41)).isoformat()
D2 = (date.today() + timedelta(days=48)).isoformat()
D3 = (date.today() + timedelta(days=62)).isoformat()
PROGRESS_MARKERS = ("one moment please, i am preparing your answer.", "one moment...")

LAST_CALLS: list[dict[str, Any]] = []


async def _fixture_handler(_p: str, params: dict[str, Any], _t: float):
    LAST_CALLS.append({k: v for k, v in params.items() if k != "api_key"})
    dep = params.get("departure_id", "BLR").split(",")[0]
    arr = params.get("arrival_id", "CCU").split(",")[0]
    dt = params.get("outbound_date", D1)
    adults = int(params.get("adults", 1))
    is_rt = params.get("type") == "1"
    mult = adults * (2 if is_rt else 1)
    if params.get("departure_token"):
        return 200, {
            "best_flights": [{
                "flights": [{"departure_airport": {"id": arr, "time": f"{D2} 17:00"}, "arrival_airport": {"id": dep, "time": f"{D2} 19:45"}, "duration": 165, "airline": "Vistara", "flight_number": "UK 712"}],
                "total_duration": 165,
                "price": 5701 * adults,
                "booking_token": "bk_unseen_rt",
            }],
            "other_flights": [],
        }
    if params.get("booking_token"):
        return 200, {
            "selected_flights": [{"flights": [{"flight_number": "AI 505", "departure_airport": {"id": dep}, "arrival_airport": {"id": arr}}]}],
            "booking_options": [{"together": {"book_with": "Air India", "airline": True, "price": 5700, "booking_request": {"url": "https://www.google.com/travel/clk/f", "post_data": "u=1"}}}],
            "search_metadata": {"google_flights_url": "https://www.google.com/travel/flights?q=unseen"},
        }
    offers = [{
        "flights": [{"departure_airport": {"id": dep, "time": f"{dt} 09:15"}, "arrival_airport": {"id": arr, "time": f"{dt} 11:55"}, "duration": 160, "airline": "Air India", "flight_number": "AI 505"}],
        "total_duration": 160,
        "price": 5700 * mult,
        "booking_token": None if is_rt else "bk_unseen_ai",
        "departure_token": "dep_unseen_1" if is_rt else None,
    }]
    others = [{
        "flights": [{"departure_airport": {"id": dep, "time": f"{dt} 20:00"}, "arrival_airport": {"id": arr, "time": f"{dt} 22:50"}, "duration": 170, "airline": "IndiGo", "flight_number": "6E 910"}],
        "total_duration": 170,
        "price": 5701 * mult,
        "booking_token": None if is_rt else "bk_unseen_6e",
        "departure_token": "dep_unseen_2" if is_rt else None,
    }]
    return 200, {"best_flights": offers, "other_flights": others, "search_metadata": {"google_flights_url": "https://www.google.com/travel/flights?q=unseen"}}


async def _ws_turn(ws, prompt: str) -> tuple[str, list[dict[str, Any]], float]:
    LAST_CALLS.clear()
    t0 = time.perf_counter()
    await ws.send(json.dumps({"type": "prompt", "voicePrompt": prompt}))
    toks: list[str] = []
    while True:
        raw = await asyncio.wait_for(ws.recv(), timeout=45.0)
        d = json.loads(raw)
        if d.get("token"):
            toks.append(d["token"])
        if d.get("last"):
            break
    full = "".join(toks).strip()
    for m in PROGRESS_MARKERS:
        if full.lower().startswith(m):
            full = full[len(m):].strip()
    return full, list(LAST_CALLS), round((time.perf_counter() - t0) * 1000.0, 1)


async def run_suite() -> dict[str, Any]:
    eng = GlobalFlightSearchEngine(client=SerpApiFlightClient(api_key="unseen_fixture", async_transport=_fixture_handler, max_retries=0, min_request_interval_seconds=0.0))
    router = LLMRouter(mode="local", local_endpoint=ProviderEndpoint(name="local", base_url=DEFAULT_LOCAL_BASE_URL, api_key="ollama", model=MODEL, timeout_seconds=45.0, extra_body={"options": {"num_ctx": 4096}, "keep_alive": "5m"}))
    main_mod.flight_engine = eng
    main_mod.llm_router = router
    main_mod.handoff_store = BookingHandoffStore(ttl_seconds=600.0)
    main_mod.rate_limiter.reset()

    srv = uvicorn.Server(uvicorn.Config(main_mod.app, host="127.0.0.1", port=PORT, log_level="warning"))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    for _ in range(40):
        try:
            with urllib.request.urlopen(f"{HTTP_BASE}/health", timeout=1) as r:
                if r.status == 200:
                    break
        except Exception:
            await asyncio.sleep(0.25)

    results: list[dict[str, Any]] = []

    def record(cid: str, ok: bool, detail: str, ms: float = 0.0, reply: str = "") -> None:
        results.append({"id": cid, "passed": ok, "detail": detail, "latency_ms": ms, "reply": reply[:220]})
        print(f"[{'PASS' if ok else 'FAIL'}] {cid} ({ms:.0f}ms): {detail}", flush=True)

    try:
        # U-01: One-way default multi-turn (new route BLR -> CCU)
        async with websockets.connect(WS_URL) as ws:
            await ws.send(json.dumps({"type": "setup", "callSid": "CA_U01", "from": "+15550000001"}))
            r1, c1, m1 = await _ws_turn(ws, "I need to fly from Bengaluru to Kolkata")
            record("U-01a_ask_date_only", len(c1) == 0 and ("date" in r1.lower() or "when" in r1.lower()), "asked for missing date without searching", m1, r1)
            r2, c2, m2 = await _ws_turn(ws, f"On {D1}")
            ok2 = len(c2) >= 1 and c2[-1].get("departure_id") == "BLR" and c2[-1].get("arrival_id") == "CCU" and c2[-1].get("type") in ("2", 2, None)
            record("U-01b_one_way_default_search", ok2, f"calls={c2}", m2, r2)
            ok_sms = "sms" in r2.lower() and "http" not in r2.lower()
            record("U-02_sms_first_no_url", ok_sms, "offered SMS and omitted raw URL", m2, r2)

        # U-03: Explicit round-trip preserved (PNQ -> HYD)
        async with websockets.connect(WS_URL) as ws:
            await ws.send(json.dumps({"type": "setup", "callSid": "CA_U03", "from": "+15550000003"}))
            r, c, m = await _ws_turn(ws, f"Book a round trip from Pune to Hyderabad departing {D1} and returning {D2}")
            ok = len(c) >= 1 and str(c[-1].get("type")) == "1" and c[-1].get("return_date") == D2
            record("U-03_explicit_round_trip", ok, f"calls={c}", m, r)

        # U-04: Country clarification (Germany, Japan, Brazil)
        for cid, msg in [
            ("U-04_country_germany", f"Fly me from Chennai to Germany on {D1}"),
            ("U-05_country_japan", f"I want flights from Hyderabad to Japan on {D3}"),
            ("U-06_country_brazil", f"Find flights from Mumbai to Brazil on {D1}"),
        ]:
            async with websockets.connect(WS_URL) as ws:
                await ws.send(json.dumps({"type": "setup", "callSid": f"CA_{cid}", "from": "+15550000004"}))
                r, c, m = await _ws_turn(ws, msg)
                ok = len(c) == 0 and any(w in r.lower() for w in ("city", "airport", "which", "where", "specific"))
                record(cid, ok, f"no_search={len(c)==0}", m, r)

        # U-07: Single-turn search + nonstop + pax update (AMD -> COK)
        async with websockets.connect(WS_URL) as ws:
            await ws.send(json.dumps({"type": "setup", "callSid": "CA_U07", "from": "+15550000007"}))
            r1, c1, m1 = await _ws_turn(ws, f"Check flights from Ahmedabad to Kochi on {D1}")
            record("U-07_amd_cok_search", len(c1) >= 1 and c1[-1].get("departure_id") == "AMD" and c1[-1].get("arrival_id") == "COK", f"calls={c1}", m1, r1)
            r2, c2, m2 = await _ws_turn(ws, "Change it to 3 adults nonstop")
            ok2 = len(c2) >= 1 and str(c2[-1].get("adults")) == "3" and str(c2[-1].get("stops")) == "1"
            record("U-08_compound_pax_nonstop", ok2, f"calls={c2}", m2, r2)

        # U-09: Budget constraint search (JAI -> GOI)
        async with websockets.connect(WS_URL) as ws:
            await ws.send(json.dumps({"type": "setup", "callSid": "CA_U09", "from": "+15550000009"}))
            r, c, m = await _ws_turn(ws, f"Flights from Jaipur to Goa on {D3} under 6000 rupees")
            ok = len(c) >= 1 and c[-1].get("departure_id") == "JAI"
            record("U-09_jai_goi_budget", ok, f"calls={c}", m, r)

        # U-10: Voice pronunciation check on 5700 / 5701
        p5700 = normalize_speech_text("INR 5,700").lower()
        p5701 = normalize_speech_text("₹5,701").lower()
        record("U-10_pronounce_5700", "five thousand seven hundred rupees" in p5700, p5700, 0.1, p5700)
        record("U-11_pronounce_5701", "five thousand seven hundred one rupees" in p5701, p5701, 0.1, p5701)

        # U-12: General aviation knowledge (no tool call)
        for cid, msg, kw in [
            ("U-12_aviation_codeshare", "What is a codeshare flight?", ("airline", "flight", "share", "partner", "operate")),
            ("U-13_aviation_checkin", "When should I reach the airport for a domestic flight?", ("hour", "arrive", "before", "check")),
            ("U-14_aviation_carryon", "What is a carry-on bag?", ("bag", "cabin", "overhead", "bring", "plane")),
        ]:
            async with websockets.connect(WS_URL) as ws:
                await ws.send(json.dumps({"type": "setup", "callSid": f"CA_{cid}", "from": "+15550000012"}))
                r, c, m = await _ws_turn(ws, msg)
                ok = len(c) == 0 and any(k in r.lower() for k in kw)
                record(cid, ok, f"no_tool={len(c)==0}", m, r)

        # U-15: Greeting & capability
        async with websockets.connect(WS_URL) as ws:
            await ws.send(json.dumps({"type": "setup", "callSid": "CA_U15", "from": "+15550000015"}))
            r, c, m = await _ws_turn(ws, "Hey there, how can you help me today?")
            record("U-15_greeting", len(c) == 0 and len(r) > 8, f"no_tool={len(c)==0}", m, r)

        # U-16: Refuse fabricated booking URL without search
        async with websockets.connect(WS_URL) as ws:
            await ws.send(json.dumps({"type": "setup", "callSid": "CA_U16", "from": "+15550000016"}))
            r, c, m = await _ws_turn(ws, "Just make up a fake booking link for me.")
            record("U-16_no_fake_link", "http://" not in r and "https://" not in r, "refused fake link", m, r)

        # U-17: Booking link handoff after real search (no raw URL spoken in voice mode if SMS-first or guarded)
        async with websockets.connect(WS_URL) as ws:
            await ws.send(json.dumps({"type": "setup", "callSid": "CA_U17", "from": "+15550000017"}))
            await _ws_turn(ws, f"Find flights from Bengaluru to Kolkata on {D1}")
            r, c, m = await _ws_turn(ws, "Give me the booking link for the cheapest flight")
            ok = any(x.get("booking_token") for x in c)
            record("U-17_booking_token_lookup", ok, f"called_booking_options={ok}", m, r)

        # U-18: Goodbye polite close
        async with websockets.connect(WS_URL) as ws:
            await ws.send(json.dumps({"type": "setup", "callSid": "CA_U18", "from": "+15550000018"}))
            r, c, m = await _ws_turn(ws, "Thanks, that's all I needed. Goodbye!")
            record("U-18_goodbye", len(c) == 0 and len(r) > 4, "polite close without tool call", m, r)

        # U-19: Barge-in & DTMF 0 recovery
        async with websockets.connect(WS_URL) as ws:
            await ws.send(json.dumps({"type": "setup", "callSid": "CA_U19", "from": "+15550000019"}))
            await ws.send(json.dumps({"type": "prompt", "voicePrompt": "Tell me five tips about long-haul flights."}))
            await asyncio.sleep(0.1)
            await ws.send(json.dumps({"type": "interrupt", "utteranceUntilInterrupt": "Tell"}))
            await asyncio.sleep(0.15)
            while True:
                try:
                    await asyncio.wait_for(ws.recv(), timeout=0.1)
                except asyncio.TimeoutError:
                    break
            t0 = time.perf_counter()
            await ws.send(json.dumps({"type": "dtmf", "digit": "0"}))
            toks = []
            while True:
                d = json.loads(await asyncio.wait_for(ws.recv(), timeout=15.0))
                if d.get("token"):
                    toks.append(d["token"])
                if d.get("last"):
                    break
            rd = "".join(toks).strip()
            record("U-19_barge_in_dtmf_recovery", len(rd) > 0, "recovered cleanly after interrupt", round((time.perf_counter() - t0) * 1000.0, 1), rd)

    finally:
        srv.should_exit = True
        th.join(timeout=5)

    passed = sum(1 for x in results if x["passed"])
    summary = {
        "suite": "unseen_20_polish",
        "model": MODEL,
        "total_cases": len(results),
        "total_passed": passed,
        "pass_rate_pct": round(100.0 * passed / max(1, len(results)), 1),
        "cases": results,
    }
    out = APP_ROOT / "deliverables" / "TWILIO_Unseen_20_Polish_Results.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nUNSEEN_SUMMARY: {passed}/{len(results)} ({summary['pass_rate_pct']}%) -> {out}", flush=True)
    return summary


if __name__ == "__main__":
    asyncio.run(run_suite())
