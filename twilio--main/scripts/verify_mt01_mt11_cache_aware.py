"""Independent cache-aware verification of MT-01 and MT-11.

Does NOT modify `scripts/eval_200_conversation_relay.py` or its original JSON results.
Runs a warm-cache DEL->BOM search first (simulating the DOM-01 cache state), then runs
MT-01 and MT-11 through the real FastAPI /ws endpoint on local GPU Qwen3 4B and verifies:
  1. Uncached fixture call OR cache-hit in `last_search_result` with DEL->BOM & 2027-01-20.
  2. Verified `trip_type == one_way` (no stuck "one-way or round-trip?" clarification).
  3. Accurate spoken fare & SMS-first reply without raw URLs.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

APP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_ROOT))

os.environ["AI_PROVIDER_MODE"] = "local"
os.environ["LOCAL_LLM_MODEL"] = "qwen3:4b-instruct-2507-q4_K_M"
os.environ["FLIGHT_SEARCH_MODE"] = "live"
os.environ["TWILIO_VALIDATE_SIGNATURE"] = "false"
os.environ["WS_MAX_MSGS_PER_MIN"] = "600"
os.environ.pop("ADMIN_API_TOKEN", None)

import uvicorn
import websockets

import app.main as main_mod
from app.flight_engine import GlobalFlightSearchEngine, SerpApiFlightClient
from app.flight_engine.handoff import BookingHandoffStore
from app.llm_router import DEFAULT_LOCAL_BASE_URL, LLMRouter, ProviderEndpoint

MODEL = "qwen3:4b-instruct-2507-q4_K_M"
PORT = 8025
WS_URL = f"ws://127.0.0.1:{PORT}/ws"
HTTP_BASE = f"http://127.0.0.1:{PORT}"
DEP = "2027-01-20"
PROGRESS_MARKERS = ("one moment please, i am preparing your answer.", "one moment...")

LAST_CALLS: list[dict[str, Any]] = []


async def _fixture_handler(_p: str, params: dict[str, Any], _t: float):
    LAST_CALLS.append({k: v for k, v in params.items() if k != "api_key"})
    dep = params.get("departure_id", "DEL").split(",")[0]
    arr = params.get("arrival_id", "BOM").split(",")[0]
    dt = params.get("outbound_date", DEP)
    offers = [{
        "flights": [{"departure_airport": {"id": dep, "time": f"{dt} 08:00"}, "arrival_airport": {"id": arr, "time": f"{dt} 10:15"}, "duration": 135, "airline": "IndiGo", "flight_number": "6E 201"}],
        "total_duration": 135,
        "price": 5700,
        "booking_token": "bk_mt_6e",
    }]
    others = [{
        "flights": [
            {"departure_airport": {"id": dep, "time": f"{dt} 21:30"}, "arrival_airport": {"id": "AMD", "time": f"{dt} 22:50"}, "duration": 80, "airline": "Akasa Air", "flight_number": "QP 112"},
            {"departure_airport": {"id": "AMD", "time": f"{dt} 23:45"}, "arrival_airport": {"id": arr, "time": f"{dt} 01:05"}, "duration": 80, "airline": "Akasa Air", "flight_number": "QP 113"},
        ],
        "layovers": [{"id": "AMD", "duration": 55}],
        "total_duration": 215,
        "price": 4800,
        "booking_token": "bk_mt_qp",
    }]
    return 200, {"best_flights": offers, "other_flights": others, "search_metadata": {"google_flights_url": "https://www.google.com/travel/flights?q=mt"}}


async def _ws_turn(ws, prompt: str) -> tuple[str, list[dict[str, Any]], float]:
    LAST_CALLS.clear()
    t0 = time.perf_counter()
    await ws.send(json.dumps({"type": "prompt", "voicePrompt": prompt}))
    toks: list[str] = []
    while True:
        d = json.loads(await asyncio.wait_for(ws.recv(), timeout=45.0))
        if d.get("token"):
            toks.append(d["token"])
        if d.get("last"):
            break
    full = "".join(toks).strip()
    for m in PROGRESS_MARKERS:
        if full.lower().startswith(m):
            full = full[len(m):].strip()
    return full, list(LAST_CALLS), round((time.perf_counter() - t0) * 1000.0, 1)


async def run() -> dict[str, Any]:
    eng = GlobalFlightSearchEngine(client=SerpApiFlightClient(api_key="mt_cache_fixture", async_transport=_fixture_handler, max_retries=0, min_request_interval_seconds=0.0))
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

    checks: list[dict[str, Any]] = []
    try:
        # 1. Warm the engine cache identically to DOM-01 in the 200-case suite
        async with websockets.connect(WS_URL) as ws:
            await ws.send(json.dumps({"type": "setup", "callSid": "CA_MT_WARM", "from": "+15550000000"}))
            _, warm_calls, _ = await _ws_turn(ws, f"Find flights from Delhi to Mumbai on {DEP}")
            print(f"[warm] uncached_fixture_calls={len(warm_calls)}", flush=True)

        # 2. Verify MT-01 and MT-11 with cache-aware assertions
        for cid, turns in [
            ("MT-01_cache_aware", ["I want to fly from Delhi to Mumbai", f"On {DEP}"]),
            ("MT-11_cache_aware", ["Find me a flight from Delhi to Mumbai", f"{DEP}"]),
        ]:
            async with websockets.connect(WS_URL) as ws:
                await ws.send(json.dumps({"type": "setup", "callSid": f"CA_{cid}", "from": "+15550000000"}))
                r, calls, ms = "", [], 0.0
                for p in turns:
                    r, calls, ms = await _ws_turn(ws, p)
                sess = eng.sessions.get_or_create(f"CA_{cid}")
                res = sess.last_search_result if sess else None
                orig_ok = bool(res and "DEL" in res.resolved_origin.codes)
                dest_ok = bool(res and "BOM" in res.resolved_destination.codes)
                date_ok = bool(res and str(res.request.departure_date) == DEP)
                trip_ok = bool(res and res.request.trip_type.value == "one_way")
                cache_hit = (len(calls) == 0) and bool(res)
                reply_ok = ("6E 201" in r) and ("five thousand seven hundred rupees" in r.lower()) and ("sms" in r.lower()) and ("http" not in r.lower())
                passed = orig_ok and dest_ok and date_ok and trip_ok and reply_ok
                item = {
                    "id": cid,
                    "passed": passed,
                    "latency_ms": ms,
                    "uncached_fixture_calls": len(calls),
                    "served_from_engine_cache": cache_hit,
                    "resolved_origin": res.resolved_origin.codes if res else [],
                    "resolved_destination": res.resolved_destination.codes if res else [],
                    "departure_date": str(res.request.departure_date) if res else None,
                    "trip_type": res.request.trip_type.value if res else None,
                    "reply_preview": r[:240],
                }
                checks.append(item)
                print(f"[{'PASS' if passed else 'FAIL'}] {cid}: cache_hit={cache_hit} trip={item['trip_type']} {item['resolved_origin']}->{item['resolved_destination']} ({ms:.0f}ms)", flush=True)
    finally:
        srv.should_exit = True
        th.join(timeout=5)

    out = APP_ROOT / "deliverables" / "TWILIO_MT01_MT11_Cache_Aware_Verification.json"
    summary = {
        "verification": "independent_mt01_mt11_cache_aware",
        "model": MODEL,
        "all_passed": all(c["passed"] for c in checks),
        "checks": checks,
    }
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"SAVED -> {out} (all_passed={summary['all_passed']})", flush=True)
    return summary


if __name__ == "__main__":
    asyncio.run(run())
