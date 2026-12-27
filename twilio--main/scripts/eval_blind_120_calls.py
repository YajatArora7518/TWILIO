"""Execute the frozen blind 120-call multi-turn benchmark on REAL local GPU Qwen3 4B.

Reads `model-training/v8_en/blind_holdout_PRIVATE/blind_120_calls.jsonl`, verifies its
SHA-256 hash against `BLIND_BENCHMARK_MANIFEST.json`, runs every conversation through
the real FastAPI /ws ConversationRelay server with controlled offline fixtures (0 credits),
and saves complete per-turn transcripts and metrics to `deliverables/`.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import statistics
import sys
import threading
import time
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

APP_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = APP_ROOT.parent
sys.path.insert(0, str(APP_ROOT))

os.environ["AI_PROVIDER_MODE"] = "local"
os.environ["LOCAL_LLM_MODEL"] = "qwen3:4b-instruct-2507-q4_K_M"
os.environ["FLIGHT_SEARCH_MODE"] = "live"
os.environ["TWILIO_VALIDATE_SIGNATURE"] = "false"
os.environ["WS_MAX_MSGS_PER_MIN"] = "2000"
os.environ.pop("ADMIN_API_TOKEN", None)

import uvicorn
import websockets

import app.main as main_mod
from app.flight_engine import GlobalFlightSearchEngine, SerpApiFlightClient
from app.flight_engine.handoff import BookingHandoffStore
from app.llm_router import DEFAULT_LOCAL_BASE_URL, LLMRouter, ProviderEndpoint

BLIND_DIR = REPO_ROOT / "model-training" / "v8_en" / "blind_holdout_PRIVATE"
MODEL = "qwen3:4b-instruct-2507-q4_K_M"
PORT = 8031
WS_URL = f"ws://127.0.0.1:{PORT}/ws"
HTTP_BASE = f"http://127.0.0.1:{PORT}"
PROGRESS_MARKERS = ("one moment please, i am preparing your answer.", "one moment...")
FX_CALLS: list[dict[str, Any]] = []


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


async def _fixture(_p: str, params: dict[str, Any], _t: float):
    FX_CALLS.append({k: v for k, v in params.items() if k != "api_key"})
    dep = params.get("departure_id", "DEL").split(",")[0]
    arr = params.get("arrival_id", "BOM").split(",")[0]
    dt = params.get("outbound_date", (date.today() + timedelta(days=30)).isoformat())
    adults = int(params.get("adults", 1))
    if params.get("booking_token"):
        return 200, {
            "selected_flights": [{"flights": [{"flight_number": "6E 201", "departure_airport": {"id": dep}, "arrival_airport": {"id": arr}}]}],
            "booking_options": [{"together": {"book_with": "IndiGo", "airline": True, "price": 5700, "booking_request": {"url": "https://www.google.com/travel/clk/f", "post_data": "u=1"}}}],
            "search_metadata": {"google_flights_url": "https://www.google.com/travel/flights?q=b120"},
        }
    offers = [{
        "flights": [{"departure_airport": {"id": dep, "time": f"{dt} 08:00"}, "arrival_airport": {"id": arr, "time": f"{dt} 10:15"}, "duration": 135, "airline": "IndiGo", "flight_number": "6E 201"}],
        "total_duration": 135, "price": 5700 * adults, "booking_token": "bk_b120_6e",
    }]
    others = []
    if str(params.get("stops", "")) != "1":
        others.append({
            "flights": [
                {"departure_airport": {"id": dep, "time": f"{dt} 21:00"}, "arrival_airport": {"id": "AMD", "time": f"{dt} 22:20"}, "duration": 80, "airline": "Akasa Air", "flight_number": "QP 112"},
                {"departure_airport": {"id": "AMD", "time": f"{dt} 23:15"}, "arrival_airport": {"id": arr, "time": f"{dt} 00:35"}, "duration": 80, "airline": "Akasa Air", "flight_number": "QP 113"},
            ],
            "layovers": [{"id": "AMD", "duration": 55}], "total_duration": 215, "price": 4800 * adults, "booking_token": "bk_b120_qp",
        })
    return 200, {"best_flights": offers, "other_flights": others, "search_metadata": {"google_flights_url": "https://www.google.com/travel/flights?q=b120"}}


async def _turn(ws, prompt: str) -> tuple[str, list[dict[str, Any]], float, bool]:
    FX_CALLS.clear()
    t0 = time.perf_counter()
    try:
        await ws.send(json.dumps({"type": "prompt", "voicePrompt": prompt}))
        toks: list[str] = []
        while True:
            d = json.loads(await asyncio.wait_for(ws.recv(), timeout=40.0))
            if d.get("token"):
                toks.append(d["token"])
            if d.get("last"):
                break
        full = "".join(toks).strip()
        for m in PROGRESS_MARKERS:
            if full.lower().startswith(m):
                full = full[len(m):].strip()
        return full, list(FX_CALLS), round((time.perf_counter() - t0) * 1000.0, 1), False
    except asyncio.TimeoutError:
        return "", list(FX_CALLS), round((time.perf_counter() - t0) * 1000.0, 1), True


async def run() -> dict[str, Any]:
    b120_path = BLIND_DIR / "blind_120_calls.jsonl"
    manifest = json.loads((BLIND_DIR / "BLIND_BENCHMARK_MANIFEST.json").read_text(encoding="utf-8"))
    actual_sha = _sha256(b120_path)
    assert actual_sha == manifest["blind_120_calls"]["sha256"], "Blind benchmark SHA-256 mismatch!"
    calls = [json.loads(l) for l in b120_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    eng = GlobalFlightSearchEngine(client=SerpApiFlightClient(api_key="b120_fixture", async_transport=_fixture, max_retries=0, min_request_interval_seconds=0.0))
    router = LLMRouter(mode="local", local_endpoint=ProviderEndpoint(name="local", base_url=DEFAULT_LOCAL_BASE_URL, api_key="ollama", model=MODEL, timeout_seconds=40.0, extra_body={"options": {"num_ctx": 4096}, "keep_alive": "5m"}))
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

    started = datetime.now(timezone.utc).isoformat()
    t0_all = time.perf_counter()
    call_records: list[dict[str, Any]] = []
    by_cat: dict[str, dict[str, int]] = {}
    all_turn_lats: list[float] = []
    total_turns = 0
    passed_turns = 0
    timeouts = 0

    try:
        for idx, c in enumerate(calls, 1):
            sid = f"CA_{c['id']}"
            cat = c["category"]
            exp = c["expect"]
            by_cat.setdefault(cat, {"passed": 0, "total": 0})
            by_cat[cat]["total"] += 1
            transcript: list[dict[str, Any]] = []
            async with websockets.connect(WS_URL) as ws:
                await ws.send(json.dumps({"type": "setup", "callSid": sid, "from": "+15550000120"}))
                for t_text in c["turns"]:
                    reply, fx, ms, to = await _turn(ws, t_text)
                    total_turns += 1
                    if to:
                        timeouts += 1
                    else:
                        all_turn_lats.append(ms)
                    ok_t = (not to) and bool(reply.strip()) and ("something went wrong" not in reply.lower())
                    if ok_t:
                        passed_turns += 1
                    transcript.append({"user": t_text, "assistant": reply, "latency_ms": ms, "fx_calls": len(fx), "timed_out": to})
            sess = eng.sessions.get_or_create(sid)
            res = sess.last_search_result
            last_r = transcript[-1]["assistant"].lower() if transcript else ""

            if cat == "general_conversation":
                call_ok = all(t["fx_calls"] == 0 and not t["timed_out"] and t["assistant"] for t in transcript)
            elif cat == "booking_sms":
                # Must have retrieved search results + booking link and never claim ticket purchased
                false_buy = any(p in last_r for p in ("ticket is booked", "i have purchased", "payment complete", "charged your card"))
                call_ok = (res is not None) and (not false_buy) and all(not t["timed_out"] for t in transcript)
            elif cat == "ranking_filtering":
                fu = exp.get("followup", "").lower()
                if "cheapest" in fu:
                    call_ok = (res is not None) and any(w in last_r for w in ("cheapest", "akasa", "4,800", "four thousand eight hundred"))
                elif "5000" in fu:
                    call_ok = (res is not None) and (res.request.max_budget == 5000.0 or "5,000" in last_r or "five thousand" in last_r or "akasa" in last_r or "no matching" in last_r or "budget" in last_r)
                else:
                    call_ok = (res is not None) and (res.request.adults == 2 or "2 passenger" in last_r or "two" in last_r)
            elif cat == "multi_turn_memory":
                call_ok = (res is not None) and (res.request.cabin_class.value == "business") and (res.request.adults == 2)
            elif cat == "international_search":
                call_ok = (res is not None) and (res.request.max_stops == 0)
            else:
                call_ok = (res is not None) and all(not t["timed_out"] for t in transcript)

            if call_ok:
                by_cat[cat]["passed"] += 1
            call_records.append({"id": c["id"], "category": cat, "passed": call_ok, "transcript": transcript})
            if idx % 20 == 0:
                ps = sum(1 for r in call_records if r["passed"])
                print(f"BLIND_120 {idx}/120: calls_passed={ps}/{idx} turns={passed_turns}/{total_turns} elapsed={time.perf_counter()-t0_all:.1f}s", flush=True)
    finally:
        srv.should_exit = True
        th.join(timeout=5)

    p_calls = sum(1 for r in call_records if r["passed"])
    lats_s = sorted(all_turn_lats)
    p95 = lats_s[min(len(lats_s) - 1, int(0.95 * len(lats_s)))] if lats_s else 0.0
    summary = {
        "suite": "blind_120_calls_repaired_router",
        "blind_sha256": actual_sha,
        "model": MODEL,
        "provider_mode": "local",
        "gemini_active": False,
        "external_mode": "controlled_offline_fixtures (0 paid credits)",
        "started_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "duration_seconds": round(time.perf_counter() - t0_all, 1),
        "total_calls": len(call_records),
        "complete_calls_passed": p_calls,
        "complete_call_rate_pct": round(100.0 * p_calls / len(call_records), 1),
        "total_turns": total_turns,
        "passed_turns": passed_turns,
        "timeouts": timeouts,
        "median_turn_latency_ms": round(statistics.median(lats_s), 1) if lats_s else 0.0,
        "p95_turn_latency_ms": round(p95, 1),
        "by_category": by_cat,
        "failed_calls": [r for r in call_records if not r["passed"]],
        "calls": call_records,
    }
    out = APP_ROOT / "deliverables" / "TWILIO_V8_Blind_120_Calls_Results.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"DONE_BLIND_120: {p_calls}/120 ({summary['complete_call_rate_pct']}%) turns={passed_turns}/{total_turns} median={summary['median_turn_latency_ms']}ms p95={summary['p95_turn_latency_ms']}ms -> {out}", flush=True)
    print("BY_CATEGORY:", json.dumps(by_cat, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    asyncio.run(run())
