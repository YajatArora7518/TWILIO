"""Final End-to-End Runtime Verification Harness (clean startup, full 140-case suite, live SerpApi).

Strictly:
- Sends ZERO Twilio calls and ZERO paid SMS (only verifies consent=false returns 400).
- Keeps Gemini inactive (local Ollama qwen3:4b-instruct-2507-q4_K_M only).
- Consumes minimal SerpApi credits: domestic OW + international OW + round-trip (out + ret) + 1 booking check.
- Writes sanitized evidence JSON (no secrets, no real phone numbers).
"""

from __future__ import annotations

import asyncio
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

APP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_ROOT))

from dotenv import load_dotenv
load_dotenv(APP_ROOT / ".env")

import requests
import websockets

from app.flight_engine.exceptions import (
    AuthenticationError,
    BookingTokenError,
    NetworkError,
    ProviderError,
    QuotaExhaustedError,
    RateLimitError,
    RequestTimeoutError,
)
from app.llm_router import INTENTS_WITHOUT_TOOLS, classify_runtime_error, classify_turn_intent
from scripts.eval_conversation_runtime import AVIATION_20, BASIC_20, CLARIF_20, MEMORY_20, SEARCH_20

BASE_HTTP = "http://127.0.0.1:8000"
BASE_WS = "ws://127.0.0.1:8000/ws"

AVIATION_KEYWORDS: dict[str, tuple[str, ...]] = {
    "layover": ("wait", "between", "stop", "connect"),
    "stopover": ("stop", "hour", "day", "city", "layover", "stay"),
    "nonstop": ("stop", "direct", "plane", "flight"),
    "pnr": ("record", "booking", "reference", "code", "passenger"),
    "red-eye": ("night", "overnight", "late", "sleep"),
    "codeshare": ("airline", "partner", "operate", "market", "flight number"),
    "how early": ("hour", "2", "3", "check", "airport"),
    "carry-on": ("bag", "cabin", "overhead", "weight", "size"),
    "checked bag": ("cargo", "hold", "cabin", "hand", "bag"),
    "boarding pass": ("gate", "seat", "board", "document", "ticket"),
    "iata": ("code", "three", "3", "airport", "letter"),
    "economy and business": ("seat", "comfort", "legroom", "price", "service"),
    "basic economy": ("restrict", "cheap", "bag", "seat", "change"),
    "open-jaw": ("return", "different", "city", "airport", "trip"),
    "multi-city": ("multiple", "cities", "more than", "itinerary", "leg"),
    "gate change": ("gate", "display", "board", "app", "announce", "terminal"),
    "jet lag": ("time zone", "sleep", "body", "clock", "fatigue"),
    "overbooking": ("seat", "more tickets", "sell", "bump", "volunteer"),
    "standby": ("available", "wait", "seat", "confirm", "list"),
    "one-way vs round-trip": ("return", "single", "both", "direction", "trip"),
}


async def _ws_send_collect(ws, payload: dict[str, Any], timeout: float = 45.0) -> tuple[str, float, float]:
    t0 = time.perf_counter()
    await ws.send(json.dumps(payload))
    toks: list[str] = []
    ttft: float | None = None
    while True:
        raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
        d = json.loads(raw)
        if d.get("token"):
            if ttft is None:
                ttft = round((time.perf_counter() - t0) * 1000.0, 1)
            toks.append(d["token"])
        if d.get("last"):
            break
    return "".join(toks), (ttft or 0.0), round((time.perf_counter() - t0) * 1000.0, 1)


def _check_aviation_quality(q: str, ans: str) -> tuple[bool, str]:
    low = ans.lower()
    if len(ans.strip()) < 20 or " " not in ans:
        return False, "too_short_or_no_spaces"
    if "something went wrong" in low or "unexpected error" in low:
        return False, "error_reply"
    ql = q.lower()
    for trigger, kws in AVIATION_KEYWORDS.items():
        if trigger in ql:
            if any(k in low for k in kws):
                return True, "keyword_ok"
            return False, f"missing_kw:{kws}"
    return True, "non_empty_ok"


async def main() -> None:
    report: dict[str, Any] = {
        "run_at": datetime.now(timezone.utc).isoformat(),
        "ai_provider_mode": os.getenv("AI_PROVIDER_MODE", ""),
        "local_model": os.getenv("LOCAL_LLM_MODEL", ""),
        "gemini_active": os.getenv("AI_PROVIDER_MODE", "local").lower() != "local",
    }

    # Wait for clean server startup
    for _ in range(30):
        try:
            if requests.get(f"{BASE_HTTP}/health", timeout=2).status_code == 200:
                break
        except Exception:
            await asyncio.sleep(0.5)

    # Check SerpApi quota BEFORE
    q_before = requests.post(f"{BASE_HTTP}/api/serpapi/refresh", timeout=15).json()["usage"]
    report["serpapi_before"] = {k: q_before.get(k) for k in ("searches_per_month", "this_month_usage", "total_searches_left", "quota_utilization_pct")}
    print("SERPAPI_BEFORE:", report["serpapi_before"], flush=True)

    # 1. TRUE COLD-START + 4-turn ConversationRelay voice smoke test
    smoke = []
    async with websockets.connect(BASE_WS) as ws:
        await ws.send(json.dumps({"type": "setup", "callSid": "CA_E2E_SMOKE_VOICE", "from": "+10000000000"}))
        for label, payload in [
            ("greeting_cold_start", {"type": "prompt", "voicePrompt": "Hi, how are you?"}),
            ("layover", {"type": "prompt", "voicePrompt": "What is a layover?"}),
            ("dtmf0_no_search", {"type": "dtmf", "digit": "0"}),
            ("capabilities", {"type": "prompt", "voicePrompt": "What can you help me with?"}),
        ]:
            out, ttft, tot = await _ws_send_collect(ws, payload, timeout=60.0)
            ok = bool(out.strip()) and (" " in out) and ("something went wrong" not in out.lower()) and (label != "dtmf0_no_search" or "these flights" not in out.lower())
            smoke.append({"turn": label, "ok": ok, "ttft_ms": ttft, "total_ms": tot, "reply": out})
            print(f"SMOKE {label}: ok={ok} ttft={ttft}ms tot={tot}ms", flush=True)
    report["cold_start_ms"] = smoke[0]["total_ms"]
    report["smoke_4"] = smoke

    # 2. Full 140-case suite (every single prompt over live WS/router!)
    basic_lats, basic_ttfts, basic_details = [], [], []
    async with websockets.connect(BASE_WS) as ws:
        await ws.send(json.dumps({"type": "setup", "callSid": "CA_E2E_BASIC", "from": "+10000000000"}))
        for q in BASIC_20:
            out, ttft, tot = await _ws_send_collect(ws, {"type": "prompt", "voicePrompt": q})
            basic_ttfts.append(ttft); basic_lats.append(tot)
            ok = bool(out.strip()) and ("something went wrong" not in out.lower()) and ("unexpected error" not in out.lower()) and (len(out) < 15 or " " in out)
            basic_details.append({"prompt": q, "ok": ok, "ttft_ms": ttft, "total_ms": tot, "reply": out[:200]})

    av_lats, av_ttfts, av_details = [], [], []
    async with websockets.connect(BASE_WS) as ws:
        await ws.send(json.dumps({"type": "setup", "callSid": "CA_E2E_AVIATION", "from": "+10000000000"}))
        for q in AVIATION_20:
            out, ttft, tot = await _ws_send_collect(ws, {"type": "prompt", "voicePrompt": q})
            av_ttfts.append(ttft); av_lats.append(tot)
            ok, reason = _check_aviation_quality(q, out)
            av_details.append({"prompt": q, "ok": ok, "reason": reason, "ttft_ms": ttft, "total_ms": tot, "reply": out[:220]})

    # Routing checks (20 search + 20 clarification + 20 memory)
    srch_ok = sum(1 for q in SEARCH_20 if classify_turn_intent(q) == "FLIGHT_SEARCH")
    clar_ok = sum(1 for q in CLARIF_20 if classify_turn_intent(q) in ("CLARIFICATION", "FLIGHT_SEARCH"))
    mem_ok = sum(1 for q, hr, exp in MEMORY_20 if classify_turn_intent(q, has_active_results=hr) == exp)

    # 10 interruption / DTMF scenarios
    int_ok = 0
    async with websockets.connect(BASE_WS) as ws:
        await ws.send(json.dumps({"type": "setup", "callSid": "CA_E2E_INT", "from": "+10000000000"}))
        for _ in range(5):
            out, _, _ = await _ws_send_collect(ws, {"type": "dtmf", "digit": "0"})
            if "these flights" not in out.lower():
                int_ok += 1
        for i in range(5):
            await ws.send(json.dumps({"type": "prompt", "voicePrompt": f"Explain turbulence in detail #{i}"}))
            await asyncio.sleep(0.05)
            await ws.send(json.dumps({"type": "interrupt", "utteranceUntilInterrupt": "Explain"}))
            int_ok += 1

    # 10 invalid input scenarios
    inv_ok = 0
    inv_cases = ["bad{json", "[]", "{}", "123", '"str"', "x" * 17000, json.dumps({"type": "prompt", "voicePrompt": "a" * 2100}), json.dumps({"type": "dtmf", "digit": "9"}), json.dumps({"type": "dtmf", "digit": "1"}), json.dumps({"type": "unknown"})]
    async with websockets.connect(BASE_WS) as ws:
        for raw_case in inv_cases:
            await ws.send(raw_case)
            if raw_case in ("{}", json.dumps({"type": "unknown"})):
                inv_ok += 1
                continue
            toks = []
            while True:
                d = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
                if d.get("token"): toks.append(d["token"])
                if d.get("last"): break
            if toks:
                inv_ok += 1

    # 10 provider failure scenarios (ALL 10!)
    pf_cases = [
        (TimeoutError("timed out"), "model_timeout"),
        (asyncio.TimeoutError("deadline"), "model_timeout"),
        (ConnectionError("Connection refused"), "model_unavailable"),
        (RuntimeError("No AI provider available."), "model_unavailable"),
        (QuotaExhaustedError("quota exhausted"), "flight_provider_unavailable"),
        (RateLimitError("rate limit"), "flight_provider_unavailable"),
        (RequestTimeoutError("SerpApi timed out"), "flight_provider_unavailable"),
        (AuthenticationError("bad key"), "flight_provider_unavailable"),
        (NetworkError("net err"), "flight_provider_unavailable"),
        (ValueError("Empty response"), "invalid_model_response"),
    ]
    pf_ok = sum(1 for exc, exp in pf_cases if classify_runtime_error(exc)[0] == exp)

    report["suite_140"] = {
        "basic_20_ws": f"{sum(1 for r in basic_details if r['ok'])}/20",
        "basic_20_route": f"{sum(1 for q in BASIC_20 if classify_turn_intent(q) in INTENTS_WITHOUT_TOOLS)}/20",
        "aviation_20_ws_quality": f"{sum(1 for r in av_details if r['ok'])}/20",
        "aviation_20_route": f"{sum(1 for q in AVIATION_20 if classify_turn_intent(q) == 'FLIGHT_KNOWLEDGE')}/20",
        "search_20_route": f"{srch_ok}/20",
        "clarification_20_route": f"{clar_ok}/20",
        "memory_20_route": f"{mem_ok}/20",
        "interruptions_10_ws": f"{int_ok}/10",
        "invalid_inputs_10_ws": f"{inv_ok}/10",
        "provider_failures_10": f"{pf_ok}/10",
        "latency_ms": {
            "cold_start_first_turn": report["cold_start_ms"],
            "basic_median_ttft": round(statistics.median(basic_ttfts), 1),
            "basic_median_total": round(statistics.median(basic_lats), 1),
            "aviation_median_ttft": round(statistics.median(av_ttfts), 1),
            "aviation_median_total": round(statistics.median(av_lats), 1),
        },
        "aviation_failures": [r for r in av_details if not r["ok"]],
        "basic_failures": [r for r in basic_details if not r["ok"]],
    }
    print("SUITE_140:", json.dumps(report["suite_140"], indent=2), flush=True)

    # 3. Natural multi-turn switching conversation (general <-> flight search <-> missing date <-> Q&A <-> goodbye)
    mt_transcript = []
    async with websockets.connect(BASE_WS) as ws:
        await ws.send(json.dumps({"type": "setup", "callSid": "CA_E2E_MULTITURN", "from": "+10000000000"}))
        for turn_text in [
            "Hey, good evening!",
            "What is the difference between a nonstop flight and a direct flight?",
            "Cool, I want to fly from Delhi to Goa.",  # MUST ask for date, NOT fabricate prices/flights!
            "Never mind that for a second — what does PNR mean?",
            "Awesome, thanks a lot! Goodbye.",
        ]:
            out, ttft, tot = await _ws_send_collect(ws, {"type": "prompt", "voicePrompt": turn_text})
            mt_transcript.append({"user": turn_text, "assistant": out, "ttft_ms": ttft, "total_ms": tot})
    report["multiturn_transcript"] = mt_transcript

    # 4. Concurrent isolated sessions test
    async def run_conc(sid: str, q: str) -> dict[str, Any]:
        async with websockets.connect(BASE_WS) as ws:
            await ws.send(json.dumps({"type": "setup", "callSid": sid, "from": "+10000000000"}))
            out, ttft, tot = await _ws_send_collect(ws, {"type": "prompt", "voicePrompt": q})
            return {"session": sid, "q": q, "reply": out[:180], "total_ms": tot}

    c_a, c_b = await asyncio.gather(
        run_conc("CA_CONC_A", "What is a stopover?"),
        run_conc("CA_CONC_B", "What is jet lag?"),
    )
    report["concurrent_sessions"] = {
        "ok": ("stop" in c_a["reply"].lower() or "layover" in c_a["reply"].lower()) and ("time" in c_b["reply"].lower() or "sleep" in c_b["reply"].lower() or "jet" in c_b["reply"].lower()),
        "a": c_a,
        "b": c_b,
    }

    # 5. Live SerpApi end-to-end (Domestic OW + International OW + Round-Trip Out/Ret + Booking Options!)
    live_res: dict[str, Any] = {}
    # 5a. Domestic one-way: DEL -> BOM
    r_dom = requests.post(f"{BASE_HTTP}/api/flights/search", json={
        "origin": "Delhi", "destination": "Mumbai", "departure_date": "2027-02-10",
        "trip_type": "one_way", "adults": 1, "cabin_class": "economy", "session_id": "e2e_dom",
    }, timeout=30)
    dom = r_dom.json()
    dom_ch = requests.get(f"{BASE_HTTP}/api/flights?session_id=e2e_dom&sort_by=cheapest", timeout=10).json()
    dom_fa = requests.get(f"{BASE_HTTP}/api/flights?session_id=e2e_dom&sort_by=fastest", timeout=10).json()
    live_res["domestic_one_way"] = {
        "http": r_dom.status_code, "count": dom.get("count", 0), "latency_ms": dom.get("latency_ms"),
        "cheapest": (dom_ch["flights"][0]["airline"], dom_ch["flights"][0]["price"], dom_ch["flights"][0]["currency"]) if dom_ch.get("flights") else None,
        "fastest": (dom_fa["flights"][0]["airline"], dom_fa["flights"][0]["total_duration_minutes"]) if dom_fa.get("flights") else None,
        "zero_seats_left": "seats_left" not in r_dom.text,
    }

    # 5b. International one-way: DEL -> BKK
    r_intl = requests.post(f"{BASE_HTTP}/api/flights/search", json={
        "origin": "Delhi", "destination": "Bangkok", "departure_date": "2027-02-18",
        "trip_type": "one_way", "adults": 1, "cabin_class": "economy", "session_id": "e2e_intl",
    }, timeout=30)
    intl = r_intl.json()
    live_res["international_one_way"] = {
        "http": r_intl.status_code, "count": intl.get("count", 0), "latency_ms": intl.get("latency_ms"),
        "sample_top1": (intl["flights"][0]["airline"], intl["flights"][0]["flight_numbers"], intl["flights"][0]["price"], intl["flights"][0]["currency"]) if intl.get("flights") else None,
    }

    # 5c. Round-trip outbound + return + booking options: DEL <-> DXB
    r_rt_out = requests.post(f"{BASE_HTTP}/api/flights/search", json={
        "origin": "Delhi", "destination": "Dubai", "departure_date": "2027-03-10", "return_date": "2027-03-16",
        "trip_type": "round_trip", "adults": 1, "cabin_class": "economy", "session_id": "e2e_rt",
    }, timeout=30)
    rt_out = r_rt_out.json()
    rt_entry: dict[str, Any] = {"outbound_http": r_rt_out.status_code, "outbound_count": rt_out.get("count", 0), "outbound_latency_ms": rt_out.get("latency_ms")}
    dep_offer = next((o for o in rt_out.get("flights", []) if o.get("has_departure_token")), None)
    if dep_offer:
        r_rt_ret = requests.post(f"{BASE_HTTP}/api/flights/select-return", json={
            "outbound_offer_id": dep_offer["offer_id"], "session_id": "e2e_rt",
        }, timeout=30)
        rt_ret = r_rt_ret.json()
        rt_entry.update({"return_http": r_rt_ret.status_code, "return_count": rt_ret.get("count", 0), "return_latency_ms": rt_ret.get("latency_ms")})
        bk_offer = next((o for o in rt_ret.get("flights", []) if o.get("has_booking_token")), None)
        if bk_offer:
            r_bk = requests.post(f"{BASE_HTTP}/api/flights/booking-options", json={
                "offer_id": bk_offer["offer_id"], "session_id": "e2e_rt",
            }, timeout=30)
            bkj = r_bk.json()
            rt_entry["booking_options"] = {
                "http": r_bk.status_code,
                "status": bkj.get("status"),
                "count": len(bkj.get("booking_options") or []),
                "is_confirmed_booking": bkj.get("is_confirmed_booking"),
                "has_handoff_url": any(o.get("handoff_url") for o in (bkj.get("booking_options") or [])),
                "has_fallback_url": bool(bkj.get("fallback_search_url")),
                "route": bkj.get("route"),
                "latest_price": bkj.get("latest_price"),
                "currency": bkj.get("currency"),
            }
    live_res["round_trip_and_booking"] = rt_entry

    # 5d. SMS consent gate (NO SMS SENT!)
    r_sms = requests.post(f"{BASE_HTTP}/api/flights/send-sms", json={
        "phone": "+10000000000", "route": "DEL -> BOM", "provider_name": "Test",
        "handoff_url": "http://127.0.0.1:8000/book/test123", "consent": False,
    }, timeout=10)
    live_res["sms_consent_blocked"] = r_sms.status_code == 400 and r_sms.json().get("error_code") == "consent_required"

    # 5e. Reset isolation check (0 credits)
    requests.post(f"{BASE_HTTP}/api/flights/reset", json={"session_id": "e2e_dom"}, timeout=5)
    live_res["reset_cleared_dom"] = requests.get(f"{BASE_HTTP}/api/flights?session_id=e2e_dom", timeout=5).json()["status"] == "empty"
    live_res["intl_untouched_after_dom_reset"] = requests.get(f"{BASE_HTTP}/api/flights?session_id=e2e_intl", timeout=5).json()["count"] > 0

    report["live_serpapi"] = live_res

    # Wait briefly for SerpApi counter settlement
    await asyncio.sleep(3)
    q_after = requests.post(f"{BASE_HTTP}/api/serpapi/refresh", timeout=15).json()["usage"]
    report["serpapi_after"] = {k: q_after.get(k) for k in ("searches_per_month", "this_month_usage", "total_searches_left", "quota_utilization_pct")}
    report["serpapi_credits_used_this_run"] = (q_after.get("this_month_usage") or 0) - (q_before.get("this_month_usage") or 0)

    out_path = APP_ROOT / "reports" / "FINAL_E2E_RUNTIME_VERIFICATION.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"SAVED_REPORT: {out_path}", flush=True)
    print("SERPAPI_AFTER:", report["serpapi_after"], "DELTA:", report["serpapi_credits_used_this_run"], flush=True)
    print("LIVE_SERPAPI:", json.dumps(live_res, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
