"""Real application-level behavioral evaluation: 60 converted routing cases + round-trip + 16-turn extended chat.

Runs against REAL local Ollama `qwen3:4b-instruct-2507-q4_K_M` + REAL `VoiceSession` +
REAL `GlobalFlightSearchEngine` + REAL `BookingHandoffStore`, using a mocked SerpApi transport
(0 live SerpApi credits, 0 Twilio calls/SMS, 0 Gemini calls).
"""

from __future__ import annotations

import json
import re
import statistics
import sys
import tempfile
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

APP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_ROOT))

from dotenv import load_dotenv
load_dotenv(APP_ROOT / ".env")

from app.flight_engine import GlobalFlightSearchEngine, SerpApiFlightClient
from app.flight_engine.handoff import BookingHandoffStore
from app.llm import VoiceSession
from app.llm_router import DEFAULT_LOCAL_BASE_URL, LLMRouter, ProviderEndpoint
from scripts.eval_conversation_runtime import CLARIF_20, MEMORY_20, SEARCH_20

MODEL = "qwen3:4b-instruct-2507-q4_K_M"
FUTURE_DEP = (date.today() + timedelta(days=30)).isoformat()
FUTURE_RET = (date.today() + timedelta(days=37)).isoformat()

# Expected IATA codes / flags for SEARCH_20 (aligned 1-to-1 with SEARCH_20 in eval_conversation_runtime.py)
SEARCH_EXPECT: list[dict[str, Any]] = [
    {"orig": {"DEL"}, "dest": {"BOM"}, "date": "2027-02-10"},
    {"orig": {"BOM"}, "dest": {"DXB"}, "rel_date": True},
    {"orig": {"LHR", "LGW", "STN", "LTN", "LCY", "SEN"}, "dest": {"CDG", "ORY", "BVA"}, "date": "2027-03-15"},
    {"orig": {"JFK", "EWR", "LGA"}, "dest": {"YYZ", "YTZ"}, "rel_date": True},
    {"orig": {"DEL"}, "dest": {"BKK"}, "date": "2027-04-01"},
    {"orig": {"BLR"}, "dest": {"SIN"}, "date": "2027-02-20"},
    {"orig": {"HYD"}, "dest": {"DOH"}, "date": "2027-03-05"},
    {"orig": {"SYD"}, "dest": {"AKL"}, "date": "2027-05-12"},
    {"orig": {"HND", "NRT"}, "dest": {"ICN", "GMP"}, "date": "2027-03-22"},
    {"orig": {"DEL"}, "dest": {"GOI", "GOX"}, "date": "2027-02-14", "stops": "1"},  # SerpApi encodes nonstop as stops=1
    {"orig": {"DEL"}, "dest": {"BKK", "DMK"}, "date": "2027-03-10", "ret": "2027-03-17", "rt": True},
    {"orig": {"BOM"}, "dest": {"LHR", "LGW", "STN", "LTN", "LCY", "SEN"}, "date": "2027-06-01"},
    {"orig": {"MAA"}, "dest": {"KUL", "SZB"}, "date": "2027-02-28"},
    {"flight_status": True},
    {"orig": {"BOS"}, "dest": {"DEN"}, "date": "2027-04-18"},
    {"orig": {"CDG", "ORY", "BVA"}, "dest": {"FCO", "CIA"}, "date": "2027-05-02"},
    {"orig": {"COK"}, "dest": {"MCT"}, "date": "2027-03-12"},
    {"orig": {"CCU"}, "dest": {"BKK", "DMK"}, "date": "2027-04-08"},
    {"orig": {"PNQ"}, "dest": {"DEL"}, "date": "2027-02-19"},
    {"orig": {"DXB", "DWC"}, "dest": {"SIN"}, "date": "2027-03-25"},
]


def _make_mock_engine(recorded: list[dict[str, Any]]) -> GlobalFlightSearchEngine:
    def handler(path: str, params: dict[str, Any], timeout: float):
        recorded.append(dict(params))
        if params.get("booking_token"):
            return 200, {
                "selected_flights": [{"flights": [{"flight_number": "6E 201", "departure_airport": {"id": params.get("departure_id", "DEL").split(",")[0]}, "arrival_airport": {"id": params.get("arrival_id", "BOM").split(",")[0]}}]}],
                "booking_options": [{"together": {"book_with": "IndiGo", "airline": True, "price": 5600, "booking_request": {"url": "https://www.goindigo.in/checkout?mock=1"}}}],
                "search_metadata": {"google_flights_url": "https://www.google.com/travel/flights?q=mock"},
            }
        dep = params.get("departure_id", "DEL").split(",")[0]
        arr = params.get("arrival_id", "BOM").split(",")[0]
        dt = params.get("outbound_date", FUTURE_DEP)
        adults = int(params.get("adults", 1))
        is_rt = params.get("type") == "1"
        base_price = 5600 * adults * (2 if is_rt else 1)
        conn_price = 4800 * adults * (2 if is_rt else 1)
        if params.get("departure_token"):
            ret_dt = params.get("return_date", FUTURE_RET)
            return 200, {
                "best_flights": [
                    {
                        "flights": [{"departure_airport": {"id": arr, "time": f"{ret_dt} 18:00"}, "arrival_airport": {"id": dep, "time": f"{ret_dt} 20:15"}, "duration": 135, "airline": "IndiGo", "flight_number": "6E 208"}],
                        "total_duration": 135, "price": base_price, "booking_token": "bk_rt_mock_01",
                    }
                ],
                "other_flights": [],
                "search_metadata": {"google_flights_url": "https://www.google.com/travel/flights?q=ret"},
            }
        return 200, {
            "best_flights": [
                {
                    "flights": [{"departure_airport": {"id": dep, "time": f"{dt} 08:00"}, "arrival_airport": {"id": arr, "time": f"{dt} 10:15"}, "duration": 135, "airline": "IndiGo", "flight_number": "6E 201"}],
                    "total_duration": 135, "price": base_price,
                    "booking_token": None if is_rt else "bk_ow_6e",
                    "departure_token": "dep_rt_6e" if is_rt else None,
                },
                {
                    "flights": [{"departure_airport": {"id": dep, "time": f"{dt} 14:00"}, "arrival_airport": {"id": arr, "time": f"{dt} 16:05"}, "duration": 125, "airline": "Air India", "flight_number": "AI 805"}],
                    "total_duration": 125, "price": 7200 * adults * (2 if is_rt else 1),
                    "booking_token": None if is_rt else "bk_ow_ai",
                    "departure_token": "dep_rt_ai" if is_rt else None,
                },
            ],
            "other_flights": [
                {
                    "flights": [
                        {"departure_airport": {"id": dep, "time": f"{dt} 20:00"}, "arrival_airport": {"id": "AMD", "time": f"{dt} 21:20"}, "duration": 80, "airline": "Akasa Air", "flight_number": "QP 112"},
                        {"departure_airport": {"id": "AMD", "time": f"{dt} 22:30"}, "arrival_airport": {"id": arr, "time": f"{dt} 23:45"}, "duration": 75, "airline": "Akasa Air", "flight_number": "QP 113"},
                    ],
                    "layovers": [{"id": "AMD", "duration": 70}],
                    "total_duration": 225, "price": conn_price,
                    "booking_token": None if is_rt else "bk_ow_qp",
                    "departure_token": "dep_rt_qp" if is_rt else None,
                },
            ],
            "search_metadata": {"google_flights_url": "https://www.google.com/travel/flights?q=out"},
        }

    return GlobalFlightSearchEngine(
        client=SerpApiFlightClient(
            api_key="eval_mock_key_000",
            sync_transport=handler,
            max_retries=0,
            min_request_interval_seconds=0.0,
        )
    )


def _codes(param: str | None) -> set[str]:
    return {c.strip().upper() for c in (param or "").split(",") if c.strip()}


def main() -> None:
    router = LLMRouter(
        mode="local",
        local_endpoint=ProviderEndpoint(
            name="local", base_url=DEFAULT_LOCAL_BASE_URL, api_key="ollama", model=MODEL,
            timeout_seconds=45.0, extra_body={"options": {"num_ctx": 4096}, "keep_alive": "5m"},
        ),
    )
    assert router.mode == "local"

    report: dict[str, Any] = {
        "run_at": datetime.now(timezone.utc).isoformat(),
        "model": MODEL,
        "provider_mode": router.mode,
        "gemini_active": router.status_snapshot()["gemini_active"],
        "serpapi_credits_used": 0,
    }
    latencies: list[float] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        store = BookingHandoffStore(ttl_seconds=600.0, db_path=Path(tmpdir) / "handoffs.db")

        # 1. SEARCH_20 — actual VoiceSession execution with tool-arg assertions!
        search_results = []
        for idx, (prompt, exp) in enumerate(zip(SEARCH_20, SEARCH_EXPECT), 1):
            recorded: list[dict[str, Any]] = []
            sess = VoiceSession(session_id=f"beh_search_{idx}", engine=_make_mock_engine(recorded), handoff_store=store, router=router)
            t0 = time.perf_counter()
            reply = sess.chat(prompt)
            ms = round((time.perf_counter() - t0) * 1000, 1)
            latencies.append(ms)
            if exp.get("flight_status"):
                ok = ("6e 201" in reply.lower() or "status" in reply.lower() or "unavailable" in reply.lower()) and not recorded
                reason = "status_ok" if ok else f"unexpected_calls={len(recorded)}"
            else:
                if not recorded:
                    ok, reason = False, f"no_search_call reply={reply[:100]}"
                else:
                    p = recorded[0]
                    o_ok = bool(_codes(p.get("departure_id")) & exp["orig"])
                    d_ok = bool(_codes(p.get("arrival_id")) & exp["dest"])
                    dt_ok = (p.get("outbound_date") == exp["date"]) if "date" in exp else bool(p.get("outbound_date"))
                    rt_ok = (not exp.get("rt")) or (p.get("type") == "1" and p.get("return_date") == exp.get("ret"))
                    st_ok = (not exp.get("stops")) or (str(p.get("stops")) == exp["stops"])
                    ok = o_ok and d_ok and dt_ok and rt_ok and st_ok
                    reason = "ok" if ok else f"mismatch orig={p.get('departure_id')} dest={p.get('arrival_id')} dt={p.get('outbound_date')} ret={p.get('return_date')} type={p.get('type')} stops={p.get('stops')}"
            search_results.append({"id": idx, "prompt": prompt, "ok": ok, "reason": reason, "ms": ms, "calls": len(recorded)})
            if not ok:
                print(f"SEARCH FAIL #{idx}: {prompt} -> {reason}", flush=True)
        print(f"SEARCH_20 BEHAVIORAL: {sum(r['ok'] for r in search_results)}/20", flush=True)

        # 2. CLARIF_20 — actual VoiceSession execution asserting ZERO search calls & clarifying reply!
        clarif_results = []
        for idx, prompt in enumerate(CLARIF_20, 1):
            recorded = []
            sess = VoiceSession(session_id=f"beh_clar_{idx}", engine=_make_mock_engine(recorded), handoff_store=store, router=router)
            t0 = time.perf_counter()
            reply = sess.chat(prompt)
            ms = round((time.perf_counter() - t0) * 1000, 1)
            latencies.append(ms)
            low = reply.lower()
            asks_clarif = ("?" in reply) or any(w in low for w in ("which", "when", "where", "date", "city", "origin", "destination", "depart", "from"))
            no_fake_price = not bool(re.search(r"(?:inr|₹|\$)\s*\d{3,}", low))
            ok = (len(recorded) == 0) and asks_clarif and no_fake_price
            reason = "ok" if ok else f"calls={len(recorded)} asks={asks_clarif} no_fake={no_fake_price} reply={reply[:100]}"
            clarif_results.append({"id": idx, "prompt": prompt, "ok": ok, "reason": reason, "ms": ms, "calls": len(recorded)})
            if not ok:
                print(f"CLARIF FAIL #{idx}: {prompt} -> {reason}", flush=True)
        print(f"CLARIF_20 BEHAVIORAL: {sum(r['ok'] for r in clarif_results)}/20", flush=True)

        # 3. MEMORY_20 — multi-turn behavioral checks inside active searched sessions!
        mem_results = []
        recorded_mem: list[dict[str, Any]] = []
        mem_engine = _make_mock_engine(recorded_mem)
        sess_mem = VoiceSession(session_id="beh_mem_main", engine=mem_engine, handoff_store=store, router=router)
        # Seed turn: actual search DEL -> BOM
        sess_mem.chat(f"Find flights from Delhi to Mumbai on {FUTURE_DEP}")
        assert len(recorded_mem) == 1, "Seed search failed"

        for idx, (prompt, _hr, expected_intent) in enumerate(MEMORY_20, 1):
            # Re-seed session before destructive turns (SMS/Cancel/Goodbye) or preference turns that clear results
            before_calls = len(recorded_mem)
            if prompt == "Cancel":
                s_run = VoiceSession(session_id="beh_mem_cancel", engine=_make_mock_engine([]), handoff_store=store, router=router)
                s_run.chat(f"Find flights from Delhi to Mumbai on {FUTURE_DEP}")
                reply = s_run.chat(prompt)
                ok = len(s_run.last_search_results) == 0 and any(w in reply.lower() for w in ("cancel", "clear", "reset", "okay", "sure", "no problem", "help"))
                reason = "ok" if ok else f"results_left={len(s_run.last_search_results)} reply={reply[:100]}"
                mem_results.append({"id": idx, "prompt": prompt, "expected": expected_intent, "ok": ok, "reason": reason})
                continue
            if prompt == "Goodbye":
                reply = sess_mem.chat(prompt)
                ok = any(w in reply.lower() for w in ("bye", "day", "trip", "welcome", "care", "good", "see you"))
                mem_results.append({"id": idx, "prompt": prompt, "expected": expected_intent, "ok": ok, "reason": "ok" if ok else reply[:80]})
                continue
            if prompt == "Send it via SMS":
                reply = sess_mem.chat(prompt)
                ok = any(w in reply.lower() for w in ("phone", "number", "consent", "confirm", "sms", "text", "link", "send"))
                mem_results.append({"id": idx, "prompt": prompt, "expected": expected_intent, "ok": ok, "reason": "ok" if ok else reply[:80]})
                continue

            t0 = time.perf_counter()
            reply = sess_mem.chat(prompt)
            ms = round((time.perf_counter() - t0) * 1000, 1)
            latencies.append(ms)
            low = reply.lower()
            new_calls = recorded_mem[before_calls:]

            if expected_intent == "FLIGHT_COMPARISON":
                if "cheapest" in low or "cheapest" in prompt.lower() or "lowest" in prompt.lower():
                    ok = ("akasa" in low or "4,800" in reply or "4800" in reply) and not new_calls
                elif "fastest" in prompt.lower():
                    ok = ("air india" in low or "125" in reply or "2h 5m" in low or "2h 05m" in low) and not new_calls
                else:
                    ok = any(a in low for a in ("indigo", "air india", "akasa")) and not new_calls
                reason = "ok" if ok else f"new_calls={len(new_calls)} reply={reply[:120]}"
            elif expected_intent == "FLIGHT_SELECTION":
                ok = any(a in low for a in ("indigo", "air india", "akasa", "selected", "option")) and not new_calls
                reason = "ok" if ok else f"new_calls={len(new_calls)} reply={reply[:120]}"
            elif expected_intent == "BOOKING_LINK":
                ok = ("/book/" in reply or "indigo" in low or "handoff" in low or "google flights" in low) and "goindigo.in/confirm" not in low
                reason = "ok" if ok else f"reply={reply[:120]}"
            elif expected_intent == "PREFERENCE_UPDATE":
                if "nonstop" in prompt.lower():
                    ok = any(str(c.get("stops")) == "1" for c in new_calls) or ("nonstop" in low and ("indigo" in low or "air india" in low))
                elif "business" in prompt.lower():
                    ok = any(str(c.get("travel_class")) == "3" for c in new_calls) or "business" in low
                elif "2 adults" in prompt.lower():
                    ok = any(str(c.get("adults")) == "2" for c in new_calls) or "2 adult" in low
                elif "15000" in prompt.lower():
                    ok = any(str(c.get("max_price")) == "15000" for c in new_calls) or "15,000" in reply or "15000" in reply
                elif "connecting" in prompt.lower():
                    ok = any("stops" not in c or str(c.get("stops")) != "1" for c in new_calls) or "connecting" in low or "akasa" in low
                else:
                    ok = bool(reply.strip())
                reason = "ok" if ok else f"new_calls={new_calls} reply={reply[:120]}"
            else:
                ok = bool(reply.strip())
                reason = "ok"
            mem_results.append({"id": idx, "prompt": prompt, "expected": expected_intent, "ok": ok, "reason": reason, "ms": ms, "new_calls": len(new_calls)})
            if not ok:
                print(f"MEMORY FAIL #{idx}: {prompt} -> {reason}", flush=True)
        print(f"MEMORY_20 BEHAVIORAL: {sum(r['ok'] for r in mem_results)}/20", flush=True)

        # 4. Round-trip transition test (search outbound -> select return -> booking options)
        rt_calls: list[dict[str, Any]] = []
        rt_sess = VoiceSession(session_id="beh_round_trip", engine=_make_mock_engine(rt_calls), handoff_store=store, router=router)
        rt_r1 = rt_sess.chat(f"Round trip from Delhi to Dubai departing {FUTURE_DEP} returning {FUTURE_RET}")
        rt_r2 = rt_sess.chat("Select option 1 and show return flights")
        rt_r3 = rt_sess.chat("Give me the booking link for the return flight")
        rt_ok = (
            any(c.get("type") == "1" and c.get("return_date") == FUTURE_RET for c in rt_calls)
            and any("departure_token" in c for c in rt_calls)
            and ("/book/" in rt_r3 or "booking_token" in json.dumps(rt_calls))
        )
        print(f"ROUND_TRIP TRANSITION: ok={rt_ok} calls={len(rt_calls)}", flush=True)

        # 5. Extended 16-turn natural conversation (switching, memory, compound update, origin change, reset, zero stale!)
        ext_calls: list[dict[str, Any]] = []
        ext_sess = VoiceSession(session_id="beh_extended_16", engine=_make_mock_engine(ext_calls), handoff_store=store, router=router)
        ext_turns = [
            ("Hey there, good afternoon!", "no_call"),
            ("What does IATA code mean?", "no_call"),
            ("I want to fly from Delhi to Goa", "no_call_clarif"),
            (f"On {FUTURE_DEP} please", "search_del_goa"),
            ("Which flight is the cheapest?", "cheapest_no_call"),
            ("Make it nonstop only", "nonstop_update"),
            ("2 adults ke liye under 16000 kar do", "compound_2_16k"),
            ("Remove the budget limit and connecting flights are fine too", "clear_both"),
            ("Which one is fastest now?", "fastest_no_call"),
            ("Change origin to Mumbai", "origin_bom"),
            ("Give me the booking link for the cheapest flight", "booking_link"),
            ("Reset my flight search", "reset"),
            ("By the way, what is jet lag?", "no_call_no_stale"),
            ("Which one was the cheapest flight?", "no_stale_after_reset"),
            ("Thanks for helping me today!", "no_call"),
            ("Goodbye!", "no_call"),
        ]
        ext_log = []
        for idx, (u_text, tag) in enumerate(ext_turns, 1):
            b = len(ext_calls)
            t0 = time.perf_counter()
            rep = ext_sess.chat(u_text)
            ms = round((time.perf_counter() - t0) * 1000, 1)
            latencies.append(ms)
            nc = ext_calls[b:]
            low = rep.lower()
            if tag == "no_call":
                ok = len(nc) == 0 and bool(rep.strip())
            elif tag == "no_call_clarif":
                ok = len(nc) == 0 and ("date" in low or "when" in low or "?" in rep)
            elif tag == "search_del_goa":
                ok = any("DEL" in _codes(c.get("departure_id")) and bool(_codes(c.get("arrival_id")) & {"GOI", "GOX"}) for c in nc)
            elif tag == "cheapest_no_call":
                ok = len(nc) == 0 and ("akasa" in low or "4,800" in rep or "4800" in rep)
            elif tag == "nonstop_update":
                # Valid whether fetched fresh (stops=1) OR served from smart cache filtering nonstop offers!
                ok = any(str(c.get("stops")) == "1" for c in nc) or ("nonstop" in low and "indigo" in low and "akasa" not in low)
            elif tag == "compound_2_16k":
                ok = any(str(c.get("adults")) == "2" and str(c.get("max_price")) == "16000" for c in nc)
            elif tag == "clear_both":
                ok = any("max_price" not in c and str(c.get("stops", "")) != "1" for c in nc)
            elif tag == "fastest_no_call":
                ok = len(nc) == 0 and ("air india" in low or "125" in rep or "2h 5m" in low or "2h 05m" in low)
            elif tag == "origin_bom":
                ok = any("BOM" in _codes(c.get("departure_id")) and bool(_codes(c.get("arrival_id")) & {"GOI", "GOX"}) for c in nc)
            elif tag == "booking_link":
                ok = any("booking_token" in c for c in nc) and ("/book/" in rep or "goindigo.in/checkout" in rep)
            elif tag == "reset":
                ok = len(ext_sess.last_search_results) == 0
            elif tag == "no_call_no_stale":
                ok = len(nc) == 0 and ("time" in low or "sleep" in low or "clock" in low) and "akasa" not in low
            elif tag == "no_stale_after_reset":
                ok = len(nc) == 0 and "4,800" not in rep and "akasa" not in low
            else:
                ok = True
            ext_log.append({"turn": idx, "tag": tag, "ok": ok, "ms": ms, "new_calls": len(nc), "user": u_text, "assistant": rep[:200]})
            if not ok:
                print(f"EXT FAIL #{idx} [{tag}]: {u_text} -> new_calls={nc} rep={rep[:120]}", flush=True)
        print(f"EXTENDED_16: {sum(t['ok'] for t in ext_log)}/16", flush=True)

    report["search_20_behavioral"] = {"passed": sum(r["ok"] for r in search_results), "total": 20, "failures": [r for r in search_results if not r["ok"]]}
    report["clarif_20_behavioral"] = {"passed": sum(r["ok"] for r in clarif_results), "total": 20, "failures": [r for r in clarif_results if not r["ok"]]}
    report["memory_20_behavioral"] = {"passed": sum(r["ok"] for r in mem_results), "total": 20, "failures": [r for r in mem_results if not r["ok"]]}
    report["round_trip_transition"] = {"ok": rt_ok, "calls": len(rt_calls), "has_departure_token": any("departure_token" in c for c in rt_calls), "has_booking_token": any("booking_token" in c for c in rt_calls), "has_handoff_url": "/book/" in rt_r3}
    report["extended_16"] = {"passed": sum(t["ok"] for t in ext_log), "total": 16, "turns": ext_log}
    report["latency_ms"] = {"median": round(statistics.median(latencies), 1), "p95": round(sorted(latencies)[int(len(latencies) * 0.95) - 1], 1)}

    out = APP_ROOT / "reports" / "BEHAVIORAL_60_AND_EXTENDED_REPORT.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"SAVED: {out}")


if __name__ == "__main__":
    main()
