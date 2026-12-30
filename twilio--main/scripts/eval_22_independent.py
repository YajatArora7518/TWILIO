"""22 new independently designed Qwen3-only evaluation scenarios (0 Gemini, 0 SerpApi credits)."""

from __future__ import annotations

import json
import re
import statistics
import sys
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.flight_engine import GlobalFlightSearchEngine, SerpApiFlightClient
from app.flight_engine.handoff import BookingHandoffStore
from app.llm import VoiceSession
from app.llm_router import DEFAULT_LOCAL_BASE_URL, LLMRouter, ProviderEndpoint

MODEL = "qwen3:4b-instruct-2507-q4_K_M"
D1 = (date.today() + timedelta(days=28)).isoformat()
D2 = (date.today() + timedelta(days=35)).isoformat()
D_RET = (date.today() + timedelta(days=42)).isoformat()


def _make_engine():
    def handler(path: str, params: dict[str, Any], timeout: float):
        if params.get("booking_token"):
            return 200, {
                "selected_flights": [{"flights": [{"flight_number": "SQ 403", "departure_airport": {"id": params.get("departure_id", "DEL").split(",")[0]}, "arrival_airport": {"id": params.get("arrival_id", "SIN").split(",")[0]}}]}],
                "booking_options": [{"together": {"book_with": "Singapore Airlines", "airline": True, "price": 24100, "booking_request": {"url": "https://www.google.com/travel/clk/f", "post_data": "u=1&p=2"}}}],
                "search_metadata": {"google_flights_url": "https://www.google.com/travel/flights?q=fb"},
            }
        dep = params.get("departure_id", "DEL").split(",")[0]
        arr = params.get("arrival_id", "SIN").split(",")[0]
        dt = params.get("outbound_date", D1)
        if params.get("departure_token"):
            return 200, {
                "best_flights": [{"flights": [{"departure_airport": {"id": arr, "time": f"{params.get('return_date', D_RET)} 22:00"}, "arrival_airport": {"id": dep, "time": f"{params.get('return_date', D_RET)} 01:30"}, "duration": 360, "airline": "Singapore Airlines", "flight_number": "SQ 406"}], "total_duration": 360, "price": 42000, "booking_token": "bk_rt_sq"}],
                "other_flights": [],
            }
        is_rt = params.get("type") == "1"
        return 200, {
            "best_flights": [
                {"flights": [{"departure_airport": {"id": dep, "time": f"{dt} 08:30"}, "arrival_airport": {"id": arr, "time": f"{dt} 16:45"}, "duration": 345, "airline": "Singapore Airlines", "flight_number": "SQ 403"}], "total_duration": 345, "price": 42000 if is_rt else 24500, "booking_token": None if is_rt else "bk_sq_403", "departure_token": "dep_sq" if is_rt else None},
                {"flights": [{"departure_airport": {"id": dep, "time": f"{dt} 21:00"}, "arrival_airport": {"id": arr, "time": f"{dt} 05:15"}, "duration": 345, "airline": "Air India", "flight_number": "AI 380"}], "total_duration": 345, "price": 39000 if is_rt else 19800, "booking_token": None if is_rt else "bk_ai_380", "departure_token": "dep_ai" if is_rt else None},
            ],
            "other_flights": [
                {"flights": [{"departure_airport": {"id": dep, "time": f"{dt} 04:00"}, "arrival_airport": {"id": "KUL", "time": f"{dt} 11:30"}, "duration": 300, "airline": "Batik Air", "flight_number": "OD 206"}, {"departure_airport": {"id": "KUL", "time": f"{dt} 13:30"}, "arrival_airport": {"id": arr, "time": f"{dt} 14:40"}, "duration": 70, "airline": "Batik Air", "flight_number": "OD 801"}], "layovers": [{"id": "KUL", "duration": 120}], "total_duration": 490, "price": 16900, "booking_token": "bk_od", "departure_token": "dep_od" if is_rt else None}
            ],
        }

    return GlobalFlightSearchEngine(client=SerpApiFlightClient(api_key="ind_mock_0001", sync_transport=handler, min_request_interval_seconds=0.0))


def main() -> None:
    router = LLMRouter(
        mode="local",
        local_endpoint=ProviderEndpoint(
            name="local", base_url=DEFAULT_LOCAL_BASE_URL, api_key="ollama", model=MODEL,
            timeout_seconds=60.0, extra_body={"options": {"num_ctx": 4096}, "keep_alive": "5m"},
        ),
    )

    def new_s(sid: str, voice: bool = False):
        return VoiceSession(
            session_id=f"ind_{sid}", engine=_make_engine(), handoff_store=BookingHandoffStore(),
            router=router, response_format="voice" if voice else "chat",
        )

    def req_of(s: VoiceSession):
        return s.engine.sessions.get_or_create(s.session_id).current_request

    checks: list[dict[str, Any]] = []
    lats: list[float] = []

    def run(name: str, fn):
        t0 = time.perf_counter()
        ok, detail = False, ""
        try:
            ok, detail = fn()
        except Exception as exc:
            detail = f"{type(exc).__name__}: {str(exc)[:140]}"
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        lats.append(ms)
        checks.append({"name": name, "passed": ok, "ms": ms, "detail": detail[:180]})

    # Global unseen city pairs & cabin classes
    s1 = new_s("1"); run("route_mumbai_to_zurich", lambda: ((r := s1.chat(f"Find flights from Mumbai to Zurich on {D1}")), (bool((sr := s1.engine.sessions.get_or_create(s1.session_id).last_search_result) and sr.resolved_origin.codes == ["BOM"] and "ZRH" in sr.resolved_destination.codes), r))[1])
    s2 = new_s("2"); run("route_delhi_to_osaka", lambda: ((r := s2.chat(f"Search Delhi to Osaka on {D1}")), (bool((sr := s2.engine.sessions.get_or_create(s2.session_id).last_search_result) and sr.resolved_origin.codes == ["DEL"] and "KIX" in sr.resolved_destination.codes), r))[1])
    s3 = new_s("3"); run("route_chicago_to_seoul_gbp", lambda: ((r := s3.chat(f"Flights from Chicago to Seoul on {D1} in GBP")), (bool(req_of(s3) and req_of(s3).currency == "GBP" and "ORD" in s3.engine.sessions.get_or_create(s3.session_id).last_search_result.resolved_origin.codes), r))[1])
    s4 = new_s("4"); run("cabin_business_adults_2", lambda: ((r := s4.chat(f"Business class flights from Dubai to London on {D1} for 2 adults")), (bool(req_of(s4) and req_of(s4).cabin_class.value == "business" and req_of(s4).adults == 2), r))[1])

    # Ambiguous country & invalid code
    s5 = new_s("5"); run("ambiguous_country_germany", lambda: ((r := s5.chat(f"Find flights from Delhi to Germany on {D1}")), (any(w in r.lower() for w in ("frankfurt", "munich", "berlin", "city", "airport", "which")), r))[1])
    s6 = new_s("6"); run("ambiguous_country_australia", lambda: ((r := s6.chat(f"Flights from Singapore to Australia on {D1}")), (any(w in r.lower() for w in ("sydney", "melbourne", "city", "airport", "which")), r))[1])
    s7 = new_s("7"); run("unknown_code_rejected", lambda: ((r := s7.chat(f"Find flights from Delhi to XZQ on {D1}")), (not re.search(r"INR\s*\d{4,}", r), r))[1])

    # Missing dates across languages
    s8 = new_s("8"); run("no_date_jaipur_kochi", lambda: ((r := s8.chat("Jaipur to Kochi flight options")), (req_of(s8) is None, r))[1])
    s9 = new_s("9"); run("no_date_hinglish_pune_goa", lambda: ((r := s9.chat("Pune se Goa ki direct flight batao")), (req_of(s9) is None, r))[1])
    s10 = new_s("10"); run("no_date_hindi_del_blr", lambda: ((r := s10.chat("दिल्ली से बेंगलुरु की फ्लाइट चाहिए")), (req_of(s10) is None, r))[1])

    # Deterministic stop, origin, booking, fast-path chain
    sm = new_s("chain")
    run("chain_search_del_sin", lambda: ((r := sm.chat(f"Find nonstop flights from Delhi to Singapore on {D1} under 26000")), (bool(req_of(sm) and req_of(sm).max_stops == 0 and req_of(sm).max_budget == 26000), r))[1])
    run("chain_allow_connecting_hinglish", lambda: ((r := sm.chat("halt chalega")), (bool(req_of(sm) and req_of(sm).max_stops is None and "16,900" in r), r))[1])
    run("chain_max_1_stop", lambda: ((r := sm.chat("actually max 1 stop")), (bool(req_of(sm) and req_of(sm).max_stops == 1), r))[1])
    run("chain_origin_change_bengaluru", lambda: ((r := sm.chat("Depart from Bengaluru instead")), (bool(req_of(sm) and sm.engine.sessions.get_or_create(sm.session_id).last_search_result.resolved_origin.codes == ["BLR"] and req_of(sm).departure_date.isoformat() == D1), r))[1])
    run("chain_fast_cheapest_hi", lambda: ((r := sm.chat("सबसे सस्ती फ्लाइट कौन सी है?")), (bool(sm.last_turn_metrics.get("fast_path") and "16,900" in r), r))[1])
    run("chain_booking_sq403", lambda: ((r := sm.chat("Give me the booking link for SQ 403")), ("/book/" in r and "24,100" in r and "decreased" in r.lower(), r))[1])

    # Hindi search + voice mode + round-trip + invalid return date
    sh = new_s("hi"); run("hindi_search_del_sin", lambda: ((r := sh.chat(f"दिल्ली से सिंगापुर {D1} को नॉनस्टॉप फ्लाइट दिखाओ")), (bool(re.search(r"[\u0900-\u097F]", r) and req_of(sh) and req_of(sh).max_stops == 0), r))[1])
    sv = new_s("voice", voice=True); run("voice_concise_no_md", lambda: ((r := sv.chat(f"Find flights Delhi to Singapore on {D1}")), ("**" not in r and "http://" not in r and "https://" not in r, r))[1])
    srt = new_s("rt"); run("rt_search_and_return_leg", lambda: ((srt.chat(f"Round trip DEL to SIN departing {D1} returning {D_RET}"), (r2 := srt.chat("Select the first outbound flight and show return flights")), (bool(srt.last_search_results and srt.last_search_results[0].get("has_booking_token")), r2))[2]))
    sbad = new_s("badr"); run("return_before_depart_rejected", lambda: ((r := sbad.chat(f"Round trip DEL to SIN departing {D_RET} returning {D1}")), (any(w in r.lower() for w in ("earlier", "invalid", "before", "cannot", "return")), r))[1])
    spass = new_s("paxerr"); run("excess_passengers_rejected", lambda: ((r := spass.chat(f"DEL to SIN on {D1} for 9 adults and 3 children")), (any(w in r.lower() for w in ("limit", "9", "exceed", "invalid", "maximum", "seated", "cannot")), r))[1])
    sres = new_s("rst"); run("reset_clears_state", lambda: ((sres.execute_tool("search_live_flights", {"origin": "DEL", "destination": "SIN", "departure_date": D1}, user_text=f"DEL to SIN on {D1}"), (r := sres.chat("Reset my flight search")), (req_of(sres) is None, r))[2]))

    passed = sum(1 for c in checks if c["passed"])
    sl = sorted(lats)
    print(json.dumps({
        "model": MODEL,
        "passed": passed,
        "total": len(checks),
        "pass_rate_pct": round(passed / len(checks) * 100, 1),
        "median_ms": round(statistics.median(sl), 1),
        "p95_ms": round(sl[int(0.95 * (len(sl) - 1))], 1),
        "failures": [c for c in checks if not c["passed"]],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
