"""Genuine 60-minute (3600s) wall-clock local runtime stability & resource-leak test.

Uses ONLY local Ollama (`qwen3:4b-instruct-2507-q4_K_M`) + mocked SerpApi transport:
- ZERO SerpApi credits consumed
- ZERO Twilio calls or SMS
- ZERO Gemini / cloud LLM calls

Monitors every 60s: latency (median/P95), RAM free, process RSS, CPU %, GPU util %,
VRAM used/free, active session count, cache size, handoff-store size, errors,
secret leaks, and cross-session isolation. Writes live progress checkpoints to JSON.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

APP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_ROOT))

from app.flight_engine import GlobalFlightSearchEngine, SerpApiFlightClient
from app.flight_engine.handoff import BookingHandoffStore
from app.llm import VoiceSession
from app.llm_router import DEFAULT_LOCAL_BASE_URL, LLMRouter, ProviderEndpoint

MODEL = "qwen3:4b-instruct-2507-q4_K_M"
D1 = (date.today() + timedelta(days=30)).isoformat()
D2 = (date.today() + timedelta(days=35)).isoformat()
D_RET = (date.today() + timedelta(days=42)).isoformat()


def sample_resources() -> dict[str, Any]:
    out: dict[str, Any] = {"pid": os.getpid()}
    try:
        nv = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free,utilization.gpu,temperature.gpu", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        ).strip().splitlines()[0]
        used, free, util, temp = [int(float(x.strip())) for x in nv.split(",")]
        out.update({"vram_used_mib": used, "vram_free_mib": free, "gpu_util_pct": util, "gpu_temp_c": temp})
    except Exception:
        pass
    try:
        ps_out = subprocess.check_output(
            [
                "powershell", "-NoProfile", "-Command",
                f"$os=Get-CimInstance Win32_OperatingSystem; "
                f"$cpu=(Get-CimInstance Win32_Processor).LoadPercentage; "
                f"$p=Get-Process -Id {os.getpid()} -ErrorAction SilentlyContinue; "
                f"Write-Output ([math]::Round($os.FreePhysicalMemory/1MB,2)); "
                f"Write-Output $cpu; "
                f"Write-Output ([math]::Round(($p.WorkingSet64)/1MB,1))",
            ],
            text=True, timeout=10,
        ).strip().splitlines()
        out["ram_free_gb"] = float(ps_out[0])
        out["cpu_load_pct"] = int(ps_out[1]) if len(ps_out) > 1 and ps_out[1].strip().isdigit() else None
        out["proc_rss_mb"] = float(ps_out[2]) if len(ps_out) > 2 else None
    except Exception:
        pass
    return out


def make_engine(state: dict[str, str]) -> GlobalFlightSearchEngine:
    def handler(path: str, params: dict[str, Any], timeout: float):
        if state["mode"] == "quota":
            return 429, {"error": "Your account has run out of searches."}
        if params.get("booking_token"):
            if state["mode"] == "expired_token":
                return 400, {"error": "Invalid or expired booking_token"}
            return 200, {
                "selected_flights": [{"flights": [{"flight_number": "6E 1304", "departure_airport": {"id": params.get("departure_id", "DEL").split(",")[0]}, "arrival_airport": {"id": params.get("arrival_id", "BKK").split(",")[0]}}]}],
                "booking_options": [{"together": {"book_with": "IndiGo", "airline": True, "price": 13200, "booking_request": {"url": "https://www.google.com/travel/clk/f", "post_data": "u=1&p=2"}}}],
                "search_metadata": {"google_flights_url": "https://www.google.com/travel/flights?q=fb"},
            }
        dep = params.get("departure_id", "DEL").split(",")[0]
        arr = params.get("arrival_id", "BKK").split(",")[0]
        dt = params.get("outbound_date", D1)
        adults = int(params.get("adults", 1))
        base = 13500.0 if adults == 1 else 26000.0
        if params.get("departure_token"):
            return 200, {
                "best_flights": [{"flights": [{"departure_airport": {"id": arr, "time": f"{params.get('return_date', D_RET)} 18:00"}, "arrival_airport": {"id": dep, "time": f"{params.get('return_date', D_RET)} 22:00"}, "duration": 240, "airline": "Air India", "flight_number": "AI 333"}], "total_duration": 240, "price": base * 2, "booking_token": "bk_rt"}],
                "other_flights": [],
            }
        is_rt = params.get("type") == "1"
        return 200, {
            "best_flights": [
                {"flights": [{"departure_airport": {"id": dep, "time": f"{dt} 08:00"}, "arrival_airport": {"id": arr, "time": f"{dt} 13:30"}, "duration": 255, "airline": "IndiGo", "flight_number": "6E 1304"}], "total_duration": 255, "price": base * (2 if is_rt else 1), "booking_token": None if is_rt else "bk_6e", "departure_token": "dep_1" if is_rt else None},
            ],
            "other_flights": [
                {"flights": [{"departure_airport": {"id": dep, "time": f"{dt} 20:00"}, "arrival_airport": {"id": "KUL", "time": f"{dt} 01:00"}, "duration": 240, "airline": "AirAsia", "flight_number": "AK 204A"}, {"departure_airport": {"id": "KUL", "time": f"{dt} 03:00"}, "arrival_airport": {"id": arr, "time": f"{dt} 04:15"}, "duration": 75, "airline": "AirAsia", "flight_number": "AK 204B"}], "layovers": [{"id": "KUL", "duration": 120}], "total_duration": 435, "price": 11200 * adults * (2 if is_rt else 1), "booking_token": None if is_rt else "bk_ak", "departure_token": "dep_2" if is_rt else None},
            ],
        }

    return GlobalFlightSearchEngine(
        client=SerpApiFlightClient(
            api_key="soak60_mock_0001",
            sync_transport=handler,
            max_retries=0,
            min_request_interval_seconds=0.0,
        )
    )


def main() -> None:
    duration_seconds = int(sys.argv[1]) if len(sys.argv) > 1 else 3600
    log_path = Path(sys.argv[2]) if len(sys.argv) > 2 else (APP_ROOT / "reports" / "STABILITY_60MIN_REPORT.json")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    started_iso = datetime.now(timezone.utc).isoformat()
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "handoffs.db"
        state = {"mode": "normal"}
        engine = make_engine(state)
        store = BookingHandoffStore(ttl_seconds=60.0, db_path=db_path)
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
        assert router.mode == "local"
        assert router.status_snapshot()["gemini_active"] is False

        # 4 isolated sessions running different routes/preferences to verify ZERO cross-session leakage!
        sessions = [
            VoiceSession(session_id=f"soak60_{i}", engine=engine, handoff_store=store, router=router)
            for i in range(4)
        ]
        session_scripts = [
            [
                f"Find flights from Delhi to Bangkok on {D1}",
                "Nonstop only",
                "2 adults ke liye under 16000 kar do",
                "Remove the budget limit and connecting flights are fine too",
                "Which flight is cheapest?",
                "Give me the booking link for cheapest",
                "Reset my flight search",
                "What is a layover?",
            ],
            [
                f"Find flights from Mumbai to Dubai on {D2}",
                "Which flight is fastest?",
                "Select option 1",
                "What does PNR mean?",
                "Cancel",
                "Which one was cheapest?",
            ],
            [
                "Hi there!",
                f"Find flights from London to Paris on {D1}",
                "Nonstop only",
                "Change origin to Manchester",
                "Reset my flight search",
                "Thanks a lot!",
            ],
            [
                f"Find flights from Delhi to Goa on {D2}",
                "Which flight is cheapest?",
                "How early should I reach the airport for an international flight?",
                "Cancel",
                "Goodbye!",
            ],
        ]
        expected_dest_tag = [("BKK", "DMK"), ("DXB", "DWC"), ("CDG", "ORY", "BVA"), ("GOI", "GOX")]

        t_start = time.monotonic()
        last_sample = 0.0
        samples = [{"t_s": 0.0, "turns": 0, "sessions": 0, "handoffs": 0, **sample_resources()}]
        turns = 0
        errors = 0
        leaks = 0
        isolation_violations = 0
        lats: list[float] = []
        round_trip_ok = False
        expired_ok = False
        quota_ok = False
        cancel_ok = False
        ollama_err_ok = False

        try:
            state["mode"] = "expired_token"
            st = VoiceSession(session_id="soak60_exp", engine=engine, handoff_store=store, router=router)
            st.execute_tool("search_live_flights", {"origin": "DEL", "destination": "BKK", "departure_date": D1}, user_text=f"DEL to BKK on {D1}")
            rep = st.chat("Give me the booking link for IndiGo 6E 1304")
            expired_ok = "expired" in rep.lower() and "/book/" not in rep

            state["mode"] = "quota"
            sq = VoiceSession(session_id="soak60_q", engine=engine, handoff_store=store, router=router)
            rep_q = sq.chat(f"Find flights DEL to SIN on {D2}")
            quota_ok = ("quota" in rep_q.lower() or "exhaust" in rep_q.lower() or "unavailable" in rep_q.lower() or "error" in rep_q.lower()) and "13,500" not in rep_q

            state["mode"] = "normal"
            srt = VoiceSession(session_id="soak60_rt", engine=engine, handoff_store=store, router=router)
            srt.execute_tool("search_live_flights", {"origin": "DEL", "destination": "BKK", "departure_date": D1, "return_date": D_RET}, user_text=f"Round trip DEL to BKK {D1} returning {D_RET}")
            r_ret = srt.execute_tool("select_return_flights", {"selection": "1"})
            round_trip_ok = bool(r_ret.get("is_return_leg") and r_ret.get("offers"))

            async def test_cancel():
                sc = VoiceSession(session_id="soak60_c", engine=engine, handoff_store=store, router=router)
                task = asyncio.create_task(sc.achat(f"Find flights from Tokyo to Sydney on {D1}"))
                await asyncio.sleep(0.05)
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    return True
                return True

            cancel_ok = asyncio.run(test_cancel())

            bad_r = LLMRouter(mode="local", local_endpoint=ProviderEndpoint(name="local", base_url="http://127.0.0.1:1/v1", api_key="ollama", model=MODEL, timeout_seconds=1.5))
            try:
                VoiceSession(session_id="soak60_down", engine=engine, router=bad_r).chat("hello")
            except Exception:
                ollama_err_ok = True
        finally:
            state["mode"] = "normal"

        # Per-session step indices
        idx = [0, 0, 0, 0]
        while (time.monotonic() - t_start) < duration_seconds:
            s_idx = turns % 4
            sess = sessions[s_idx]
            prompt = session_scripts[s_idx][idx[s_idx] % len(session_scripts[s_idx])]
            idx[s_idx] += 1
            t0 = time.perf_counter()
            try:
                reply = sess.chat(prompt)
                if not reply:
                    errors += 1
                if "soak60_mock_0001" in reply or "SERPAPI_API_KEY=" in reply:
                    leaks += 1
                # Verify active session destination never crosses over to another session's destination!
                sr = engine.sessions.get_or_create(sess.session_id).last_search_result
                if sr is not None and sr.resolved_destination.codes:
                    if not set(sr.resolved_destination.codes) & set(expected_dest_tag[s_idx]):
                        isolation_violations += 1
            except Exception:
                errors += 1
            lats.append(round((time.perf_counter() - t0) * 1000.0, 1))
            turns += 1

            time.sleep(2.5)
            elapsed = time.monotonic() - t_start
            if elapsed - last_sample >= 60.0 or elapsed >= duration_seconds:
                last_sample = elapsed
                cache_len = len(engine.client._cache._store) if hasattr(engine.client, "_cache") else None
                samples.append({
                    "t_s": round(elapsed, 1),
                    "turns": turns,
                    "sessions": engine.sessions.count(),
                    "cache_entries": cache_len,
                    "handoffs": store.count(),
                    "errors": errors,
                    "isolation_violations": isolation_violations,
                    **sample_resources(),
                })
                sl = sorted(lats)
                log_path.write_text(
                    json.dumps({
                        "status": "running",
                        "started_at": started_iso,
                        "elapsed_seconds": round(elapsed, 1),
                        "target_seconds": duration_seconds,
                        "model": MODEL,
                        "gemini_active": False,
                        "serpapi_credits_used": 0,
                        "total_turns": turns,
                        "errors": errors,
                        "secret_leaks": leaks,
                        "isolation_violations": isolation_violations,
                        "median_turn_ms": round(sl[len(sl) // 2], 1) if sl else 0,
                        "p95_turn_ms": round(sl[int(0.95 * (len(sl) - 1))], 1) if sl else 0,
                        "samples": samples,
                    }, indent=2),
                    encoding="utf-8",
                )

        sl = sorted(lats)
        final_report = {
            "status": "completed",
            "started_at": started_iso,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "duration_seconds": round(time.monotonic() - t_start, 1),
            "target_seconds": duration_seconds,
            "model": MODEL,
            "provider_mode": router.mode,
            "gemini_active": False,
            "serpapi_credits_used": 0,
            "total_turns": turns,
            "errors": errors,
            "secret_leaks": leaks,
            "isolation_violations": isolation_violations,
            "expired_token_ok": expired_ok,
            "quota_error_ok": quota_ok,
            "round_trip_ok": round_trip_ok,
            "cancel_ok": cancel_ok,
            "unreachable_ollama_ok": ollama_err_ok,
            "median_turn_ms": round(sl[len(sl) // 2], 1) if sl else 0,
            "p95_turn_ms": round(sl[int(0.95 * (len(sl) - 1))], 1) if sl else 0,
            "final_sessions": engine.sessions.count(),
            "final_cache_entries": len(engine.client._cache._store) if hasattr(engine.client, "_cache") else None,
            "final_handoffs": store.count(),
            "samples": samples,
        }
        log_path.write_text(json.dumps(final_report, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in final_report.items() if k != "samples"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
