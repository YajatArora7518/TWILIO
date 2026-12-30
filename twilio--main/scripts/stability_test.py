"""Controlled local stability & resource-leak test for Qwen3 4B (0 SerpApi credits, 0 Gemini)."""

from __future__ import annotations

import asyncio
import json
import os
import random
import subprocess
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
D1 = (date.today() + timedelta(days=30)).isoformat()
D2 = (date.today() + timedelta(days=35)).isoformat()


def sample_resources() -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        nv = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        ).strip().splitlines()[0]
        used, free, util = [int(x.strip()) for x in nv.split(",")]
        out.update({"vram_used_mib": used, "vram_free_mib": free, "gpu_util_pct": util})
    except Exception:
        pass
    try:
        ps_out = subprocess.check_output(
            [
                "powershell", "-NoProfile", "-Command",
                "$os=Get-CimInstance Win32_OperatingSystem; $cpu=(Get-CimInstance Win32_Processor).LoadPercentage; "
                "Write-Output ([math]::Round($os.FreePhysicalMemory/1MB,2)); Write-Output $cpu",
            ],
            text=True, timeout=10,
        ).strip().splitlines()
        out["ram_free_gb"] = float(ps_out[0])
        out["cpu_load_pct"] = int(ps_out[1]) if len(ps_out) > 1 and ps_out[1].strip().isdigit() else None
    except Exception:
        pass
    return out


def make_engine(fail_mode: str = "none") -> GlobalFlightSearchEngine:
    def handler(path: str, params: dict[str, Any], timeout: float):
        if fail_mode == "quota":
            return 429, {"error": "Your account has run out of searches."}
        if params.get("booking_token"):
            return 200, {
                "selected_flights": [{"flights": [{"flight_number": "6E 1304", "departure_airport": {"id": "DEL"}, "arrival_airport": {"id": "BKK"}}]}],
                "booking_options": [{"together": {"book_with": "IndiGo", "airline": True, "price": 13200, "booking_request": {"url": "https://www.google.com/travel/clk/f", "post_data": "u=1&p=2"}}}],
                "search_metadata": {"google_flights_url": "https://www.google.com/travel/flights?q=fb"},
            }
        dep = params.get("departure_id", "DEL").split(",")[0]
        arr = params.get("arrival_id", "BKK").split(",")[0]
        dt = params.get("outbound_date", D1)
        return 200, {
            "best_flights": [
                {"flights": [{"departure_airport": {"id": dep, "time": f"{dt} 08:00"}, "arrival_airport": {"id": arr, "time": f"{dt} 13:30"}, "duration": 255, "airline": "IndiGo", "flight_number": "6E 1304"}], "total_duration": 255, "price": 13500, "booking_token": "bk_6e"},
            ],
            "other_flights": [
                {"flights": [{"departure_airport": {"id": dep, "time": f"{dt} 20:00"}, "arrival_airport": {"id": "KUL", "time": f"{dt} 01:00"}, "duration": 240, "airline": "AirAsia", "flight_number": "AK 204A"}, {"departure_airport": {"id": "KUL", "time": f"{dt} 03:00"}, "arrival_airport": {"id": arr, "time": f"{dt} 04:15"}, "duration": 75, "airline": "AirAsia", "flight_number": "AK 204B"}], "layovers": [{"id": "KUL", "duration": 120}], "total_duration": 435, "price": 11200, "booking_token": "bk_ak"},
            ],
        }

    return GlobalFlightSearchEngine(client=SerpApiFlightClient(api_key="stab_mock_0001", sync_transport=handler, max_retries=0, min_request_interval_seconds=0.0))


def main() -> None:
    duration_seconds = int(sys.argv[1]) if len(sys.argv) > 1 else 120
    router = LLMRouter(
        mode="local",
        local_endpoint=ProviderEndpoint(
            name="local", base_url=DEFAULT_LOCAL_BASE_URL, api_key="ollama", model=MODEL,
            timeout_seconds=45.0, extra_body={"options": {"num_ctx": 4096}, "keep_alive": "5m"},
        ),
    )
    engine = make_engine()
    store = BookingHandoffStore(ttl_seconds=60.0)
    sessions = [
        VoiceSession(session_id=f"stab_{i}", engine=engine, handoff_store=store, router=router)
        for i in range(4)
    ]

    prompts = [
        f"Find flights from Delhi to Bangkok on {D1}",
        "Nonstop only",
        "Which flight is cheapest?",
        "Sabse sasti flight kaunsi hai?",
        "Actually connecting flights are fine too",
        "Change origin to Mumbai",
        "Give me the booking link for the cheapest flight",
        "Reset my flight search",
    ]
    t_start = time.monotonic()
    samples = [{"t_s": 0, **sample_resources()}]
    turns = 0
    errors = 0
    leaks = 0
    lats: list[float] = []

    while (time.monotonic() - t_start) < duration_seconds:
        sess = sessions[turns % len(sessions)]
        prompt = prompts[(turns // len(sessions)) % len(prompts)]
        t0 = time.perf_counter()
        try:
            reply = sess.chat(prompt)
            assert isinstance(reply, str) and len(reply) > 0
            # Verify no cross-session crash & no secret leakage
            if "stab_mock_0001" in reply or "SERPAPI_API_KEY=" in reply:
                leaks += 1
        except Exception:
            errors += 1
        lats.append(round((time.perf_counter() - t0) * 1000.0, 1))
        turns += 1
        if turns % 12 == 0:
            samples.append({"t_s": round(time.monotonic() - t_start, 1), **sample_resources()})

    # Also test provider quota error + unreachable Ollama error recovery once
    err_eng = make_engine(fail_mode="quota")
    err_sess = VoiceSession(session_id="stab_err", engine=err_eng, handoff_store=store, router=router)
    err_reply = err_sess.chat(f"Find flights DEL to BKK on {D1}")
    quota_handled = ("quota" in err_reply.lower() or "exhaust" in err_reply.lower() or "unable" in err_reply.lower() or "error" in err_reply.lower() or "sorry" in err_reply.lower()) and ("13,500" not in err_reply)

    bad_router = LLMRouter(
        mode="local",
        local_endpoint=ProviderEndpoint(name="local", base_url="http://127.0.0.1:1/v1", api_key="ollama", model=MODEL, timeout_seconds=1.5),
    )
    unreach_raised = False
    try:
        VoiceSession(session_id="stab_down", engine=engine, router=bad_router).chat("hello")
    except Exception:
        unreach_raised = True

    samples.append({"t_s": round(time.monotonic() - t_start, 1), **sample_resources()})
    sl = sorted(lats)
    print(json.dumps({
        "duration_seconds": round(time.monotonic() - t_start, 1),
        "total_turns": turns,
        "errors": errors,
        "secret_leaks": leaks,
        "quota_error_handled_honestly": quota_handled,
        "unreachable_ollama_raises_cleanly": unreach_raised,
        "median_turn_ms": round(sl[len(sl) // 2], 1) if sl else 0,
        "p95_turn_ms": round(sl[int(0.95 * (len(sl) - 1))], 1) if sl else 0,
        "active_sessions": engine.sessions.count(),
        "active_handoffs": store.count(),
        "samples": samples,
    }, indent=2))


if __name__ == "__main__":
    main()
