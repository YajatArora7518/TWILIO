"""Live local ConversationRelay WebSocket simulation (real Qwen3 + mocked SerpApi, 0 credits).

Measures actual TTFT, total latency, natural speech spacing, currency pronunciation
(₹5,700 -> 'five thousand seven hundred rupees'), barge-in interruption, and session isolation.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import sys
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

APP_ROOT = Path(r"C:\Users\yajat\Downloads\twilio--main\twilio--main")
sys.path.insert(0, str(APP_ROOT))

import app.main as main_mod
from app.flight_engine import GlobalFlightSearchEngine, SerpApiFlightClient
from app.llm import VoiceSession
from app.llm_router import LLMRouter, DEFAULT_LOCAL_BASE_URL, ProviderEndpoint

DEP = (date.today() + timedelta(days=25)).isoformat()
MODEL = "qwen3:4b-instruct-2507-q4_K_M"


def _make_mock_engine() -> GlobalFlightSearchEngine:
    async def handler(_path: str, params: dict[str, Any], _timeout: float):
        dep = params.get("departure_id", "DEL").split(",")[0]
        arr = params.get("arrival_id", "BOM").split(",")[0]
        dt = params.get("outbound_date", DEP)
        return 200, {
            "best_flights": [
                {
                    "flights": [
                        {
                            "departure_airport": {"id": dep, "time": f"{dt} 08:00"},
                            "arrival_airport": {"id": arr, "time": f"{dt} 10:15"},
                            "duration": 135,
                            "airline": "IndiGo",
                            "flight_number": "6E 201",
                        }
                    ],
                    "total_duration": 135,
                    "price": 5700,
                    "booking_token": "bk_sim_5700",
                }
            ],
            "other_flights": [],
        }

    return GlobalFlightSearchEngine(
        client=SerpApiFlightClient(
            api_key="voice_sim_mock_000",
            async_transport=handler,
            max_retries=0,
            min_request_interval_seconds=0.0,
        )
    )


async def _collect_stream(sess: VoiceSession, text: str) -> tuple[str, float, float]:
    t0 = time.perf_counter()
    ttft: float | None = None
    chunks: list[str] = []
    async for ch in sess.achat_stream(text):
        if ch:
            if ttft is None:
                ttft = round((time.perf_counter() - t0) * 1000.0, 1)
            chunks.append(ch)
    return "".join(chunks), (ttft or 0.0), round((time.perf_counter() - t0) * 1000.0, 1)


async def main() -> None:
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

    eng = _make_mock_engine()
    s1 = VoiceSession(session_id="CA_VOICE_SIM_1", engine=eng, router=router, response_format="voice")
    s2 = VoiceSession(session_id="CA_VOICE_SIM_2", engine=eng, router=router, response_format="voice")

    # 1. Warm greeting + cold model load timing
    g_out, g_ttft, g_tot = await _collect_stream(s1, "Hi, how are you?")
    # 2. Aviation Q&A (checks natural spacing & zero Markdown)
    l_out, l_ttft, l_tot = await _collect_stream(s1, "What is a layover?")
    # 3. Live mocked flight search (DEL -> BOM, INR 5,700)
    f_out, f_ttft, f_tot = await _collect_stream(s1, f"Find flights from Delhi to Mumbai on {DEP}")
    # 4. Fast-path cheapest follow-up in VOICE mode -> MUST say "five thousand seven hundred rupees"!
    c_out, c_ttft, c_tot = await _collect_stream(s1, "Which flight is cheapest?")
    # 5. Mid-stream barge-in cancellation check
    t_cancel = asyncio.create_task(_collect_stream(s1, "Explain turbulence in detail across five sentences."))
    await asyncio.sleep(0.08)
    t_cancel.cancel()
    cancelled_cleanly = False
    try:
        await t_cancel
    except asyncio.CancelledError:
        cancelled_cleanly = True
    # 6. Post-interrupt recovery turn on s1
    p_out, p_ttft, p_tot = await _collect_stream(s1, "What does PNR mean?")
    # 7. Concurrent isolated session s2 searches DEL -> GOA
    s2_out, _, s2_tot = await _collect_stream(s2, f"Find flights from Delhi to Goa on {DEP}")
    s1_dest = eng.sessions.get_or_create("CA_VOICE_SIM_1").last_search_result.resolved_destination.codes
    s2_dest = eng.sessions.get_or_create("CA_VOICE_SIM_2").last_search_result.resolved_destination.codes
    isolated = ("BOM" in s1_dest) and (bool(set(s2_dest) & {"GOI", "GOX"}))

    warm_totals = [l_tot, f_tot, p_tot]
    report = {
        "model": MODEL,
        "gemini_active": router.status_snapshot()["gemini_active"],
        "serpapi_credits_used": 0,
        "greeting_cold": {"ttft_ms": g_ttft, "total_ms": g_tot, "reply": g_out, "has_spaces": " " in g_out},
        "layover_warm": {"ttft_ms": l_ttft, "total_ms": l_tot, "reply": l_out, "no_markdown": "**" not in l_out},
        "search_voice": {"ttft_ms": f_ttft, "total_ms": f_tot, "reply": f_out, "speaks_rupees": "five thousand seven hundred rupees" in f_out.lower()},
        "cheapest_voice_fastpath": {"ttft_ms": c_ttft, "total_ms": c_tot, "reply": c_out, "speaks_rupees": "five thousand seven hundred rupees" in c_out.lower(), "speaks_duration": "2 hours and 15 minutes" in c_out.lower()},
        "barge_in_cancelled_cleanly": cancelled_cleanly,
        "post_interrupt_recovery": {"ttft_ms": p_ttft, "total_ms": p_tot, "ok": "passenger name record" in p_out.lower() or "booking" in p_out.lower() or "record" in p_out.lower(), "reply": p_out},
        "session_isolation": {"ok": isolated, "s1_dest": s1_dest, "s2_dest": s2_dest},
        "warm_median_total_ms": round(statistics.median(warm_totals), 1),
    }
    print(json.dumps(report, indent=2))
    out_file = APP_ROOT / "reports" / "FINAL_PREPROD_VOICE_AUDIT.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
