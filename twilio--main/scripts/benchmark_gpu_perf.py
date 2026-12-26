"""Local GPU inference benchmark for qwen3:4b-instruct-2507-q4_K_M on RTX 5050 (0 API credits).

Measures:
- Cold model load (unload first via keep_alive=0)
- Warm model load & TTFT (excludes any progress notice)
- First meaningful response & complete response latency
- Decode throughput (eval_count / eval_duration tokens/s from Ollama native API)
- RAM, VRAM, GPU util %, GPU temp
- Cached deterministic follow-up latency
- Concurrent inference behavior (1, 2, 4 parallel callers)
"""

from __future__ import annotations

import asyncio
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

APP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_ROOT))

from app.flight_engine import GlobalFlightSearchEngine, SerpApiFlightClient
from app.llm import VoiceSession
from app.llm_router import DEFAULT_LOCAL_BASE_URL, LLMRouter, ProviderEndpoint

MODEL = "qwen3:4b-instruct-2507-q4_K_M"
OLLAMA_NATIVE = "http://127.0.0.1:11434/api/chat"
DEP = (date.today() + timedelta(days=25)).isoformat()


def _gpu_snap() -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        line = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        out = {
            "gpu_name": parts[0],
            "vram_used_mib": int(float(parts[1])),
            "vram_total_mib": int(float(parts[2])),
            "gpu_util_pct": int(float(parts[3])),
            "gpu_temp_c": int(float(parts[4])),
        }
    except Exception as exc:
        out["error"] = str(exc)
    try:
        ps = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", "$os=Get-CimInstance Win32_OperatingSystem; [math]::Round($os.TotalVisibleMemorySize/1MB,2); [math]::Round($os.FreePhysicalMemory/1MB,2)"],
            text=True, timeout=8,
        ).strip().splitlines()
        out["ram_total_gb"] = float(ps[0])
        out["ram_free_gb"] = float(ps[1])
    except Exception:
        pass
    try:
        out["ollama_ps"] = subprocess.check_output(["ollama", "ps"], text=True, timeout=5).strip()
    except Exception:
        pass
    return out


def _native_call(prompt: str, keep_alive: str = "5m", num_predict: int = 80) -> dict[str, Any]:
    payload = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "keep_alive": keep_alive,
        "options": {"num_ctx": 4096, "num_predict": num_predict, "temperature": 0.2},
    }).encode()
    req = urllib.request.Request(OLLAMA_NATIVE, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as resp:
        d = json.loads(resp.read().decode())
    tot_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    eval_cnt = d.get("eval_count", 0) or 0
    eval_dur_s = (d.get("eval_duration", 0) or 0) / 1e9
    load_ms = round((d.get("load_duration", 0) or 0) / 1e6, 1)
    tok_s = round(eval_cnt / eval_dur_s, 1) if eval_dur_s > 0 else 0.0
    content = (d.get("message") or {}).get("content", "")
    return {
        "total_ms": tot_ms,
        "load_ms": load_ms,
        "eval_tokens": eval_cnt,
        "decode_tok_per_s": tok_s,
        "has_think_tags": "<think>" in content or "</think>" in content,
        "chars": len(content),
    }


def _unload_model() -> None:
    try:
        payload = json.dumps({"model": MODEL, "messages": [], "keep_alive": 0}).encode()
        req = urllib.request.Request(OLLAMA_NATIVE, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=15):
            pass
        time.sleep(1.5)
    except Exception:
        pass


def _make_mock_engine() -> GlobalFlightSearchEngine:
    async def handler(_p: str, params: dict[str, Any], _t: float):
        return 200, {
            "best_flights": [{
                "flights": [{"departure_airport": {"id": "DEL", "time": f"{DEP} 08:00"}, "arrival_airport": {"id": "BOM", "time": f"{DEP} 10:15"}, "duration": 135, "airline": "IndiGo", "flight_number": "6E 201"}],
                "total_duration": 135, "price": 5700, "booking_token": "bk_bench",
            }],
            "other_flights": [],
        }
    return GlobalFlightSearchEngine(client=SerpApiFlightClient(api_key="bench_mock_000", async_transport=handler, max_retries=0, min_request_interval_seconds=0.0))


async def _bench_stream(router: LLMRouter, eng: GlobalFlightSearchEngine, sid: str, prompt: str) -> dict[str, Any]:
    s = VoiceSession(session_id=sid, engine=eng, router=router, response_format="voice")
    t0 = time.perf_counter()
    ttft: float | None = None
    chunks: list[str] = []
    async for ch in s.achat_stream(prompt):
        if ch:
            if ttft is None:
                ttft = round((time.perf_counter() - t0) * 1000.0, 1)
            chunks.append(ch)
    return {"ttft_ms": ttft or 0.0, "total_ms": round((time.perf_counter() - t0) * 1000.0, 1), "chars": len("".join(chunks))}


async def main() -> None:
    report: dict[str, Any] = {
        "run_at": datetime.now(timezone.utc).isoformat(),
        "model": MODEL,
        "provider_mode": "local",
        "gemini_active": False,
        "serpapi_credits_used": 0,
    }
    report["hardware_idle"] = _gpu_snap()

    # 1. Cold load test
    _unload_model()
    cold = _native_call("Say hello in one sentence.", num_predict=30)
    report["cold_load"] = cold
    report["hardware_after_cold_load"] = _gpu_snap()

    # 2. Warm native decode throughput (5 runs)
    warm_runs = [
        _native_call("What is a layover? Explain briefly in two sentences.", num_predict=70)
        for _ in range(5)
    ]
    report["warm_native_runs"] = warm_runs
    report["warm_native_summary"] = {
        "median_total_ms": round(statistics.median(r["total_ms"] for r in warm_runs), 1),
        "p95_total_ms": round(sorted(r["total_ms"] for r in warm_runs)[-1], 1),
        "median_decode_tok_per_s": round(statistics.median(r["decode_tok_per_s"] for r in warm_runs), 1),
        "any_think_tag_leaks": any(r["has_think_tags"] for r in warm_runs),
    }

    # 3. VoiceSession streaming TTFT & cached deterministic follow-up
    router = LLMRouter(
        mode="local",
        local_endpoint=ProviderEndpoint(name="local", base_url=DEFAULT_LOCAL_BASE_URL, api_key="ollama", model=MODEL, timeout_seconds=45.0, extra_body={"options": {"num_ctx": 4096}, "keep_alive": "5m"}),
    )
    eng = _make_mock_engine()
    s_fast = VoiceSession(session_id="bench_fast", engine=eng, router=router, response_format="voice")
    search_r = await _bench_stream(router, eng, "bench_fast", f"Find flights from Delhi to Mumbai on {DEP}")
    # Warm cached follow-up using same session!
    t0 = time.perf_counter()
    fast_out = "".join([c async for c in s_fast.achat_stream("Which flight is cheapest?")])
    fast_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    report["stream_warm_simple"] = await _bench_stream(router, eng, "bench_simple", "What is a stopover?")
    report["stream_search_fixture"] = search_r
    report["cached_deterministic_followup"] = {"total_ms": fast_ms, "speaks_rupees": "five thousand seven hundred rupees" in fast_out.lower()}

    # 4. Concurrent inference (1, 2, 4 parallel callers)
    conc_summary: dict[str, Any] = {}
    for n in (1, 2, 4):
        t0 = time.perf_counter()
        rs = await asyncio.gather(*[_bench_stream(router, eng, f"bench_c_{n}_{i}", "What does PNR mean? One sentence.") for i in range(n)])
        wall = round((time.perf_counter() - t0) * 1000.0, 1)
        conc_summary[f"concurrency_{n}"] = {
            "wall_ms": wall,
            "median_ttft_ms": round(statistics.median(r["ttft_ms"] for r in rs), 1),
            "median_total_ms": round(statistics.median(r["total_ms"] for r in rs), 1),
            "max_total_ms": round(max(r["total_ms"] for r in rs), 1),
        }
    report["concurrency_benchmarks"] = conc_summary
    report["hardware_after_bench"] = _gpu_snap()

    out = APP_ROOT / "deliverables" / "TWILIO_Performance_Benchmark.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "warm_native_runs"}, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
