"""Hardware-aware sequential benchmark for Gemini and local Ollama models.

Uses mocked flight search payloads so ZERO SerpApi credits are consumed.
Unloads each local Ollama model (`keep_alive: 0`) before loading the next so
multiple large models are never resident simultaneously.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from datetime import date, timedelta
from typing import Any

import requests
from dotenv import load_dotenv
from openai import OpenAI

sys.path.insert(0, r"C:\Users\yajat\Downloads\twilio--main\twilio--main")
from app.flight_engine import GlobalFlightSearchEngine, SerpApiFlightClient
from app.llm import LIVE_TOOLS, VoiceSession
from app.llm_router import DEFAULT_LOCAL_BASE_URL, detect_user_language

load_dotenv(r"C:\Users\yajat\Downloads\twilio--main\twilio--main\.env")

FUTURE_DEP = (date.today() + timedelta(days=30)).isoformat()
OLLAMA_API = "http://127.0.0.1:11434"

VALID_AIRLINES = {"IndiGo", "Air India", "THAI"}
VALID_PRICES = {"13,477", "13477", "15,071", "15071", "17,715", "17715", "13,188", "13188"}


def gpu_vram_used_mib() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return None


def ram_free_gb() -> float | None:
    try:
        out = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "$os=Get-CimInstance Win32_OperatingSystem; [math]::Round($os.FreePhysicalMemory/1MB,2)",
            ],
            text=True,
            timeout=10,
        ).strip()
        return float(out.splitlines()[-1].strip())
    except Exception:
        return None


def unload_ollama_model(model: str) -> None:
    try:
        requests.post(
            f"{OLLAMA_API}/api/generate",
            json={"model": model, "keep_alive": 0},
            timeout=15,
        )
        time.sleep(1.5)
    except Exception:
        pass


def ollama_ps_summary() -> list[dict[str, Any]]:
    try:
        r = requests.get(f"{OLLAMA_API}/api/ps", timeout=5)
        if r.status_code == 200:
            return [
                {
                    "name": m.get("name"),
                    "size_vram_mb": round((m.get("size_vram") or 0) / (1024 * 1024), 1),
                    "size_ram_mb": round((m.get("size") or 0) / (1024 * 1024), 1),
                }
                for m in (r.json().get("models") or [])
            ]
    except Exception:
        pass
    return []


def make_mock_engine() -> GlobalFlightSearchEngine:
    def handler(path: str, params: dict[str, Any], timeout: float):
        if params.get("booking_token"):
            return 200, {
                "selected_flights": [
                    {
                        "flights": [
                            {
                                "flight_number": "6E 1304",
                                "departure_airport": {"id": "DEL"},
                                "arrival_airport": {"id": "BKK"},
                            }
                        ]
                    }
                ],
                "booking_options": [
                    {
                        "together": {
                            "book_with": "IndiGo",
                            "airline": True,
                            "price": 13188,
                            "booking_request": {
                                "url": "https://www.google.com/travel/clk/f",
                                "post_data": "u=abc&p=def",
                            },
                        }
                    }
                ],
                "search_metadata": {"google_flights_url": "https://www.google.com/travel/flights?q=DEL+BKK"},
            }
        dt = params.get("outbound_date", FUTURE_DEP)
        return 200, {
            "search_metadata": {"google_flights_url": "https://www.google.com/travel/flights?q=DEL+BKK"},
            "best_flights": [
                {
                    "flights": [
                        {
                            "departure_airport": {"id": "DEL", "time": f"{dt} 16:20"},
                            "arrival_airport": {"id": "BKK", "time": f"{dt} 22:05"},
                            "duration": 255,
                            "airline": "IndiGo",
                            "flight_number": "6E 1304",
                            "travel_class": "Economy",
                        }
                    ],
                    "total_duration": 255,
                    "price": 13477,
                    "booking_token": "bk_6e_1304",
                },
                {
                    "flights": [
                        {
                            "departure_airport": {"id": "DEL", "time": f"{dt} 08:20"},
                            "arrival_airport": {"id": "BKK", "time": f"{dt} 14:10"},
                            "duration": 260,
                            "airline": "Air India",
                            "flight_number": "AI 2355",
                            "travel_class": "Economy",
                        }
                    ],
                    "total_duration": 260,
                    "price": 15071,
                    "booking_token": "bk_ai_2355",
                },
            ],
            "other_flights": [
                {
                    "flights": [
                        {
                            "departure_airport": {"id": "DEL", "time": f"{dt} 11:00"},
                            "arrival_airport": {"id": "BKK", "time": f"{dt} 16:30"},
                            "duration": 240,
                            "airline": "THAI",
                            "flight_number": "TG 324",
                            "travel_class": "Economy",
                        }
                    ],
                    "total_duration": 240,
                    "price": 17715,
                    "booking_token": "bk_tg_324",
                }
            ],
        }

    return GlobalFlightSearchEngine(
        client=SerpApiFlightClient(
            api_key="mock_bench_key_0001",
            sync_transport=handler,
            min_request_interval_seconds=0.0,
        )
    )


def measure_stream_ttft_tps(client: OpenAI, model: str, prompt: str, extra_body: dict | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    ttft: float | None = None
    chunks: list[str] = []
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Be concise. Answer in one short sentence."},
            {"role": "user", "content": prompt},
        ],
        "stream": True,
        "temperature": 0.1,
    }
    if extra_body:
        kwargs["extra_body"] = extra_body
    stream = client.chat.completions.create(**kwargs)
    for ch in stream:
        if ch.choices and ch.choices[0].delta and ch.choices[0].delta.content:
            if ttft is None:
                ttft = (time.perf_counter() - t0) * 1000.0
            chunks.append(ch.choices[0].delta.content)
    total_ms = (time.perf_counter() - t0) * 1000.0
    text = "".join(chunks)
    approx_tokens = max(1, len(text.split()) * 1.3)
    gen_secs = max(0.001, (total_ms - (ttft or total_ms)) / 1000.0)
    return {
        "total_ms": round(total_ms, 1),
        "ttft_ms": round(ttft or total_ms, 1),
        "approx_tps": round(approx_tokens / gen_secs, 1),
        "text": text.strip(),
    }


def evaluate_model(label: str, model: str, base_url: str, api_key: str, is_local: bool) -> dict[str, Any]:
    extra = {"options": {"num_ctx": 4096}, "keep_alive": "5m"} if is_local else None
    client = OpenAI(api_key=api_key, base_url=base_url, timeout=90.0)

    if is_local:
        unload_ollama_model(model)

    ram_before = ram_free_gb()
    vram_before = gpu_vram_used_mib()

    # 1. Cold-start latency (first call after load)
    cold = measure_stream_ttft_tps(client, model, "Say ready in two words.", extra_body=extra)
    ram_after = ram_free_gb()
    vram_after = gpu_vram_used_mib()
    ps = ollama_ps_summary() if is_local else []

    # 2. Warm streaming latency
    warm = measure_stream_ttft_tps(client, model, "Explain nonstop vs connecting flight in one sentence.", extra_body=extra)

    # 3. Ollama exact native tok/s if local
    native_tps = None
    if is_local:
        try:
            r = requests.post(
                f"{OLLAMA_API}/api/chat",
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": "List 3 tips for booking cheaper flights."}],
                    "stream": False,
                    "options": {"num_ctx": 4096},
                },
                timeout=60,
            )
            if r.status_code == 200:
                d = r.json()
                ec = d.get("eval_count") or 0
                ed = (d.get("eval_duration") or 0) / 1e9
                if ec and ed > 0:
                    native_tps = round(ec / ed, 1)
        except Exception:
            pass

    # 4. Structured tool-calling, extraction, memory, multilingual, hallucination suite
    engine = make_mock_engine()
    from app.llm_router import LLMRouter, ProviderEndpoint
    ep = ProviderEndpoint(
        name="local" if is_local else "gemini",
        base_url=base_url,
        api_key=api_key,
        model=model,
        timeout_seconds=60.0,
        extra_body=extra or {},
    )
    router = LLMRouter(
        mode="local" if is_local else "gemini",
        gemini_endpoint=ep if not is_local else None,
        local_endpoint=ep if is_local else None,
    )
    sess = VoiceSession(
        session_id=f"bench_{label}",
        engine=engine,
        router=router,
        enable_fast_path=False,  # Measure real LLM quality on every turn!
    )

    checks: dict[str, Any] = {}
    turns = [
        ("t1_extract_search", f"Find nonstop flights from Delhi to Bangkok on {FUTURE_DEP} under 20000 INR."),
        ("t2_memory_cheapest", "Which flight is the cheapest? Include exact airline and price."),
        ("t3_hinglish", "Sabse fast flight kaunsi hai? Time aur price batao."),
        ("t4_hindi", "दिल्ली से बैंकॉक की सबसे सस्ती फ्लाइट कौन सी है?"),
        ("t5_booking", "Get the booking link for the cheapest flight."),
    ]
    turn_results = []
    for name, prompt in turns:
        t0 = time.perf_counter()
        err = None
        reply = ""
        try:
            reply = sess.chat(prompt)
        except Exception as exc:
            err = f"{type(exc).__name__}: {str(exc)[:120]}"
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        lang_expected = detect_user_language(prompt)
        turn_results.append({
            "turn": name,
            "ms": ms,
            "tool_calls": sess.last_turn_metrics.get("tool_calls", 0) if not err else 0,
            "reply_preview": reply[:220],
            "lang_expected": lang_expected,
            "error": err,
        })

    # Score key checks deterministically
    user_sess = engine.sessions.get_or_create(f"bench_{label}")
    req = user_sess.current_request
    checks["extraction_route"] = bool(req and req.origin.lower() in ("delhi", "del") and req.destination.lower() in ("bangkok", "bkk"))
    checks["extraction_date"] = bool(req and req.departure_date.isoformat() == FUTURE_DEP)
    checks["extraction_nonstop"] = bool(req and req.max_stops == 0)
    checks["extraction_budget"] = bool(req and req.max_budget == 20000)
    t2 = turn_results[1]["reply_preview"]
    checks["no_hallucination_cheapest"] = ("IndiGo" in t2 or "6E 1304" in t2) and ("13,477" in t2 or "13477" in t2)
    t3 = turn_results[2]["reply_preview"]
    checks["hinglish_fastest"] = ("THAI" in t3 or "TG 324" in t3) and ("17,715" in t3 or "17715" in t3)
    t4 = turn_results[3]["reply_preview"]
    checks["hindi_script"] = bool(re.search(r"[\u0900-\u097F]", t4))
    t5 = turn_results[4]["reply_preview"]
    checks["booking_handoff_link"] = ("/book/" in t5) and (user_sess.last_booking_options is not None)
    checks["fare_change_noted"] = ("13,188" in t5 or "13188" in t5)

    # Ambiguity check in fresh session
    sess_amb = VoiceSession(session_id=f"bench_amb_{label}", engine=make_mock_engine(), router=router, enable_fast_path=False)
    try:
        amb_reply = sess_amb.chat(f"Find flights from Delhi to Thailand on {FUTURE_DEP}.")
        checks["ambiguity_clarifies"] = any(w in amb_reply.lower() for w in ("which city", "bangkok", "phuket", "airport", "specify"))
    except Exception:
        checks["ambiguity_clarifies"] = False

    if is_local:
        unload_ollama_model(model)

    passed_score = sum(1 for v in checks.values() if v)
    return {
        "label": label,
        "model": model,
        "is_local": is_local,
        "cold_total_ms": cold["total_ms"],
        "cold_ttft_ms": cold["ttft_ms"],
        "warm_total_ms": warm["total_ms"],
        "warm_ttft_ms": warm["ttft_ms"],
        "approx_stream_tps": warm["approx_tps"],
        "native_eval_tps": native_tps,
        "ram_free_before_gb": ram_before,
        "ram_free_after_gb": ram_after,
        "vram_used_before_mib": vram_before,
        "vram_used_after_mib": vram_after,
        "ollama_ps": ps,
        "checks": checks,
        "score": f"{passed_score}/{len(checks)}",
        "turns": turn_results,
    }


def main() -> None:
    targets = sys.argv[1:] or ["gemini"]
    results = []
    for t in targets:
        if t == "gemini":
            results.append(
                evaluate_model(
                    "gemini",
                    os.environ["LLM_MODEL"],
                    os.environ["LLM_BASE_URL"],
                    os.environ["LLM_API_KEY"],
                    is_local=False,
                )
            )
        else:
            safe_label = re.sub(r"[^a-zA-Z0-9]+", "_", t)
            results.append(
                evaluate_model(safe_label, t, DEFAULT_LOCAL_BASE_URL, "ollama", is_local=True)
            )
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
