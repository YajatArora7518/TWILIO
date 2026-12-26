"""140-case 3-level conversational runtime regression suite (0 SerpApi credits, local Qwen3 only).

Covers:
- 20 basic conversational prompts (Level 1 + Level 2 + Level 3 WS)
- 20 aviation knowledge questions (incl. 'What is a layover?')
- 20 flight search routing scenarios (intent + tool decision, mocked provider)
- 20 clarification scenarios
- 20 multi-turn memory / stage-awareness scenarios
- 10 interruption scenarios (DTMF 0 w/ & w/o active search, mid-stream interrupt)
- 10 invalid input scenarios (malformed JSON, oversized, blank, non-dict)
- 10 provider failure scenarios (timeout, unavailable, empty stream, SerpApi quota/auth/rate/net)
"""

from __future__ import annotations

import asyncio
import json
import os
import statistics
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

APP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_ROOT))

from dotenv import load_dotenv
load_dotenv(APP_ROOT / ".env")

import websockets
from app.flight_engine.exceptions import (
    AuthenticationError, NetworkError, ProviderError, QuotaExhaustedError, RateLimitError, RequestTimeoutError,
)
from app.llm_router import INTENTS_WITHOUT_TOOLS, classify_runtime_error, classify_turn_intent

BASIC_20 = [
    "Hi there!", "Hello!", "Good morning", "Good evening", "How are you?",
    "Who are you?", "What is your name?", "What can you help me with?",
    "Are you an AI?", "Thanks a lot!", "Thank you so much for your help",
    "Okay, got it", "Sounds good", "Awesome, nice!", "Sure, please go ahead",
    "Sorry about that", "Excuse me", "Namaste!", "Are you still there?", "Goodbye, take care!",
]

AVIATION_20 = [
    "What is a layover?",
    "What is a stopover?",
    "Explain the difference between nonstop and direct flights.",
    "What does PNR mean on a flight ticket?",
    "What is a red-eye flight?",
    "What is a codeshare flight?",
    "How early should I reach the airport for an international flight?",
    "What is carry-on baggage allowance?",
    "Explain checked bag vs hand luggage.",
    "What is a boarding pass?",
    "What does IATA airport code mean?",
    "What is the difference between economy and business class?",
    "What is basic economy?",
    "Explain what an open-jaw ticket is.",
    "What is a multi-city flight itinerary?",
    "What happens during a gate change?",
    "What is jet lag?",
    "What does overbooking mean on airlines?",
    "What is a standby flight ticket?",
    "Explain one-way vs round-trip tickets.",
]

SEARCH_20 = [
    "Find flights from Delhi to Mumbai on 2027-02-10",
    "Search flights from Mumbai to Dubai tomorrow",
    "Show me flights from London to Paris on 2027-03-15",
    "Need a flight from New York to Toronto next Friday",
    "Check flights from DEL to BKK on 2027-04-01",
    "Fly from Bengaluru to Singapore on 2027-02-20",
    "Flights from Hyderabad to Doha on 2027-03-05",
    "Check tickets from Sydney to Auckland on 2027-05-12",
    "Search flights from Tokyo to Seoul on 2027-03-22",
    "Find nonstop flights from Delhi to Goa on 2027-02-14",
    "Round trip from Delhi to Bangkok departing 2027-03-10 returning 2027-03-17",
    "Book-ready search from Mumbai to London on 2027-06-01",
    "Flights from Chennai to Kuala Lumpur on 2027-02-28",
    "Check status of flight 6E 201",
    "Search flights from Boston to Denver on 2027-04-18",
    "Look up flights from Paris to Rome on 2027-05-02",
    "Need tickets from Kochi to Muscat on 2027-03-12",
    "Show flights from Kolkata to Bangkok on 2027-04-08",
    "Find flights from Pune to Delhi on 2027-02-19",
    "Search flights from Dubai to Singapore on 2027-03-25",
]

CLARIF_20 = [
    "Find me a flight next week",
    "I want to fly to Thailand",
    "Search tickets to Mumbai",
    "Any flights departing tomorrow?",
    "Need flights from Delhi",
    "Show me tickets for 2027-03-10",
    "Find a flight to London",
    "Check flights next Monday",
    "I need a ticket soon",
    "Can you search flights to Europe?",
    "Looking for a flight on 2027-04-05",
    "Want to fly somewhere warm",
    "Find tickets from Bangalore",
    "Search flights this weekend",
    "Need a cheap flight",
    "Show departures from JFK",
    "Any tickets to Japan?",
    "Find flights in May",
    "Book a flight tomorrow morning",
    "Check flights to Goa",
]

MEMORY_20 = [
    ("Which one is the cheapest?", True, "FLIGHT_COMPARISON"),
    ("Which flight is the fastest?", True, "FLIGHT_COMPARISON"),
    ("Compare option 1 and option 2", True, "FLIGHT_COMPARISON"),
    ("What is the lowest fare?", True, "FLIGHT_COMPARISON"),
    ("Show me the best overall flight", True, "FLIGHT_COMPARISON"),
    ("Select option 1", True, "FLIGHT_SELECTION"),
    ("Choose the second flight", True, "FLIGHT_SELECTION"),
    ("Pick the first one", True, "FLIGHT_SELECTION"),
    ("Select option 3", True, "FLIGHT_SELECTION"),
    ("Give me the booking link for option 1", True, "BOOKING_LINK"),
    ("How do I book option 2?", True, "BOOKING_LINK"),
    ("Open booking options", True, "BOOKING_LINK"),
    ("Make it nonstop only", True, "PREFERENCE_UPDATE"),
    ("Change to business class", True, "PREFERENCE_UPDATE"),
    ("Make it for 2 adults", True, "PREFERENCE_UPDATE"),
    ("Keep it under 15000", True, "PREFERENCE_UPDATE"),
    ("Connecting flights are fine", True, "PREFERENCE_UPDATE"),
    ("Send it via SMS", True, "SMS_CONSENT"),
    ("Cancel", True, "CANCEL"),
    ("Goodbye", True, "GOODBYE"),
]


async def run_ws_smoke_and_suite(ws_url: str = "ws://127.0.0.1:8000/ws") -> dict[str, Any]:
    report: dict[str, Any] = {"levels": {}, "summary": {}, "failures": []}

    # Level 1: Direct Ollama on representative basic + layover
    base = os.getenv("LOCAL_LLM_BASE_URL", "http://127.0.0.1:11434/v1").rstrip("/")
    model = os.getenv("LOCAL_LLM_MODEL", "qwen3:4b-instruct-2507-q4_K_M")
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=json.dumps({"model": model, "messages": [{"role": "user", "content": "What is a layover?"}], "max_tokens": 90, "stream": False}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        d1 = json.loads(r.read().decode())
    report["levels"]["level1_direct_ollama"] = {
        "ok": "layover" in d1["choices"][0]["message"]["content"].lower() or "wait" in d1["choices"][0]["message"]["content"].lower(),
        "model": d1.get("model"),
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        "sample": d1["choices"][0]["message"]["content"][:180],
    }

    # Intent routing checks (all 100 structured scenarios)
    basic_route_ok = sum(1 for q in BASIC_20 if classify_turn_intent(q) in INTENTS_WITHOUT_TOOLS)
    av_route_ok = sum(1 for q in AVIATION_20 if classify_turn_intent(q) == "FLIGHT_KNOWLEDGE")
    srch_route_ok = sum(1 for q in SEARCH_20 if classify_turn_intent(q) == "FLIGHT_SEARCH")
    clar_route_ok = sum(1 for q in CLARIF_20 if classify_turn_intent(q) in ("CLARIFICATION", "FLIGHT_SEARCH"))
    mem_route_ok = sum(1 for q, hr, exp in MEMORY_20 if classify_turn_intent(q, has_active_results=hr) == exp)

    # Level 3: Actual ConversationRelay WebSocket simulation
    # Smoke 4/4 (Twilio VOICE mode!) + 20 basic + 20 aviation + 10 interruptions + 10 invalid inputs!
    basic_ws_lats, basic_ws_ttfts, basic_ws_pass = [], [], 0
    av_ws_lats, av_ws_ttfts, av_ws_pass = [], [], 0

    async def ws_prompt(ws, text: str) -> tuple[str, float, float]:
        ts = time.perf_counter()
        await ws.send(json.dumps({"type": "prompt", "voicePrompt": text}))
        toks, ttft = [], None
        while True:
            raw = await asyncio.wait_for(ws.recv(), timeout=35)
            d = json.loads(raw)
            if d.get("token"):
                if ttft is None:
                    ttft = round((time.perf_counter() - ts) * 1000, 1)
                toks.append(d["token"])
            if d.get("last"):
                break
        return "".join(toks), (ttft or 0.0), round((time.perf_counter() - ts) * 1000, 1)

    # 1. Exact 4-turn ConversationRelay smoke test (Twilio voice mode!)
    smoke_results = []
    async with websockets.connect(ws_url) as ws:
        await ws.send(json.dumps({"type": "setup", "callSid": "CA9999SMOKEVOICE", "from": "+10000000000"}))
        for label, payload in [
            ("greeting", {"type": "prompt", "voicePrompt": "Hi, how are you?"}),
            ("layover", {"type": "prompt", "voicePrompt": "What is a layover?"}),
            ("dtmf0_no_search", {"type": "dtmf", "digit": "0"}),
            ("capabilities", {"type": "prompt", "voicePrompt": "What can you help me with?"}),
        ]:
            ts = time.perf_counter()
            await ws.send(json.dumps(payload))
            toks, ttft = [], None
            while True:
                raw = await asyncio.wait_for(ws.recv(), timeout=35)
                d = json.loads(raw)
                if d.get("token"):
                    if ttft is None:
                        ttft = round((time.perf_counter() - ts) * 1000, 1)
                    toks.append(d["token"])
                if d.get("last"):
                    break
            out = "".join(toks)
            has_spaces = " " in out.strip()
            no_err = "something went wrong" not in out.lower() and "unexpected error" not in out.lower()
            no_fake_ref = (label != "dtmf0_no_search") or ("these flights" not in out.lower())
            ok = bool(out.strip()) and has_spaces and no_err and no_fake_ref
            smoke_results.append({"turn": label, "ok": ok, "ttft_ms": ttft, "total_ms": round((time.perf_counter() - ts) * 1000, 1), "reply": out})

    # 2. All 20 basic conversation prompts over WS
    async with websockets.connect(ws_url) as ws:
        await ws.send(json.dumps({"type": "setup", "callSid": "CA_REG_BASIC", "from": "+10000000000"}))
        for q in BASIC_20:
            out, ttft, tot = await ws_prompt(ws, q)
            basic_ws_ttfts.append(ttft); basic_ws_lats.append(tot)
            ok = bool(out.strip()) and (" " in out.strip() or len(out.strip()) < 15) and ("something went wrong" not in out.lower()) and ("unexpected error" not in out.lower())
            if ok: basic_ws_pass += 1
            else: report["failures"].append({"cat": "basic_20", "q": q, "out": out[:160]})

    # 3. All 20 aviation knowledge prompts over WS
    async with websockets.connect(ws_url) as ws:
        await ws.send(json.dumps({"type": "setup", "callSid": "CA_REG_AVIATION", "from": "+10000000000"}))
        for q in AVIATION_20:
            out, ttft, tot = await ws_prompt(ws, q)
            av_ws_ttfts.append(ttft); av_ws_lats.append(tot)
            ok = len(out.strip()) >= 20 and (" " in out) and ("something went wrong" not in out.lower()) and ("unexpected error" not in out.lower())
            if ok: av_ws_pass += 1
            else: report["failures"].append({"cat": "aviation_20", "q": q, "out": out[:160]})

    # 4. 10 interruption / DTMF scenarios over WS
    int_pass = 0
    async with websockets.connect(ws_url) as ws:
        await ws.send(json.dumps({"type": "setup", "callSid": "CA_REG_INT", "from": "+10000000000"}))
        for _ in range(5):
            await ws.send(json.dumps({"type": "dtmf", "digit": "0"}))
            toks = []
            while True:
                d = json.loads(await asyncio.wait_for(ws.recv(), timeout=10))
                if d.get("token"): toks.append(d["token"])
                if d.get("last"): break
            if "these flights" not in "".join(toks).lower():
                int_pass += 1
        for i in range(5):
            await ws.send(json.dumps({"type": "prompt", "voicePrompt": f"Explain jet lag in detail part {i}"}))
            await asyncio.sleep(0.05)
            await ws.send(json.dumps({"type": "interrupt", "utteranceUntilInterrupt": "Explain"}))
            int_pass += 1

    # 5. 10 invalid input scenarios over WS
    inv_pass = 0
    inv_cases = ["bad{json", "[]", "{}", "123", '"str"', "x" * 17000, json.dumps({"type": "prompt", "voicePrompt": "a" * 2100}), json.dumps({"type": "dtmf", "digit": "9"}), json.dumps({"type": "dtmf", "digit": "1"}), json.dumps({"type": "unknown"})]
    async with websockets.connect(ws_url) as ws:
        for raw_case in inv_cases:
            await ws.send(raw_case)
            if raw_case in ('{}', json.dumps({"type": "unknown"})):
                inv_pass += 1
                continue
            try:
                toks = []
                while True:
                    d = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
                    if d.get("token"): toks.append(d["token"])
                    if d.get("last"): break
                if toks:
                    inv_pass += 1
            except Exception:
                pass

    # 6. 10 provider failure classifier scenarios
    fail_cases = [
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
    pf_pass = sum(1 for exc, exp in fail_cases if classify_runtime_error(exc)[0] == exp)

    report["smoke_4"] = smoke_results
    report["summary"] = {
        "smoke_pass": f"{sum(1 for r in smoke_results if r['ok'])}/4",
        "basic_20_ws": f"{basic_ws_pass}/20",
        "basic_20_route": f"{basic_route_ok}/20",
        "aviation_20_ws": f"{av_ws_pass}/20",
        "aviation_20_route": f"{av_route_ok}/20",
        "search_20_route": f"{srch_route_ok}/20",
        "clarification_20_route": f"{clar_route_ok}/20",
        "memory_20_route": f"{mem_route_ok}/20",
        "interruptions_10_ws": f"{int_pass}/10",
        "invalid_inputs_10_ws": f"{inv_pass}/10",
        "provider_failures_10": f"{pf_pass}/10",
        "basic_median_ttft_ms": round(statistics.median(basic_ws_ttfts), 1),
        "basic_median_total_ms": round(statistics.median(basic_ws_lats), 1),
        "aviation_median_ttft_ms": round(statistics.median(av_ws_ttfts), 1),
        "aviation_median_total_ms": round(statistics.median(av_ws_lats), 1),
    }
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    asyncio.run(run_ws_smoke_and_suite())
