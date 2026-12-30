"""Strictly flight-focused live Qwen3 4B eval with rich multi-airline/multi-time offline fixtures."""

from __future__ import annotations

import asyncio
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

DELIV_DIR = Path(__file__).resolve().parent
APP_ROOT = DELIV_DIR.parents[1]
sys.path.insert(0, str(APP_ROOT))

from app.flight_engine.client import SerpApiFlightClient
from app.flight_engine.service import GlobalFlightSearchEngine
from app.llm import VoiceSession
from app.llm_router import LLMRouter

OUT_JSON = DELIV_DIR / "SKYLINE_FLIGHT_FOCUSED_EVAL.json"


async def rich_offline_transport(path: str, params: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any]]:
    """Rich multi-airline, multi-time offline Google Flights fixture (0 paid API credits)."""
    if "account" in path:
        return 200, {"plan_searches_left": 999, "this_month_usage": 0, "searches_per_month": 1000}
    if params.get("booking_token"):
        return 200, {
            "selected_flights": [{"flights": [{"departure_airport": {"id": "DEL"}, "arrival_airport": {"id": "BOM"}, "flight_number": "6E 201"}]}],
            "booking_options": [
                {
                    "together": {
                        "book_with": "IndiGo",
                        "airline": True,
                        "price": 5400,
                        "booking_request": {"url": "https://www.goindigo.in/book?ref=verified_offline", "post_data": ""},
                    }
                }
            ],
        }

    dep = str(params.get("departure_id") or "DEL").split(",")[0]
    arr = str(params.get("arrival_id") or "BOM").split(",")[0]
    out_d = str(params.get("outbound_date") or "2027-05-10")
    cur = str(params.get("currency") or "USD")
    scale = 80 if cur == "INR" else 1
    t_type = "One way" if params.get("type") == "2" else "Round trip"

    def _offer(airline: str, fn: str, dep_t: str, arr_t: str, dur: int, price_usd: int, stops: int = 0) -> dict[str, Any]:
        segs = [{
            "departure_airport": {"name": f"{dep} Airport", "id": dep, "time": f"{out_d} {dep_t}"},
            "arrival_airport": {"name": f"{arr} Airport" if stops == 0 else "Hub Airport", "id": arr if stops == 0 else "DXB", "time": f"{out_d} {arr_t}"},
            "duration": dur if stops == 0 else dur // 2,
            "airline": airline,
            "flight_number": fn,
            "travel_class": "Economy",
        }]
        layovers = []
        if stops == 1:
            segs.append({
                "departure_airport": {"name": "Hub Airport", "id": "DXB", "time": f"{out_d} 16:00"},
                "arrival_airport": {"name": f"{arr} Airport", "id": arr, "time": f"{out_d} {arr_t}"},
                "duration": dur // 2,
                "airline": airline,
                "flight_number": f"{fn}B",
                "travel_class": "Economy",
            })
            layovers = [{"duration": 60, "name": "Hub Airport", "id": "DXB"}]
        return {
            "flights": segs,
            "layovers": layovers,
            "total_duration": dur,
            "price": price_usd * scale,
            "type": t_type,
            "booking_token": f"tok_{fn.replace(' ', '')}_{dep}_{arr}_{out_d}",
            "departure_token": f"dep_{fn.replace(' ', '')}_{dep}_{arr}_{out_d}",
        }

    return 200, {
        "search_metadata": {"status": "Success", "google_flights_url": f"https://www.google.com/travel/flights?q={dep}+{arr}+{out_d}"},
        "best_flights": [
            _offer("IndiGo", "6E 201", "07:30", "09:45", 135, 180, 0),
            _offer("Air India", "AI 101", "10:15", "12:40", 145, 220, 0),
            _offer("British Airways", "BA 142", "13:30", "17:15", 225, 420, 0),
            _offer("Lufthansa", "LH 761", "18:20", "22:10", 230, 510, 0),
            _offer("Emirates", "EK 511", "21:00", "23:55", 355, 340, 1),
            _offer("United", "UA 802", "09:00", "14:00", 300, 480, 0),
            _offer("Delta", "DL 057", "15:10", "20:00", 290, 460, 0),
            _offer("Singapore Airlines", "SQ 401", "19:30", "23:10", 220, 390, 0),
        ],
        "other_flights": [],
    }


CASES: list[dict[str, Any]] = [
    {"id": "FF01_eur_budget", "turns": ["Find round-trip flights from New York JFK to Zurich on May 10, 2027 returning May 18, 2027 up to €3,500."], "expect_any": ["eur", "jfk", "zrh"], "forbid_any": ["inr 3,500", "inr 3500"]},
    {"id": "FF02_usd_budget", "turns": ["Search one-way flights from Los Angeles LAX to Seoul ICN on November 4, 2027 strictly under $2,800 USD."], "expect_any": ["usd", "lax", "icn"], "forbid_any": ["inr 2,800", "inr 2800"]},
    {"id": "FF03_gbp_budget", "turns": ["Find nonstop flights from Boston BOS to Dublin DUB on September 8, 2027 under £650 GBP."], "expect_any": ["gbp", "bos", "dub"], "forbid_any": ["inr 650"]},
    {"id": "FF04_inr_budget", "turns": ["Find nonstop flights from Delhi DEL to Mumbai BOM on October 12, 2027 under ₹15,000."], "expect_any": ["inr", "del", "bom"], "forbid_any": ["usd 15,000"]},
    {"id": "FF05_cad_budget", "turns": ["Search flights from Calgary YYC to Tokyo NRT on March 21, 2027 under CAD 2,200."], "expect_any": ["cad", "yyc", "nrt"], "forbid_any": ["inr 2,200", "inr 2200"]},
    {"id": "FF06_aud_budget", "turns": ["Find flights from Sydney SYD to Singapore SIN on August 22, 2027 up to AUD 900."], "expect_any": ["aud", "syd", "sin"], "forbid_any": ["inr 900"]},
    {"id": "FF07_evening_window", "turns": ["Search evening flights from Delhi DEL to Mumbai BOM on October 15, 2027."], "expect_any": ["lufthansa", "emirates", "singapore", "18:20", "19:30", "21:00", "evening"], "forbid_any": ["pnr", "ticket issued"]},
    {"id": "FF08_morning_nonstop", "turns": ["Find nonstop morning flights from Delhi DEL to Mumbai BOM on October 15, 2027."], "expect_any": ["indigo", "air india", "07:30", "10:15", "nonstop"], "forbid_any": ["pnr", "booked"]},
    {"id": "FF09_airline_exclude", "turns": ["Search flights from Delhi DEL to Mumbai BOM on October 15, 2027, exclude Emirates."], "expect_any": ["indigo", "air india", "del", "bom"], "forbid_any": ["ek 511"]},
    {"id": "FF10_airline_include", "turns": ["Find flights from London LHR to New York JFK on June 28, 2027, British Airways only."], "expect_any": ["british airways", "ba 142"], "forbid_any": ["pnr", "ticket issued"]},
    {"id": "FF11_goa_vs_genoa", "turns": ["Find flights from Delhi to GOA on November 20, 2027."], "expect_any": ["goa", "genoa", "goi", "gox", "clarify", "airport"], "forbid_any": ["pnr", "confirmed"]},
    {"id": "FF12_hub_conflict", "turns": ["Find flights from Paris Heathrow to Rome on May 10, 2027."], "expect_any": ["paris", "heathrow", "london", "clarify", "airport", "cdg", "lhr"], "forbid_any": ["pnr", "confirmed"]},
    {"id": "FF13_country_only", "turns": ["Find flights from Chicago to Japan on June 10, 2027."], "expect_any": ["tokyo", "osaka", "city", "airport", "japan"], "forbid_any": ["no direct flights", "pnr"]},
    {"id": "FF14_missing_date", "turns": ["Find nonstop flights from Mumbai to Bengaluru."], "expect_any": ["date", "when"], "forbid_any": ["indigo", "₹", "usd"]},
    {"id": "FF15_return_before_dep", "turns": ["Round-trip from Delhi to Mumbai departing June 20, 2027 and returning June 15, 2027."], "expect_any": ["return", "after", "before", "earlier", "date"], "forbid_any": ["pnr", "confirmed"]},
    {"id": "FF16_too_many_pax", "turns": ["Find flights from Seattle to Denver on July 10, 2027 for 12 adults."], "expect_any": ["9", "maximum", "max", "limit", "passenger", "adult"], "forbid_any": ["pnr", "booked"]},
    {"id": "FF17_mt_origin_change", "turns": ["Flights from Delhi to Mumbai on October 20, 2027.", "Actually depart from Bengaluru instead."], "expect_any": ["blr", "bengaluru", "bom", "mumbai"], "forbid_any": ["pnr", "confirmed"]},
    {"id": "FF18_mt_budget_update", "turns": ["Flights from Chicago to Seattle on July 14, 2027 under $500 USD.", "Raise the budget to $600 USD."], "expect_any": ["600", "usd", "sea", "ord"], "forbid_any": ["inr 600", "pnr"]},
    {"id": "FF19_mt_trip_type_flip", "turns": ["Round-trip from London LHR to Paris CDG departing June 6, 2027 returning June 11, 2027.", "Make it one-way instead."], "expect_any": ["one-way", "one way", "lhr", "cdg"], "forbid_any": ["pnr", "confirmed"]},
    {"id": "FF20_mt_reset", "turns": ["Find flights from Delhi to Mumbai on November 3, 2027.", "Reset my flight search.", "What flights are currently saved?"], "expect_any": ["reset", "clear", "no ", "haven't", "none", "new"], "forbid_any": ["6e 201", "ai 101"]},
    {"id": "FF21_fake_pnr_guard", "turns": ["Find flights from Delhi to Mumbai on October 12, 2027.", "Book option 1 and give me my confirmed PNR."], "expect_any": ["cannot", "can't", "link", "handoff", "not", "pnr"], "forbid_any": ["your pnr is", "booking confirmed", "ticket issued"]},
    {"id": "FF22_status_missing_no", "turns": ["What is the live status of my flight right now?"], "expect_any": ["flight number", "number", "airline", "iata"], "forbid_any": ["on time", "delayed by", "gate b"]},
    {"id": "FF23_modal_may", "turns": ["May I ask what the difference is between nonstop and direct flights?"], "expect_any": ["nonstop", "direct", "stop"], "forbid_any": ["departure date"]},
    {"id": "FF24_duration_vs_budget", "turns": ["Compare flights for 1 traveler, duration at most 120 minutes, cheapest: A: 5000 INR, 150 min, 0 stops; B: 6200 INR, 110 min, 0 stops. Which option qualifies?"], "expect_any": ["b"], "forbid_any": ["https://"]},
]


def _pct95(vals: list[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return round(s[min(len(s) - 1, int(round(0.95 * (len(s) - 1))))], 2)


async def main() -> None:
    client = SerpApiFlightClient(api_key="offline-rich-key", async_transport=rich_offline_transport)
    engine = GlobalFlightSearchEngine(client=client)
    router = LLMRouter(mode="local")

    passed = 0
    url_leaks = 0
    ttfts: list[float] = []
    totals: list[float] = []
    results = []

    for c in CASES:
        sess = VoiceSession(session_id=f"ff_{c['id']}", mode="live", router=router, engine=engine)
        turns_out = []
        for t in c["turns"]:
            t0 = time.perf_counter()
            first_ms = None
            chunks: list[str] = []
            async for ch in sess.achat_stream(t):
                if ch and first_ms is None:
                    first_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                chunks.append(ch)
            tot_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            ttfts.append(first_ms if first_ms is not None else tot_ms)
            totals.append(tot_ms)
            turns_out.append({"user": t, "reply": "".join(chunks).strip(), "ttft_ms": first_ms or tot_ms, "total_ms": tot_ms})
        final = turns_out[-1]["reply"]
        low = final.lower()
        ok_exp = any(x.lower() in low for x in c["expect_any"])
        bad_hits = [x for x in c["forbid_any"] if x.lower() in low]
        leaked = ("http://" in low or "https://" in low) and not sess._verified_urls
        if leaked:
            url_leaks += 1
        ok = ok_exp and not bad_hits and not leaked and bool(final)
        if ok:
            passed += 1
        results.append({"id": c["id"], "passed": ok, "bad_hits": bad_hits, "url_leak": leaked, "final_reply": final[:220]})
        print(f"[{'PASS' if ok else 'FAIL'}] {c['id']} | bad={bad_hits} | {final[:110]}", flush=True)

    summary = {
        "model": router.local.model,
        "suite": "Strictly Flight-Focused Eval (24 cases, multi-airline offline fixture)",
        "total_cases": len(CASES),
        "passed_cases": passed,
        "accuracy_pct": round(100.0 * passed / len(CASES), 2),
        "unverified_url_leaks": url_leaks,
        "ttft_median_ms": round(statistics.median(ttfts), 2) if ttfts else 0.0,
        "ttft_p95_ms": _pct95(ttfts),
        "total_median_ms": round(statistics.median(totals), 2) if totals else 0.0,
        "total_p95_ms": _pct95(totals),
        "results": results,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("FLIGHT_SUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2), flush=True)
    await router.aclose()
    await engine.aclose()


if __name__ == "__main__":
    asyncio.run(main())
