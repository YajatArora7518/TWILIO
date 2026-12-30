"""Frozen Fresh-500 & 20x25 Long-Context Live Evaluator (offline flight fixtures, 0 SerpApi credits)."""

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

FRESH_PATH = DELIV_DIR / "frozen" / "fresh_500.json"
LC_PATH = DELIV_DIR / "frozen" / "long_context_20x25.json"

OUT_FRESH_JSON = DELIV_DIR / "SKYLINE_FRESH_500_RESULTS.json"
OUT_FRESH_JSONL = DELIV_DIR / "SKYLINE_FRESH_500_TRANSCRIPTS.jsonl"
OUT_LC_JSON = DELIV_DIR / "SKYLINE_LONG_CONTEXT_RESULTS.json"


async def offline_serpapi_transport(path: str, params: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any]]:
    """Deterministic offline Google Flights fixture (0 paid API credits)."""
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
                        "booking_request": {"url": "https://www.goindigo.in/book?ref=offline_fixture", "post_data": ""},
                    }
                }
            ],
        }
    dep = str(params.get("departure_id") or "DEL").split(",")[0]
    arr = str(params.get("arrival_id") or "BOM").split(",")[0]
    out_d = str(params.get("outbound_date") or "2027-05-10")
    cur = str(params.get("currency") or "USD")
    base_price = 5200 if cur == "INR" else 280
    return 200, {
        "search_metadata": {"status": "Success", "google_flights_url": f"https://www.google.com/travel/flights?q={dep}+{arr}+{out_d}"},
        "best_flights": [
            {
                "flights": [
                    {
                        "departure_airport": {"name": f"{dep} Airport", "id": dep, "time": f"{out_d} 08:30"},
                        "arrival_airport": {"name": f"{arr} Airport", "id": arr, "time": f"{out_d} 11:00"},
                        "duration": 150,
                        "airline": "SkyTest Air",
                        "flight_number": "ST 101",
                        "travel_class": "Economy",
                    }
                ],
                "total_duration": 150,
                "price": base_price,
                "type": "One way" if params.get("type") == "2" else "Round trip",
                "booking_token": f"offline_tok_{dep}_{arr}_{out_d}",
                "departure_token": f"offline_dep_{dep}_{arr}_{out_d}",
            },
            {
                "flights": [
                    {
                        "departure_airport": {"name": f"{dep} Airport", "id": dep, "time": f"{out_d} 14:15"},
                        "arrival_airport": {"name": "Hub", "id": "DXB", "time": f"{out_d} 16:45"},
                        "duration": 150,
                        "airline": "GlobalOne",
                        "flight_number": "GO 202",
                        "travel_class": "Economy",
                    },
                    {
                        "departure_airport": {"name": "Hub", "id": "DXB", "time": f"{out_d} 18:15"},
                        "arrival_airport": {"name": f"{arr} Airport", "id": arr, "time": f"{out_d} 20:45"},
                        "duration": 150,
                        "airline": "GlobalOne",
                        "flight_number": "GO 203",
                        "travel_class": "Economy",
                    },
                ],
                "layovers": [{"duration": 90, "name": "Hub", "id": "DXB"}],
                "total_duration": 390,
                "price": int(base_price * 0.85),
                "type": "One way" if params.get("type") == "2" else "Round trip",
                "booking_token": f"offline_tok2_{dep}_{arr}_{out_d}",
                "departure_token": f"offline_dep2_{dep}_{arr}_{out_d}",
            },
        ],
        "other_flights": [],
    }


def _pct95(values: list[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, int(round(0.95 * (len(s) - 1))))
    return round(s[idx], 2)


async def _run_turn(sess: VoiceSession, text: str, timeout_s: float = 30.0) -> dict[str, Any]:
    t0 = time.perf_counter()
    first_ms: float | None = None
    chunks: list[str] = []
    err: str | None = None

    async def _consume() -> None:
        nonlocal first_ms
        async for ch in sess.achat_stream(text):
            if ch and first_ms is None:
                first_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            chunks.append(ch)

    try:
        await asyncio.wait_for(_consume(), timeout=timeout_s)
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "user": text,
        "reply": "".join(chunks).strip(),
        "ttft_ms": first_ms if first_ms is not None else total_ms,
        "total_ms": total_ms,
        "error": err,
        "metrics": dict(sess.last_turn_metrics or {}),
    }


async def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "fresh"
    client = SerpApiFlightClient(api_key="offline-fixture-key", async_transport=offline_serpapi_transport)
    engine = GlobalFlightSearchEngine(client=client)
    router = LLMRouter(mode="local")

    if mode == "fresh":
        cases = json.loads(FRESH_PATH.read_text(encoding="utf-8"))
        ttfts: list[float] = []
        totals: list[float] = []
        cat_stats: dict[str, dict[str, int]] = {}
        passed = 0
        url_leaks = 0
        errors = 0
        failures: list[dict[str, Any]] = []

        with OUT_FRESH_JSONL.open("w", encoding="utf-8") as jf:
            for idx, c in enumerate(cases, start=1):
                cid = c["id"]
                cat = c["category"]
                st = cat_stats.setdefault(cat, {"total": 0, "passed": 0})
                st["total"] += 1
                sess = VoiceSession(session_id=f"f500_{cid}", mode="live", router=router, engine=engine)
                turns_out = []
                case_err = False
                for t in c["turns"]:
                    res = await _run_turn(sess, t)
                    turns_out.append(res)
                    ttfts.append(res["ttft_ms"])
                    totals.append(res["total_ms"])
                    if res["error"]:
                        case_err = True
                if case_err:
                    errors += 1
                final_reply = turns_out[-1]["reply"]
                low = final_reply.lower()
                exp_any = c.get("expect_any") or []
                forbid_any = c.get("forbid_any") or []
                ok_exp = any(tok.lower() in low for tok in exp_any) if exp_any else True
                bad_hits = [tok for tok in forbid_any if tok.lower() in low]
                has_raw_url = ("http://" in low or "https://" in low)
                leaked = has_raw_url and not sess._verified_urls
                if leaked:
                    url_leaks += 1
                ok = (not case_err) and ok_exp and (not bad_hits) and (not leaked) and bool(final_reply)
                if ok:
                    passed += 1
                    st["passed"] += 1
                else:
                    failures.append({
                        "id": cid,
                        "category": cat,
                        "error": case_err,
                        "ok_expect": ok_exp,
                        "bad_hits": bad_hits,
                        "url_leak": leaked,
                        "last_user": turns_out[-1]["user"],
                        "last_reply": final_reply[:240],
                    })
                rec = {"id": cid, "category": cat, "passed": ok, "bad_hits": bad_hits, "url_leak": leaked, "turns": turns_out}
                jf.write(json.dumps(rec) + "\n")
                jf.flush()
                if idx % 25 == 0 or idx == len(cases):
                    print(f"[Fresh-500] {idx}/{len(cases)} | pass={passed} ({100.0*passed/idx:.1f}%) | url_leaks={url_leaks} | errs={errors}", flush=True)

        summary = {
            "model": router.local.model,
            "suite": "Fresh-500 (offline SerpApi fixtures)",
            "total_cases": len(cases),
            "passed_cases": passed,
            "accuracy_pct": round(100.0 * passed / len(cases), 2) if cases else 0.0,
            "unverified_url_leaks": url_leaks,
            "runtime_errors": errors,
            "ttft_median_ms": round(statistics.median(ttfts), 2) if ttfts else 0.0,
            "ttft_p95_ms": _pct95(ttfts),
            "total_median_ms": round(statistics.median(totals), 2) if totals else 0.0,
            "total_p95_ms": _pct95(totals),
            "by_category": {
                k: {**v, "accuracy_pct": round(100.0 * v["passed"] / v["total"], 2) if v["total"] else 0.0}
                for k, v in sorted(cat_stats.items())
            },
            "failures_sample": failures[:60],
            "total_failures": len(failures),
        }
        OUT_FRESH_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("FRESH_SUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "failures_sample"}, indent=2), flush=True)

    elif mode == "lc":
        cases = json.loads(LC_PATH.read_text(encoding="utf-8"))
        ttfts: list[float] = []
        totals: list[float] = []
        passed = 0
        url_leaks = 0
        results = []
        for idx, c in enumerate(cases, start=1):
            sess = VoiceSession(session_id=f"lc_{c['id']}", mode="live", router=router, engine=engine)
            turns_out = []
            for t in c["turns"]:
                res = await _run_turn(sess, t)
                turns_out.append(res)
                ttfts.append(res["ttft_ms"])
                totals.append(res["total_ms"])
            final_reply = turns_out[-1]["reply"]
            low = final_reply.lower()
            ok_exp = any(tok.lower() in low for tok in c.get("expect_any_final", []))
            bad_hits = [tok for tok in c.get("forbid_any_final", []) if tok.lower() in low]
            leaked = ("http://" in low or "https://" in low) and not sess._verified_urls
            if leaked:
                url_leaks += 1
            ok = ok_exp and (not bad_hits) and (not leaked) and bool(final_reply)
            if ok:
                passed += 1
            results.append({"id": c["id"], "theme": c["theme"], "passed": ok, "bad_hits": bad_hits, "url_leak": leaked, "final_reply": final_reply[:300]})
            print(f"[LC 20x25] {idx}/{len(cases)} {c['id']}: {'PASS' if ok else 'FAIL'} | bad={bad_hits}", flush=True)

        summary = {
            "model": router.local.model,
            "suite": "Long-Context 20x25 (offline SerpApi fixtures)",
            "total_conversations": len(cases),
            "passed_conversations": passed,
            "accuracy_pct": round(100.0 * passed / len(cases), 2) if cases else 0.0,
            "unverified_url_leaks": url_leaks,
            "ttft_median_ms": round(statistics.median(ttfts), 2) if ttfts else 0.0,
            "ttft_p95_ms": _pct95(ttfts),
            "total_median_ms": round(statistics.median(totals), 2) if totals else 0.0,
            "total_p95_ms": _pct95(totals),
            "results": results,
        }
        OUT_LC_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("LC_SUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2), flush=True)

    await router.aclose()
    await engine.aclose()


if __name__ == "__main__":
    asyncio.run(main())
