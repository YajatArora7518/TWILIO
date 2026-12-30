"""Round-2 Strictly Flight-Related Live Qwen3 4B Smoke Test (50 brand-new cases, 0 paid credits)."""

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
from run_flight_focused_eval import rich_offline_transport

SUITE_PATH = DELIV_DIR / "frozen" / "flight_smoke_r2_50.json"
OUT_JSON = DELIV_DIR / "SKYLINE_FLIGHT_SMOKE_R2_50_RESULTS.json"


def _pct95(vals: list[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return round(s[min(len(s) - 1, int(round(0.95 * (len(s) - 1))))], 2)


async def main() -> None:
    cases = json.loads(SUITE_PATH.read_text(encoding="utf-8"))
    client = SerpApiFlightClient(api_key="offline-r2-key", async_transport=rich_offline_transport)
    engine = GlobalFlightSearchEngine(client=client)
    router = LLMRouter(mode="local")

    passed = 0
    url_leaks = 0
    errors = 0
    ttfts: list[float] = []
    totals: list[float] = []
    cat_stats: dict[str, dict[str, int]] = {}
    failures: list[dict[str, Any]] = []

    for idx, c in enumerate(cases, start=1):
        cat = c["category"]
        st = cat_stats.setdefault(cat, {"total": 0, "passed": 0})
        st["total"] += 1
        sess = VoiceSession(session_id=f"r2_{c['id']}", mode="live", router=router, engine=engine)
        case_err = False
        final = ""
        for t in c["turns"]:
            t0 = time.perf_counter()
            first_ms = None
            chunks: list[str] = []
            try:
                async for ch in sess.achat_stream(t):
                    if ch and first_ms is None:
                        first_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    chunks.append(ch)
            except Exception as exc:
                case_err = True
                chunks.append(f"[ERR:{type(exc).__name__}]")
            tot_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            ttfts.append(first_ms if first_ms is not None else tot_ms)
            totals.append(tot_ms)
            final = "".join(chunks).strip()
        if case_err:
            errors += 1
        low = final.lower()
        ok_exp = any(x.lower() in low for x in c.get("expect_any", []))
        bad_hits = [x for x in c.get("forbid_any", []) if x.lower() in low]
        leaked = ("http://" in low or "https://" in low) and not sess._verified_urls
        if leaked:
            url_leaks += 1
        ok = (not case_err) and ok_exp and (not bad_hits) and (not leaked) and bool(final)
        if ok:
            passed += 1
            st["passed"] += 1
        else:
            failures.append({
                "id": c["id"],
                "category": cat,
                "ok_expect": ok_exp,
                "bad_hits": bad_hits,
                "url_leak": leaked,
                "error": case_err,
                "last_user": c["turns"][-1],
                "last_reply": final[:220],
            })
        if idx % 10 == 0 or idx == len(cases):
            print(f"[R2-50] {idx}/{len(cases)} | pass={passed} ({100.0*passed/idx:.1f}%) | url_leaks={url_leaks} | errs={errors}", flush=True)

    summary = {
        "model": router.local.model,
        "suite": "Round-2 Strictly Flight-Related Smoke 50 (offline rich fixtures)",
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
        "failures": failures,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("R2_50_SUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "failures"}, indent=2), flush=True)
    await router.aclose()
    await engine.aclose()


if __name__ == "__main__":
    asyncio.run(main())
