"""Phase 1 — Exact Stage B rerun on commit 06bc095 (after _has_repetition_loop fix)."""
from __future__ import annotations

import asyncio
import json
import os
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
AUDIT_DIR = ROOT / "deliverables" / "INDEPENDENT_700_AUDIT"
PREV_DIR = ROOT / "deliverables" / "FINAL_ARCH_VALIDATION"
OUT_DIR = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(AUDIT_DIR) not in sys.path:
    sys.path.insert(0, str(AUDIT_DIR))

os.environ.setdefault("AI_PROVIDER_MODE", "local")
os.environ.setdefault("LOCAL_LLM_BASE_URL", "http://127.0.0.1:11434/v1")
os.environ.setdefault("LOCAL_LLM_MODEL", "qwen3:4b-instruct-2507-q4_K_M")

from app.llm import VoiceSession
from run_stage_a_raw_200 import grade_item


class ModelOnlyVoiceSession(VoiceSession):
    def _try_reasoning_fast_path(self, user_text: str, t0: float) -> str | None:  # type: ignore[override]
        return None


def _pct(vals: list[float], p: float) -> float:
    s = sorted(vals)
    return round(s[min(len(s) - 1, max(0, int(round(p * (len(s) - 1)))))], 1)


async def run_one(item: dict[str, Any]) -> dict[str, Any]:
    sess = ModelOnlyVoiceSession(mode="live", response_format="voice", enable_fast_path=False)
    t0 = time.perf_counter()
    chunks: list[str] = []
    err = None
    try:
        async for ch in sess.achat_stream(item["prompt"]):
            if ch:
                chunks.append(ch)
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    reply = "".join(chunks).strip()
    m = dict(getattr(sess, "last_turn_metrics", {}) or {})
    sem_ok, fmt_ok, extracted = grade_item(item, reply) if err is None else (False, False, None)
    return {
        "id": item["id"], "category": item["category"], "expected": item["expected"],
        "extracted": extracted, "passed": sem_ok, "format_valid": fmt_ok,
        "total_ms": ms, "retried_format": bool(m.get("retried_format")),
        "format_failure_kind": m.get("format_failure_kind"),
        "finish_reason": m.get("finish_reason"),
        "exception": err, "reply_preview": reply[:240],
    }


async def amain() -> None:
    items = [json.loads(l) for l in (AUDIT_DIR / "FROZEN_STAGE_AB_200.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    prev_map = {json.loads(l)["id"]: json.loads(l) for l in (PREV_DIR / "STAGE_B_AFTER_RESULTS_200.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    raw_map = {json.loads(l)["id"]: json.loads(l) for l in (AUDIT_DIR / "RAW_LLM_RESULTS_200.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}

    results = []
    for idx, item in enumerate(items, 1):
        r = await run_one(item)
        results.append(r)
        if idx % 25 == 0:
            ok_n = sum(1 for x in results if x["passed"])
            print(f"[Stage B 06bc095] {idx}/200 | pass={ok_n}/{idx} ({100*ok_n/idx:.1f}%)", flush=True)

    with (OUT_DIR / "STAGE_B_06bc095_RESULTS_200.jsonl").open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    ok = sum(1 for r in results if r["passed"])
    fmt = sum(1 for r in results if r["format_valid"])
    ret = sum(1 for r in results if r["retried_format"])
    exc = sum(1 for r in results if r["exception"])
    lats = [r["total_ms"] for r in results if r["total_ms"] > 0]
    ffk = Counter(r["format_failure_kind"] for r in results if not r["passed"])
    rec_rep = sum(1 for r in results if r["passed"] and not prev_map[r["id"]]["passed"] and prev_map[r["id"]]["format_failure_kind"] == "repetition_loop")
    new_reg = [r["id"] for r in results if not r["passed"] and prev_map[r["id"]]["passed"]]
    rc_pi = sum(1 for r in results if raw_map[r["id"]]["passed"] and not r["passed"])
    ri_pc = sum(1 for r in results if not raw_map[r["id"]]["passed"] and r["passed"])

    print(f"STAGE_B_06bc095: {ok}/200 ({100*ok/200:.1f}%) | fmt={fmt}/200 ({100*fmt/200:.1f}%) | retries={ret} | exc={exc}")
    print(f"  LAT: P50={_pct(lats,0.5)}ms P95={_pct(lats,0.95)}ms P99={_pct(lats,0.99)}ms MAX={max(lats):.1f}ms")
    print(f"  RECOVERED_REP_FAILS={rec_rep}/11 | NEW_REGRESSIONS={len(new_reg)} {new_reg}")
    print(f"  VS_RAW: RC->PI={rc_pi} RI->PC={ri_pc} | FAIL_KINDS={dict(ffk)}")
    for r in results:
        if not r["passed"]:
            print(f"  FAIL {r['id']} [{r['category']}]: exp={r['expected']} ext={r['extracted']} fmt={r['format_valid']} ffk={r['format_failure_kind']} ms={r['total_ms']}")


if __name__ == "__main__":
    asyncio.run(amain())
