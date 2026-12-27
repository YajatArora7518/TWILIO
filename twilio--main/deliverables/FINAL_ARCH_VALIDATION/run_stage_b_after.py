"""Phase 4 — Re-run exact frozen 200-question Stage B benchmark on upgraded architecture.

Compares against the preserved Stage B baseline (`169/200`, `RC->PI=24`, `RI->PC=22`,
`retries=35`) in `INDEPENDENT_700_AUDIT/MODEL_PIPELINE_RESULTS_200.jsonl` without
modifying the frozen benchmark or grading rules.
"""
from __future__ import annotations

import asyncio
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
AUDIT_DIR = ROOT / "deliverables" / "INDEPENDENT_700_AUDIT"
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
    metrics = dict(getattr(sess, "last_turn_metrics", {}) or {})
    tele = dict(getattr(sess, "last_arch_telemetry", {}) or {})
    sem_ok, fmt_ok, extracted = grade_item(item, reply) if err is None else (False, False, None)
    return {
        "id": item["id"], "category": item["category"], "expected": item["expected"],
        "extracted": extracted, "passed": sem_ok, "format_valid": fmt_ok,
        "total_ms": ms, "retried_format": bool(metrics.get("retried_format")),
        "format_failure_kind": metrics.get("format_failure_kind"),
        "arch_telemetry": tele, "exception": err, "reply_preview": reply[:240],
    }


async def amain() -> None:
    items = [json.loads(l) for l in (AUDIT_DIR / "FROZEN_STAGE_AB_200.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    raw_map = {json.loads(l)["id"]: json.loads(l) for l in (AUDIT_DIR / "RAW_LLM_RESULTS_200.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    old_map = {json.loads(l)["id"]: json.loads(l) for l in (AUDIT_DIR / "MODEL_PIPELINE_RESULTS_200.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}

    results = []
    for idx, item in enumerate(items, 1):
        res = await run_one(item)
        results.append(res)
        if idx % 25 == 0:
            ok_n = sum(1 for r in results if r["passed"])
            print(f"[Stage B AFTER] {idx}/200 | pass={ok_n}/{idx} ({100*ok_n/idx:.1f}%)", flush=True)

    out_path = OUT_DIR / "STAGE_B_AFTER_RESULTS_200.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    ok = sum(1 for r in results if r["passed"])
    fmt = sum(1 for r in results if r["format_valid"])
    ret = sum(1 for r in results if r["retried_format"])
    exc = sum(1 for r in results if r["exception"])
    lats = [r["total_ms"] for r in results if r["total_ms"] > 0]
    rc_pc = rc_pi = ri_pc = ri_pi = 0
    old_ok_new_fail = old_fail_new_ok = 0
    for r in results:
        rp = bool(raw_map[r["id"]]["passed"])
        op = bool(old_map[r["id"]]["passed"])
        np = bool(r["passed"])
        if rp and np: rc_pc += 1
        elif rp and not np: rc_pi += 1
        elif not rp and np: ri_pc += 1
        else: ri_pi += 1
        if op and not np: old_ok_new_fail += 1
        if not op and np: old_fail_new_ok += 1

    print(f"STAGE_B_AFTER_200: {ok}/200 ({100*ok/200:.1f}%) | fmt={fmt}/200 | retries={ret} | exc={exc} | med_ms={statistics.median(lats):.1f}")
    print(f"VS_RAW: RC->PC={rc_pc} RC->PI={rc_pi} RI->PC={ri_pc} RI->PI={ri_pi}")
    print(f"VS_OLD_STAGE_B: old_fail->new_ok={old_fail_new_ok} | old_ok->new_fail={old_ok_new_fail}")


if __name__ == "__main__":
    asyncio.run(amain())
