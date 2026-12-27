"""Measure Phase 1 effectiveness: old choice budget (180->160) vs new adaptive budget (512/768->1024).

Uses real local Ollama qwen3:4b-instruct-2507-q4_K_M directly (ZERO paid APIs, ZERO fabricated data).
Measures: format validity, semantic accuracy, truncation (finish_reason=length), retry frequency,
latency median/P95, and repetition loops.
"""
from __future__ import annotations

import json
import re
import statistics
import time
from pathlib import Path
from typing import Any

import requests

HERE = Path(__file__).resolve().parent
OLLAMA_CHAT = "http://127.0.0.1:11434/api/chat"
MODEL = "qwen3:4b-instruct-2507-q4_K_M"

# 16 genuinely hard multi-step choice questions testing reasoning length & Final answer format
CASES = [
    ("PC-01", "A price of 320 rises 25%, then falls 15%. What is the final price? A 340, B 352, C 368, D 400.", "A"),
    ("PC-02", "A box has 3 red and 7 blue marbles. Two are drawn without replacement. P(both red)? A 1/15, B 9/100, C 3/10, D 1/5.", "A"),
    ("PC-03", "A clock gains 3 minutes per real hour. Correct at noon. After 5 real hours what does it display? A 5:00, B 5:03, C 5:15, D 4:45.", "C"),
    ("PC-04", "Five runners finish with no ties. Lee before Jo, Jo before Sam, Kai after Sam, Ren before Lee. Who is third? A Jo, B Kai, C Lee, D Sam.", "A"),
    ("PC-05", "If every orange card is heavy and no heavy card is wet, which is impossible? A wet orange, B dry orange, C heavy blue, D wet blue.", "A"),
    ("PC-06", "8 seats in a row. Seats 2, 4 and 6 are unusable. How many adjacent usable pairs exist? A 1, B 2, C 3, D 4.", "A"),
    ("PC-07", "Two machines complete a job in 6 and 12 hours separately. Working together, how long? A 3, B 4, C 6, D 9 hours.", "B"),
    ("PC-08", "40 km at 20 km/h then another 40 km at 40 km/h. Average speed? A 30, B 26.67, C 20, D 40 km/h.", "B"),
    ("PC-09", "Directed graph: P->Q=7, P->R=3, R->Q=2, Q->S=4, R->S=12. Shortest P->S cost? A 7, B 9, C 11, D 15.", "B"),
    ("PC-10", "Schedule tasks P Q R S T: Q before P; T after R; R after P; S before Q. Third task? A P, B Q, C R, D S.", "A"),
    ("PC-11", "At least one of A,B is true. If A then not C. If B then C. Must hold? A both A and B, B exactly one of A and B, C C true, D C false.", "B"),
    ("PC-12", "3 printers take 12 min to print 90 pages together. How long for 1 printer to print 30 pages? A 4, B 6, C 12, D 36.", "C"),
    ("PC-13", "Hypothetical flights: budget strictly under 8000, max 1 stop, dur <= 175m. A: 8000 nonstop 155m; B: 7850 2-stop 160m; C: 7950 1-stop 170m; D: 7900 nonstop 176m.", "C"),
    ("PC-14", "Hypothetical: 3 travelers, total budget 15000 incl 300/traveler fees, max 1 stop. A: 4900+fees nonstop; B: 4600+fees 1-stop; C: 4400+fees 2-stop; D: 5000+fees nonstop.", "B"),
    ("PC-15", "Hypothetical: max 2 stops, max 180m, fastest under or at 7000. A: 6900 175m 1-stop; B: 7001 120m nonstop; C: 7000 160m 2-stop; D: 6800 159m 3-stop.", "C"),
    ("PC-16", "A 500-dollar item gets discounted 10% twice consecutively. Final price? A 400, B 405, C 450, D 410.", "B"),
]

_FINAL_RE = re.compile(r"Final\s+answer\s*:\s*([A-D])\b", re.I)


def _call_ollama(prompt: str, max_tokens: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    resp = requests.post(
        OLLAMA_CHAT,
        json={
            "model": MODEL,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "First work out the answer briefly. Verify against the option values, "
                        "then end with one line 'Final answer: X', where X is A, B, C, or D."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "options": {"temperature": 0.0, "num_ctx": 4096, "num_predict": max_tokens},
            "keep_alive": "10m",
        },
        timeout=90,
    )
    resp.raise_for_status()
    data = resp.json()
    content = (data.get("message") or {}).get("content") or ""
    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    m = _FINAL_RE.findall(content)
    picked = m[-1].upper() if m else None
    done_reason = data.get("done_reason") or ""
    return {
        "picked": picked,
        "format_valid": picked is not None,
        "truncated": done_reason == "length",
        "eval_count": int(data.get("eval_count") or 0),
        "ms": ms,
        "content": content,
    }


def run_config(name: str, init_tok: int, retry_tok: int) -> dict[str, Any]:
    rows = []
    retries = 0
    trunc = 0
    fmt_ok = 0
    sem_ok = 0
    lats = []
    toks = []
    for cid, prompt, gold in CASES:
        r1 = _call_ollama(prompt, init_tok)
        used_retry = False
        final = r1
        if not r1["format_valid"]:
            retries += 1
            used_retry = True
            r2 = _call_ollama(prompt + " End with 'Final answer: X'.", retry_tok)
            final = r2
            lats.append(r1["ms"] + r2["ms"])
            toks.append(r1["eval_count"] + r2["eval_count"])
        else:
            lats.append(r1["ms"])
            toks.append(r1["eval_count"])
        if r1["truncated"]:
            trunc += 1
        if final["format_valid"]:
            fmt_ok += 1
        if final["picked"] == gold:
            sem_ok += 1
        rows.append({
            "id": cid, "gold": gold, "picked": final["picked"],
            "format_valid": final["format_valid"], "semantic_ok": final["picked"] == gold,
            "truncated_init": r1["truncated"], "retried": used_retry,
            "tokens_total": toks[-1], "ms_total": lats[-1],
        })
    s_lat = sorted(lats)
    summary = {
        "config": name, "init_max_tokens": init_tok, "retry_max_tokens": retry_tok,
        "n": len(CASES), "format_valid": fmt_ok, "semantic_ok": sem_ok,
        "semantic_pct": round(100 * sem_ok / len(CASES), 1),
        "format_valid_pct": round(100 * fmt_ok / len(CASES), 1),
        "truncated_init": trunc, "retries": retries,
        "median_tokens": round(statistics.median(toks), 1),
        "median_ms": round(statistics.median(lats), 1),
        "p95_ms": round(s_lat[int(0.95 * (len(s_lat) - 1))], 1),
        "rows": rows,
    }
    print(f"[{name}] fmt={fmt_ok}/16 ({summary['format_valid_pct']}%) | sem={sem_ok}/16 ({summary['semantic_pct']}%) | trunc={trunc} | retries={retries} | med_tok={summary['median_tokens']} | med_ms={summary['median_ms']} | P95={summary['p95_ms']}", flush=True)
    return summary


def main() -> None:
    old = run_config("old_9d96b7b_180_160", 180, 160)
    new = run_config("new_3bf884e_768_1024", 768, 1024)
    out = {"model": MODEL, "old": old, "new": new}
    (HERE / "PHASE_1_BUDGET_AB_RESULTS.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
