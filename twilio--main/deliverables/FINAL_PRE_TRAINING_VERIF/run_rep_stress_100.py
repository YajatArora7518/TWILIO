"""Phase 2 — 100 independent repetition-detector stress tests."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.llm import _has_repetition_loop

OUT_FILE = Path(__file__).resolve().parent / "REPETITION_DETECTOR_100.jsonl"


def build_cases() -> list[tuple[str, str, str, bool]]:
    cases = []
    # 25 legitimate repeated flight comparisons (expected False)
    for i in range(25):
        fee = 200 + i * 25
        pax = 1 + (i % 4)
        filler_a = " ".join(f"check{i}_{k}" for k in range(38))
        filler_b = " ".join(f"step{i}_{k}" for k in range(38))
        filler_c = " ".join(f"note{i}_{k}" for k in range(38))
        txt = (
            f"Option A: total cost per traveler is {4000+i*50} plus {fee} fee for {pax} pax. {filler_a}. "
            f"Option B: total cost per traveler is {4200+i*50} plus {fee} fee for {pax} pax. {filler_b}. "
            f"Option C: total cost per traveler is {4400+i*50} plus {fee} fee for {pax} pax. {filler_c}. "
            f"Option D: total cost per traveler is {4600+i*50} plus {fee} fee for {pax} pax."
        )
        cases.append((f"REP-LEG-FL-{i+1:02d}", "legit_flight_cmp", txt, False))

    # 25 legitimate repeated numerical/scheduling phrases (expected False)
    for i in range(25):
        gap_a = " ".join(f"taskA{i}_{k}" for k in range(42))
        gap_b = " ".join(f"taskB{i}_{k}" for k in range(42))
        txt = (
            f"Step 1: time required for this segment is {10+i} minutes. {gap_a}. "
            f"Step 2: time required for this segment is {20+i} minutes. {gap_b}. "
            f"Step 3: time required for this segment is {30+i} minutes."
        )
        cases.append((f"REP-LEG-NS-{i+1:02d}", "legit_num_sched", txt, False))

    # 25 genuine short repetition loops (expected True)
    for i in range(25):
        phrase = f"checking the budget constraint number {i} now "
        cases.append((f"REP-LOOP-S-{i+1:02d}", "genuine_short_loop", phrase * 4, True))

    # 25 genuine long repetition loops (expected True)
    for i in range(25):
        phrase = f"let me double check option {chr(65 + i % 4)} against the total budget and stop limit "
        cases.append((f"REP-LOOP-L-{i+1:02d}", "genuine_long_loop", phrase * 5, True))

    assert len(cases) == 100
    return cases


def main() -> None:
    cases = build_cases()
    fp = fn = tp = tn = 0
    rows = []
    for cid, cat, txt, exp in cases:
        got = bool(_has_repetition_loop(txt))
        if exp and got: tp += 1
        elif exp and not got: fn += 1
        elif not exp and got: fp += 1
        else: tn += 1
        rows.append({"id": cid, "category": cat, "expected_loop": exp, "detected_loop": got, "passed": got == exp})
    with OUT_FILE.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"REP_DETECTOR_100: {tp+tn}/100 ({tp+tn}%) | TP={tp} TN={tn} FP={fp} FN={fn} | FPR={fp/50*100:.1f}% FNR={fn/50*100:.1f}%")


if __name__ == "__main__":
    main()
