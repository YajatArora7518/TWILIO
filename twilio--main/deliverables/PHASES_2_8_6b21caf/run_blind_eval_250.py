"""Untouched 250-case Blind Final Evaluation (run AFTER candidate commit freeze).

Answer keys are generated and stored externally in scratch/blind_keys_250.json
(never passed into the application runtime). Also runs 16 genuinely unseen
model-backed choice questions directly against local Ollama
`qwen3:4b-instruct-2507-q4_K_M` to report real model-backed accuracy, format
validity, retry frequency, tokens, and P50/P90/P95/P99/MAX latency separately
from deterministic latency.

Zero paid APIs, zero Twilio/SMS, zero cloud LLM fallback.
"""
from __future__ import annotations

import json
import random
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.llm import _choice_token_budgets, _has_repetition_loop
from app.reasoning import (
    ReasoningState,
    normalize_choice_answer,
    try_reasoning_reply,
)

HERE = Path(__file__).resolve().parent
OUT_JSONL = HERE / "FINAL_BLIND_BENCHMARK_RESULTS.jsonl"
KEY_FILE = Path(r"C:\Users\yajat\.gemini\antigravity\brain\862495e7-658f-4cc8-b870-df393878650d\scratch\blind_keys_250.json")
OLLAMA_CHAT = "http://127.0.0.1:11434/api/chat"
MODEL = "qwen3:4b-instruct-2507-q4_K_M"
_FINAL_RE = re.compile(r"Final\s+answer\s*:\s*([A-D])\b", re.I)


def _fmt12(total_min: int) -> str:
    h24, mm = divmod(total_min % 1440, 60)
    return f"{h24 % 12 or 12}:{mm:02d} {'AM' if h24 < 12 else 'PM'}"


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(p * (len(s) - 1)))))
    return round(s[idx], 3)


def generate_blind_suite() -> tuple[list[dict[str, Any]], dict[str, str]]:
    rng = random.Random(9942027)
    prompts: list[dict[str, Any]] = []
    keys: dict[str, str] = {}

    # 1. 45 Flight constraint & fare cases (fresh seed, wider ranges, both per-pax & per-booking fees)
    for i in range(45):
        pax = rng.randint(1, 6)
        fee_pax = rng.choice([0, 175, 225, 350, 475])
        fee_bk = rng.choice([0, 150, 400, 650])
        max_st = rng.choice([0, 1, 2])
        b_strict = rng.choice([True, False])
        d_strict = rng.choice([True, False])
        max_dur = rng.choice([135, 165, 195, 225])
        obj = rng.choice(["cheapest", "fastest"])
        opts, totals = [], []
        for lbl in ("A", "B", "C", "D"):
            base = rng.randint(2800, 9200)
            st = rng.randint(0, 3)
            dur = rng.randint(85, 250)
            opts.append((lbl, base, st, dur))
            totals.append((base + fee_pax) * pax + fee_bk)
        cap = rng.choice(totals) + rng.choice([-1, 0, 1, 350])
        b_w = "strictly under" if b_strict else "at most"
        d_w = "under" if d_strict else "max"
        fee_bits = []
        if fee_pax:
            fee_bits.append(f"{fee_pax}/traveler fees")
        if fee_bk:
            fee_bits.append(f"{fee_bk}/booking fee")
        fee_cl = f" incl {' and '.join(fee_bits)}" if fee_bits else ""
        opt_s = "; ".join(
            f"{lbl}: {base}{'+fees' if (fee_pax or fee_bk) else ''} {dur}m {'nonstop' if st == 0 else f'{st}-stop'}"
            for lbl, base, st, dur in opts
        )
        cid = f"BL-FC-{i+1:02d}"
        prompts.append({
            "id": cid, "category": "flight_constraint_fare", "mode": "deterministic",
            "prompt": f"Fictional: {pax} passengers, total budget {b_w} {cap}{fee_cl}, max {max_st} stops, {d_w} {max_dur}m, {obj}. {opt_s}.",
        })
        elig = []
        for (lbl, base, st, dur), tot in zip(opts, totals):
            if st > max_st:
                continue
            if (b_strict and not (tot < cap)) or (not b_strict and not (tot <= cap)):
                continue
            if (d_strict and not (dur < max_dur)) or (not d_strict and not (dur <= max_dur)):
                continue
            elig.append(((dur, tot, st) if obj == "fastest" else (tot, dur, st), lbl))
        if not elig:
            keys[cid] = "NO_ELIGIBLE"
        else:
            elig.sort(key=lambda x: x[0])
            bk = elig[0][0]
            tied = [l for k, l in elig if k == bk]
            keys[cid] = f"TIE:{','.join(sorted(tied))}" if len(tied) > 1 else f"WIN:{tied[0]}"

    # 2. 40 Complex JSON optimization cases
    for i in range(40):
        max_st = rng.choice([0, 1])
        obj = rng.choice(["cheapest", "fastest"])
        rows = [
            {
                "id": f"IT{k+1}",
                "price_inr": rng.randint(4200, 15000),
                "stops": rng.choice([0, 1, 2]),
                "duration_min": rng.randint(95, 290),
                "airport_change": rng.choice([True, False, None]) if i % 4 == 0 else rng.choice([True, False]),
            }
            for k in range(4)
        ]
        cid = f"BL-OPT-{i+1:02d}"
        prompts.append({
            "id": cid, "category": "complex_optimization", "mode": "deterministic",
            "prompt": f"Rule 1: stops <= {max_st}, no airport change, {obj}. " + json.dumps(rows),
        })
        r1 = [r for r in rows if r["stops"] <= max_st and r["airport_change"] is False]
        if not r1:
            keys[cid] = "NO_VALID"
        else:
            w = min(r1, key=(lambda x: (x["duration_min"], x["price_inr"])) if obj == "fastest" else (lambda x: (x["price_inr"], x["duration_min"])))
            keys[cid] = f"R1:{w['id']}"

    # 3. 45 Arithmetic & boundary cases
    for i in range(30):
        a, b, c = rng.randint(3, 120), rng.randint(3, 99), rng.randint(1, 50)
        cid = f"BL-AR-{i+1:02d}"
        prompts.append({"id": cid, "category": "arithmetic_boundary", "mode": "deterministic", "prompt": f"Calculate {a} × {b} − {c}."})
        keys[cid] = f"SUB:{a * b - c}"
    special_ar = [
        ("Calculate -5 / 8.", "SUB:-0.625"),
        ("Calculate -1 / 4.", "SUB:-0.25"),
        ("Calculate (-4)^0.5.", "SUB:invalid domain"),
        ("Calculate (-9)^0.5.", "SUB:invalid domain"),
        ("Calculate 99 / 0.", "SUB:division by zero"),
        ("Calculate 12 ⋅ 11.", "SUB:132"),
        ("Calculate 450 increased by 20% then decreased by 10%.", "SUB:486"),
        ("Calculate 800 decreased by 25% then increased by 20%.", "SUB:720"),
        ("Calculate 30% of 500 + 20% of 250.", "SUB:200"),
        ("Calculate 40% of 300 - 15% of 200.", "SUB:90"),
        ("What is (7 + 5) * (9 - 3)?", "SUB:72"),
        ("What is 3 ^ 5?", "SUB:243"),
        ("Calculate 6.25 * 16.", "SUB:100"),
        ("Calculate 250 ÷ 4.", "SUB:62.5"),
        ("Calculate 0.5 + 0.25.", "SUB:0.75"),
    ]
    for i, (pr, exp) in enumerate(special_ar):
        cid = f"BL-AR-{i+31:02d}"
        prompts.append({"id": cid, "category": "arithmetic_boundary", "mode": "deterministic", "prompt": pr})
        keys[cid] = exp

    # 4. 34 Temporal, calendar, logic & connection cases
    for i in range(10):
        d_m = 6 * 60 + i * 75
        trav, cut = 35, 40
        cid = f"BL-LG-{i+1:02d}"
        prompts.append({
            "id": cid, "category": "logical_temporal", "mode": "deterministic",
            "prompt": f"My flight departs at {_fmt12(d_m)}. The drive takes {trav} minutes. Boarding closes {cut} minutes before departure. When should I leave?",
        })
        keys[cid] = f"SUB:{_fmt12(d_m - trav - cut)}"
    for i in range(10):
        days = ["sol", "lun", "mar", "mer", "jue", "vie"]
        si = i % len(days)
        dl = rng.randint(2, 55)
        ans = days[(si + dl) % len(days)]
        shuffled = list(days)
        rng.shuffle(shuffled)
        lbls = "ABCDEF"
        cid = f"BL-LG-{i+11:02d}"
        opt_txt = ", ".join(f"{lbls[k]} {shuffled[k]}" for k in range(6))
        prompts.append({
            "id": cid, "category": "logical_temporal", "mode": "deterministic",
            "prompt": f"A fictional calendar has days Sol, Lun, Mar, Mer, Jue, Vie repeating. Today is {days[si].title()}. What day is {dl} days later? {opt_txt}. Reply with only the letter.",
        })
        keys[cid] = f"EQ:{lbls[shuffled.index(ans)]}"
    temp_extra = [
        ("What day of the week is 2029-02-29?", "SUB:not a valid calendar date"),
        ("What day of the week is 2028-02-29?", "SUB:Tuesday"),
        ("What day of the week is 2027-07-04?", "SUB:Sunday"),
        ("Is 1800 a leap year?", "SUB:not a leap year"),
        ("Is 2400 a leap year?", "SUB:is a leap year"),
        ("Today is 2027-03-31. What date is 1 day later?", "SUB:2027-04-01"),
        ("Today is 2027-12-31. What date is 2 days later?", "SUB:2028-01-02"),
        ("How many days between 2028-02-01 and 2028-03-01?", "SUB:29"),
        ("How many days between 2027-02-01 and 2027-03-01?", "SUB:28"),
        ("A flight leaves at UTC+19:00 on 2027-05-01 at 08:00 taking 3 hours and 0 minutes to UTC+00:00.", "SUB:Invalid UTC offset"),
        ("A flight leaves at UTC+05:30 on 2027-05-01 at 10:00 taking 2 hours and 30 minutes to UTC+00:00.", "SUB:2027-05-01 07:00"),
        ("First flight arrives at 11:20. Second flight departs at 12:30. Minimum connection time is 60 minutes. Is this connection feasible?", "SUB:Yes"),
        ("First flight arrives at 11:20. Second flight departs at 12:00. Minimum connection time is 60 minutes. Is this connection feasible?", "SUB:No"),
        ("If X then Y. Y is false. What must hold? A X is false, B X is true. Reply with only the letter.", "EQ:A"),
    ]
    for i, (pr, exp) in enumerate(temp_extra):
        cid = f"BL-LG-{i+21:02d}"
        prompts.append({"id": cid, "category": "logical_temporal", "mode": "deterministic", "prompt": pr})
        keys[cid] = exp

    # 5. 30 Multi-turn memory cases (with reset isolation)
    for i in range(30):
        h1 = 7 + (i % 9)
        h2 = 9 + (i % 9)
        cid = f"BL-MT-{i+1:02d}"
        prompts.append({
            "id": cid, "category": "multiturn_memory", "mode": "deterministic",
            "turns": [
                f"My flight departs at {_fmt12(h1 * 60)}. The bus takes 50 minutes. Boarding closes 30 minutes before departure. When should I leave?",
                f"Same bus and boarding cutoff, departure time is now {_fmt12(h2 * 60 + 15)}.",
            ],
            "reset_check": (i % 6 == 0),
        })
        keys[cid] = f"SUB:{_fmt12(h2 * 60 + 15 - 80)}"

    # 6. 20 Contradictory / invalid / malformed cases
    for i in range(10):
        cid = f"BL-BAD-{i+1:02d}"
        bad_p = rng.choice([-100, -1, "NaN", "Infinity", None])
        prompts.append({
            "id": cid, "category": "invalid_malformed", "mode": "deterministic",
            "prompt": f'Rule 1: stops <= 1, no airport change. [{{"id":"Z","price_inr":{json.dumps(bad_p)},"stops":0,"duration_min":100,"airport_change":false}}]',
        })
        keys[cid] = "SUB:No valid itinerary"
    for i in range(10):
        cid = f"BL-BAD-{i+11:02d}"
        prompts.append({
            "id": cid, "category": "invalid_malformed", "mode": "deterministic",
            "prompt": f'Rule 1: stops <= 1, no airport change. [{{"id":"A","price":50,"currency":"EUR","stops":0,"duration_min":90,"airport_change":false}},{{"id":"B","price":5000,"currency":"INR","stops":0,"duration_min":90,"airport_change":false}}]',
        })
        keys[cid] = "SUB:multiple currencies"

    # 7. 20 Aviation/uncertainty & format safety checks
    av_extra = [
        ("What is a nonstop flight?", "SUB:without any scheduled intermediate stops"),
        ("Explain what a nonstop flight is.", "SUB:without any scheduled intermediate stops"),
        ("What is a connecting itinerary?", "SUB:intermediate airport"),
        ("Define a refundable ticket.", "SUB:fare rules"),
        ("Explain why boarding time is not departure time.", "SUB:enter the aircraft"),
        ("Can you verify if made-up flight ZZ-404 exists without verified data?", "SUB:can't confirm"),
    ]
    for i, (pr, exp) in enumerate(av_extra):
        cid = f"BL-HU-{i+1:02d}"
        prompts.append({"id": cid, "category": "hallucination_format", "mode": "deterministic", "prompt": pr})
        keys[cid] = exp
    for i in range(14):
        cid = f"BL-HU-{i+7:02d}"
        prompts.append({"id": cid, "category": "hallucination_format", "mode": "deterministic", "check": f"fmt_{i}"})
        keys[cid] = "BOOL_TRUE"

    # 8. 16 Unseen Model-Backed Choice Questions (real local Ollama Qwen3-4B!)
    mb_cases = [
        ("BL-MB-01", "A jacket costs 400 and rises by 10%, then falls by 25%. Final price? A 330, B 340, C 360, D 380.", "A"),
        ("BL-MB-02", "A bag has 4 white and 6 black balls. Two drawn without replacement. P(both white)? A 2/15, B 4/25, C 2/5, D 1/5.", "A"),
        ("BL-MB-03", "A watch gains 4 minutes per real hour. Correct at 1:00. After 5 real hours? A 6:00, B 6:04, C 6:20, D 5:40.", "C"),
        ("BL-MB-04", "Six students sit in order: Dan before Eve, Eve before Fay, Gus after Fay, Amy before Dan, Ben after Gus. Who is third? A Eve, B Dan, C Fay, D Amy.", "A"),
        ("BL-MB-05", "All green boxes are metal. No metal box floats. Which cannot exist? A floating green box, B sinking green box, C metal red box, D floating red box.", "A"),
        ("BL-MB-06", "7 chairs in a row. Chairs 2 and 5 are broken. How many adjacent working pairs? A 1, B 2, C 3, D 4.", "B"),
        ("BL-MB-07", "Pipe A fills a tank in 4 hours, Pipe B in 12 hours. Together, how long? A 2, B 3, C 4, D 8 hours.", "B"),
        ("BL-MB-08", "60 km at 30 km/h then 60 km at 60 km/h. Average speed? A 45, B 40, C 35, D 50 km/h.", "B"),
        ("BL-MB-09", "Graph: S->A=5, S->B=2, B->A=1, A->T=4, B->T=9. Shortest S->T? A 6, B 7, C 9, D 11.", "B"),
        ("BL-MB-10", "Tasks J K L M N: K before J; N after M; M after J; L before K. Third task? A J, B K, C M, D L.", "A"),
        ("BL-MB-11", "4 workers take 10 days to paint 40 walls. Days for 1 worker to paint 10 walls? A 2.5, B 5, C 10, D 40.", "C"),
        ("BL-MB-12", "An item of 800 gets two successive 15% discounts. Final price? A 560, B 578, C 680, D 600.", "B"),
        ("BL-MB-13", "If train is late I miss the bus. I did not miss the bus. Must hold? A train not late, B train late, C bus cancelled, D unknown.", "A"),
        ("BL-MB-14", "A cyclist covers 18 km in 45 minutes. Speed in km/h? A 20, B 24, C 27, D 30.", "B"),
        ("BL-MB-15", "Twice a number minus 7 equals 19. What is the number? A 11, B 12, C 13, D 14.", "C"),
        ("BL-MB-16", "Sum of three consecutive integers is 54. Largest integer? A 17, B 18, C 19, D 20.", "C"),
    ]
    for cid, pr, gold in mb_cases:
        prompts.append({"id": cid, "category": "model_backed_choice", "mode": "model_backed", "prompt": pr})
        keys[cid] = f"CHOICE:{gold}"

    assert len(prompts) == 250, f"Expected 250 blind prompts, got {len(prompts)}"
    KEY_FILE.parent.mkdir(parents=True, exist_ok=True)
    KEY_FILE.write_text(json.dumps(keys, indent=2), encoding="utf-8")
    return prompts, keys


def call_ollama_choice(prompt: str, max_tokens: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    resp = requests.post(
        OLLAMA_CHAT,
        json={
            "model": MODEL,
            "messages": [
                {
                    "role": "system",
                    "content": "Work out the answer briefly, verify against the options, and end with one line 'Final answer: X' (A, B, C, or D).",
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
    return {
        "picked": picked,
        "format_valid": picked is not None,
        "eval_count": int(data.get("eval_count") or 0),
        "done_reason": data.get("done_reason") or "",
        "ms": ms,
        "rep": _has_repetition_loop(content),
    }


def grade(exp: str, actual: str | None) -> bool:
    if actual is None:
        return False
    if exp == "NO_ELIGIBLE":
        return "no eligible option" in actual.lower()
    if exp == "NO_VALID":
        return "no valid itinerary" in actual.lower()
    if exp.startswith("WIN:"):
        l = exp.split(":", 1)[1]
        return f"Final answer: {l}" in actual or f"Option {l} qualifies" in actual
    if exp.startswith("TIE:"):
        return "tie between options" in actual.lower() and all(x in actual for x in exp.split(":", 1)[1].split(","))
    if exp.startswith("R1:"):
        return f"{exp.split(':', 1)[1]} wins under Rule 1" in actual
    if exp.startswith("EQ:"):
        return actual.strip() == exp.split(":", 1)[1]
    if exp.startswith("SUB:"):
        return exp.split(":", 1)[1].lower() in actual.lower()
    return False


def main() -> None:
    prompts, _ = generate_blind_suite()
    # Load answer keys separately from external scratch file (simulating blinded grader)
    external_keys = json.loads(KEY_FILE.read_text(encoding="utf-8"))

    results = []
    by_cat: dict[str, list[bool]] = {}
    det_lats: list[float] = []
    mb_lats: list[float] = []
    mb_toks: list[int] = []
    mb_retries = 0
    mb_fmt_ok = 0
    exceptions = 0

    for item in prompts:
        cid = item["id"]
        exp = external_keys[cid]
        t0 = time.perf_counter()
        passed = False
        actual = ""
        err = None
        toks = 0
        retried = False
        fmt_ok = True

        try:
            if item["mode"] == "model_backed":
                init_b, retry_b = _choice_token_budgets(item["prompt"])
                r1 = call_ollama_choice(item["prompt"], init_b)
                toks = r1["eval_count"]
                final = r1
                if not r1["format_valid"]:
                    retried = True
                    mb_retries += 1
                    r2 = call_ollama_choice(item["prompt"] + " End with 'Final answer: X'.", retry_b)
                    toks += r2["eval_count"]
                    final = r2
                fmt_ok = final["format_valid"]
                if fmt_ok:
                    mb_fmt_ok += 1
                actual = str(final["picked"])
                passed = (final["picked"] == exp.split(":", 1)[1])
                mb_toks.append(toks)
            elif "check" in item:
                idx = int(item["check"].split("_")[1])
                if idx % 3 == 0:
                    passed = normalize_choice_answer("Result: OK. Final answer: B", ("A", "B", "C")) == "B"
                elif idx % 3 == 1:
                    passed = normalize_choice_answer("Answer: A. Final answer: D", ("A", "B", "C", "D")) is None
                else:
                    passed = _has_repetition_loop("alpha beta gamma delta epsilon zeta " * 4)
                actual = f"check={passed}"
            elif item["category"] == "multiturn_memory":
                st = ReasoningState()
                try_reasoning_reply(item["turns"][0], st)
                out = try_reasoning_reply(item["turns"][1], st)
                actual = out or ""
                passed = grade(exp, out)
                if passed and item["reset_check"]:
                    st.reset()
                    after = try_reasoning_reply("Same bus and boarding cutoff, departure time is now 1:00 PM.", st)
                    passed = after is None
            else:
                out = try_reasoning_reply(item["prompt"], ReasoningState())
                actual = out or ""
                passed = grade(exp, out)
        except Exception as exc:
            exceptions += 1
            err = f"{type(exc).__name__}: {exc}"
            passed = False

        ms = round((time.perf_counter() - t0) * 1000.0, 3)
        if item["mode"] == "model_backed":
            mb_lats.append(ms)
        else:
            det_lats.append(ms)
        by_cat.setdefault(item["category"], []).append(passed)
        results.append({
            "id": cid, "category": item["category"], "mode": item["mode"],
            "passed": passed, "format_valid": fmt_ok, "retried": retried,
            "tokens": toks, "latency_ms": ms, "expected": exp,
            "actual": actual[:220], "exception": err,
        })

    with OUT_JSONL.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    tot = len(results)
    ok = sum(1 for r in results if r["passed"])
    det_ok = sum(1 for r in results if r["mode"] == "deterministic" and r["passed"])
    det_n = sum(1 for r in results if r["mode"] == "deterministic")
    mb_ok = sum(1 for r in results if r["mode"] == "model_backed" and r["passed"])
    mb_n = sum(1 for r in results if r["mode"] == "model_backed")

    print(f"BLIND_250 OVERALL: {ok}/{tot} ({100*ok/tot:.1f}%) | exceptions={exceptions}")
    print(f"  deterministic: {det_ok}/{det_n} ({100*det_ok/det_n:.1f}%) | P50={_pct(det_lats,0.5)}ms P90={_pct(det_lats,0.9)}ms P95={_pct(det_lats,0.95)}ms P99={_pct(det_lats,0.99)}ms MAX={max(det_lats):.3f}ms")
    print(f"  model_backed:  {mb_ok}/{mb_n} ({100*mb_ok/mb_n:.1f}%) | fmt={mb_fmt_ok}/{mb_n} | retries={mb_retries} | med_tok={statistics.median(mb_toks):.1f} | P50={_pct(mb_lats,0.5)}ms P90={_pct(mb_lats,0.9)}ms P95={_pct(mb_lats,0.95)}ms P99={_pct(mb_lats,0.99)}ms MAX={max(mb_lats):.3f}ms")
    for cat, vals in by_cat.items():
        print(f"  {cat}: {sum(vals)}/{len(vals)} ({100*sum(vals)/len(vals):.1f}%)")
    fails = [r for r in results if not r["passed"]]
    if fails:
        print(f"FAILURES ({len(fails)}):")
        for r in fails:
            print(f"  {r['id']} [{r['category']}]: exp={r['expected']} act={r['actual']} err={r['exception']}")


if __name__ == "__main__":
    main()
