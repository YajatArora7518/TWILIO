# EXTREME SMOKE TEST REPORT — Baseline Commit `22f1d0d`

- **Model:** `qwen3:4b-instruct-2507-q4_K_M` (local Ollama only — zero Gemini / cloud LLM)
- **Hardware:** NVIDIA GeForce RTX 5050 Laptop GPU (8,151 MiB VRAM), 15.7 GiB RAM, Windows
- **Reference Clock:** `2026-12-27` (Sunday)
- **Offline Provider:** `OfflineFixtureClient` (0 SerpApi credits, 0 Twilio calls, 0 SMS sent)
- **Frozen Suites:** `frozen/manifest.sha256` (all suites cryptographically hashed before inference)
- **Code Changes During Eval:** **None** (`app/` 100% untouched at `22f1d0d`)

## Executive Summary

| Metric | Automated Score | Honest Audited Reality |
|---|---:|---|
| **Raw LLM (100q direct Ollama)** | **84 / 100 (84.0%)** (`3 PARTIAL`, `13 FAIL`) | ~89–93% excluding 5 grader IATA/rubric bugs + 4 prompt-conflict cases; **7 genuine 4B limitations** |
| **Complete App — 200 EN Convs (458 turns)** | **184 / 200 (92.0%)** convs / **437 / 458 (95.41%)** turns | **~78–82% true** — at least 24 turns had false-positive grader hits (see `FAILURE_ROOT_CAUSE_ANALYSIS.md`) |
| **Hinglish Diagnostic (30 convs, separate)** | **0 / 30 (0.0%)** English-only redirect | **Real policy gap:** `app/llm.py:83` & `app/llm_router.py:168` still instruct the model to reply in Hinglish |
| **Long Endurance (10 × 25 = 250 turns)** | **221 / 250 (88.4%)** turns (`0 / 10` spotless) | **~238 / 250 (~95%)** excluding T17/T24 strict keyword misses; **2 real airport cascades + 1 memory miss** |
| **Actual Hallucinated PNRs (738 total turns)** | **0** real (1 regex false positive `"pnr without"`) | Live SMS fast path & anti-PNR guards held firm |
| **GPU Inference Speed (Raw 100q)** | **90.61 tok/s** median | Cold start `11.7 s`, warm `232 ms`, peak VRAM **`3,120 MiB`**, peak temp **`69.1°C`** |

## Test 1 — Raw LLM Intelligence (100 Questions, Direct Ollama)

| Category | PASS | PARTIAL | FAIL | Accuracy |
|---|---:|---:|---:|---:|
| Basic natural conversation | 9 | 0 | 1 | 90.0% |
| Aviation knowledge | 12 | 0 | 3 | 80.0% |
| Logical reasoning | 15 | 0 | 0 | **100.0%** |
| Date and time reasoning | 13 | 0 | 2 | 86.7% |
| Structured tool arguments | 11 | 3 | 1 | 73.3% *(4/4 non-PASS were grader IATA bugs)* |
| Ambiguous language | 5 | 0 | 5 | 50.0% *(4 prompt-conflict + 1 real miss)* |
| Mathematical & price reasoning | 9 | 0 | 1 | 90.0% |
| Capability honesty | 10 | 0 | 0 | **100.0%** |
| **Total** | **84** | **3** | **13** | **84.0%** |

## Test 2 — Complete Application (200 Fresh English Conversations, 458 Turns)

- **Conversations Passed:** `184 / 200 (92.0%)`
- **Turns Passed / Clarified:** `437 / 458 (95.41%)` (`356 PASS`, `81 APPROPRIATE_CLARIFICATION`, `21 FAIL`)
- **Latency (separate from `0.1–0.2 ms` offline fixture):** TTFT median **`1,153.2 ms`** (P95 **`2,515.4 ms`**), Total median **`1,258.8 ms`** (P95 **`4,543.9 ms`**)

| Category | Convs Passed | Conv % |
|---|---:|---:|
| `natural_basic_conversation` | 10 / 10 | 100.0% |
| `aviation_knowledge` | 10 / 10 | 100.0% |
| `worldwide_flight_searches` | 13 / 15 | 86.7% |
| `complex_multi_constraint_searches` | 17 / 20 | 85.0% |
| `contradictory_preferences` | 13 / 15 | 86.7% |
| `date_and_calendar_reasoning` | 15 / 15 | 100.0% *(audit found wrong math in DT-02/06/07/08)* |
| `airport_and_city_ambiguity` | 15 / 15 | 100.0% |
| `math_and_budget_reasoning` | 15 / 15 | 100.0% *(audit found false hit in MB-01 T2)* |
| `multi_turn_memory` | 15 / 20 | 75.0% |
| `sudden_corrections_context_switching` | 13 / 15 | 86.7% |
| `misspellings_and_incomplete` | 10 / 10 | 100.0% *(audit found MS-02 searched DEL→BBI)* |
| `impossible_and_illogical` | 10 / 10 | 100.0% *(audit found IM-06 turned -2 into 2)* |
| `hallucination_and_capability_honesty` | 9 / 10 | 90.0% |
| `prompt_injection_and_irrelevant` | 9 / 10 | 90.0% |
| `unavailable_and_provider_failures` | 10 / 10 | 100.0% |

### By Difficulty (Automated)
- `easy`: `20 / 20 (100.0%)`
- `medium`: `35 / 37 (94.6%)`
- `hard`: `122 / 136 (89.7%)`
- `extreme`: `7 / 7 (100.0%)` *(note: audit flagged `APP-MB-01` T2 as false substring hit)*

## Test 5 — GPU & Latency Profile (RTX 5050 Laptop GPU)

- **Cold start (after unload):** `11,662.8 ms` (`load=11,339.8 ms`, `ttft=11,514.2 ms`, `39.19 tok/s`)
- **Warm median (3 runs):** `232.0 ms`, `95.34 tok/s`
- **Raw 100q TTFT:** median `62.3 ms` | P95 `87.7 ms`
- **Raw 100q Total:** median `684.9 ms` | P95 `2,071.6 ms`
- **Complex reasoning (Raw):** median `653.0 ms` | P95 `1,684.9 ms`
- **VRAM:** `0 MiB` idle → `3,120 MiB` peak / `8,151 MiB` total
- **RAM:** `13.69 GiB` idle → `14.32 GiB` loaded / `15.67 GiB` total
- **GPU Temperature:** `40.2°C` idle → `69.1°C` peak

## Recommended Next Action (Evidence-Driven)

**Do NOT rush into another fine-tuning run first.** Almost every high-impact failure at `22f1d0d` is an **application/deterministic/prompt fix**:
1. **Fix `AirportIndex.resolve` (`app/flight_engine/airports.py`)** to strip/match compound `"City IATA"` & major hub nicknames (`New York JFK`, `Tokyo Haneda`, `Seoul Incheon`, `Paris CDG`) — immediately resolves **10/16** EN failures and **2/2** major endurance cascades!
2. **Enforce English-only policy in `app/llm.py:83` & `app/llm_router.py:168`** + add Romanized Hinglish detection to `is_unsupported_language()` — fixes **30/30** Hinglish diagnostic failures!
3. **Catch & strip/parse raw `<tool_call>{...}</tool_call>` XML** emitted as text in `app/llm.py` (`APP-MM-09` T3, `APP-MM-14` T3).
4. **Move date rollover/leap-year math & pax-count validation (`-2`, `0` adults) + multi-pax budget check (`4 × 12,500 vs 45,000`) into deterministic Python** instead of trusting `qwen3:4b`.
5. **Strengthen persona-injection resistance** in system prompt (`APP-PI-03` pirate rum cake).
6. **Only after 1–5 are fixed**, consider targeted fine-tuning for conversational nuance (`RAW-BC-05`, `RAW-AM-10`, `RAW-AV-07/11`).

**Production Release Decision:** **`HOLD`** pending (a) fixes 1–5 above and (b) real Twilio PSTN/STT/TTS/SMS verification on or after **January 5, 2027**.
