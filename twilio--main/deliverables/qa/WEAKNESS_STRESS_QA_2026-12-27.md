# Weakness stress QA — 2026-12-27

Base: fix/reasoning-validation, 7a5f7fda32a20eab647d03f31f5889b87962c69f. English-only, exact local Qwen3 4B Q4_K_M weights, CPU only, offline inventory and simulated transport faults.

| Round | Completed | Strict | Content-reviewed | Model-backed strict |
|---|---:|---:|---:|---:|
| 1 | 100 | 75 | 92 | 15/40 |
| 2 | 100 | 93 | 89 | 28/35 |
| 3 | 73 | 72 | 72 | 24/25 |
| 4 | 100 | 100 | 100 | no inference |
| 5 | 100 | 100 | 100 | no inference |

473 completed; 27 unscored in R3 when the old slow search path was superseded. R5 includes 30 fresh local TCP WebSocket fixture searches, 30 exact calculations, 20 deductions, 10 concise domain answers and 10 cancellation scenarios. Final regression 543 passed. No model training, external flight searches, real phone calls or SMS. Do not equate deterministic app coverage with general raw-model accuracy. Unseen open-ended reasoning, voice factual accuracy and production telephony still need verification. Final R3 general science failure remains open.

Repairs: bounded exponent arithmetic; explicit choice/word-limit handling with buffered draft and bounded retry; truth-table and repeating calendar solver; structured hypothetical flight-choice validation; concise verified aviation definitions; explicit initial IATA/date fast routing only when every constraint is recognized. All 500 planned fingerprints registered, with executed status.

Reproduce a known bank with --reproduce-known, or supply new independent 100–250-case JSON with --cases-file to scripts/eval_weakness_stress.py. A known bank is regression evidence, never a new blind score.
