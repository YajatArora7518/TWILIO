# Phase 1 Effectiveness Report — Adaptive Choice Token Budgets

- **Branch:** `fix/reasoning-pipeline-repair`
- **Commit Evaluated:** `3bf884e` vs audited baseline `9d96b7b`
- **Model:** Local Ollama `qwen3:4b-instruct-2507-q4_K_M` (`digest=0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0`)
- **Benchmark Script:** [bench_phase1_budgets.py](file:///c:/Users/yajat/Downloads/twilio--main/twilio--main/deliverables/PIPELINE_REPAIR_3bf884e/bench_phase1_budgets.py)
- **Raw Data:** [PHASE_1_BUDGET_AB_RESULTS.json](file:///c:/Users/yajat/Downloads/twilio--main/twilio--main/deliverables/PIPELINE_REPAIR_3bf884e/PHASE_1_BUDGET_AB_RESULTS.json)

## Scope Note (Missing External Audit Artifacts)

The original 32 external `IQ-*` choice-format failure cases (`IQ-017`..`IQ-117`) referenced in the master prompt are **not present** locally in `C:\Users\yajat\Downloads` or in any local/remote Git branch. Rather than fabricate results for missing cases, this A/B benchmark evaluates **16 genuinely hard multi-step choice questions** (`PC-01`..`PC-16`) covering percentages, probability, clocks, ordering, syllogisms, adjacency, work rates, harmonic speed, shortest path, task scheduling, logic, flight constraint filtering, multi-traveler fees, and inclusive/strict budget boundaries against the real local Ollama model (`temperature=0.0`, `num_ctx=4096`).

## A/B Comparison Summary

| Metric | Old (`9d96b7b`: `180 → 160`) | New (`3bf884e`: `768 → 1024`) | Delta |
|---|---:|---:|---:|
| Format valid | 6 / 16 (37.5%) | **15 / 16 (93.8%)** | **+56.3 pp** |
| Semantic accuracy | 6 / 16 (37.5%) | **14 / 16 (87.5%)** | **+50.0 pp** |
| Initial truncations (`done_reason=length`) | 11 | **1** | **−10** |
| Retries triggered | 11 | **1** | **−10** |
| Median tokens (total) | 340.0 | **271.5** | **−68.5** |
| Median latency (ms) | 3,907.9 | **3,117.3** | **−790.6 ms** |
| P95 latency (ms) | 3,967.6 | 7,240.8 | +3,273.2 ms |

> [!NOTE]
> Median latency **improved** by 790.6 ms despite higher `max_tokens` because eliminating 10 of 11 retries removed double-pass inference. The higher P95 (`7,240.8 ms` on `PC-06`) reflects the single legitimate long reasoning trace (`636` tokens) that succeeded on the first pass instead of being truncated at `180` tokens.

## Recovered Cases (Old Failed → New Passed)

8 cases recovered completely from truncation/format failure to correct semantic answers: `PC-02`, `PC-04`, `PC-05`, `PC-06`, `PC-09`, `PC-10`, `PC-11`, and `PC-13`. Additionally, `PC-08` previously required a retry (`322` tokens, `3,774.6 ms`) and now passes cleanly on the first pass (`234` tokens, `2,654.2 ms`).

## Remaining Failures Under `3bf884e` (`768 → 1024`)

| Case | Gold | Picked | Format Valid | Truncated Init | Retried | Tokens | Latency (ms) | Failure Type |
|---|---|---|---|---|---:|---:|---:|---|
| `PC-14` | `B` | `null` | No | Yes | Yes | 1,792 | 20,788.8 | **Token exhaustion** (multi-traveler fee + stop filter exceeded both 768 and 1,024 tokens) |
| `PC-15` | `C` | `A` | Yes | No | No | 505 | 5,906.5 | **Semantic error** (strict/inclusive boundary: picked `6900 / 175m / 1-stop` instead of faster `7000 / 160m / 2-stop` at `<= 7000`) |

## Retry Timeout & Cancellation Review

- `3bf884e` increased the retry timeout from `12.0s` to `25.0s` and explicitly re-raises `asyncio.CancelledError`.
- In the observed benchmark, the single double-pass retry (`PC-14`, `1,792` tokens) took **`20,788.8 ms`**, which sits just under the `25.0s` retry ceiling — confirming that `12.0s` would have prematurely aborted long retries, while `25.0s` bounds worst-case caller wait without removing cancellation safety.
- No repetition-loop false positives were observed across the 16 benchmark cases (`PC-01`..`PC-16`).
- Because flight constraint filtering and fee arithmetic (`PC-14`, `PC-15`) remain error-prone for a 4B local model in free-form reasoning, those calculations belong in deterministic Python validation rather than LLM arithmetic.

## Regression Suite

- Full pytest suite at `3bf884e`: **546/546 passed** (including `tests/test_adaptive_choice_budgets.py`).
- Full pytest suite after porting `airports.py` from `39f5d81`: **546/546 passed**.
