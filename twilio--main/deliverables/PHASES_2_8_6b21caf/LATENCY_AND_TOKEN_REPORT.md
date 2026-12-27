# Latency and Token Report (`3bbec32`)

All latencies measure actual meaningful responses (no filler messages counted). Deterministic and model-backed measurements are reported separately.

## Blind Final Evaluation (`250` cases, frozen `3bbec32`)

| Mode | Count | P50 (ms) | P90 (ms) | P95 (ms) | P99 (ms) | MAX (ms) | Median Tokens | Retries |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Deterministic (`app.reasoning`) | 234 | **0.219** | **0.443** | **0.601** | **8.500** | **14.287** | 0 | 0 |
| Model-backed (`qwen3:4b-instruct-2507-q4_K_M`) | 16 | **2,109.2** | **3,524.1** | **3,524.1** | **11,906.2** | **11,906.2** | **178.5** | **0** |

## Before vs After Comparison (Model-Backed & Rerouted Flight Constraints)

| Metric | Old (`9d96b7b`: `180 → 160`) | Phase 1 (`3bf884e`: `768 → 1024`) | Final Blind (`3bbec32`: adaptive + det routing) |
|---|---:|---:|---:|
| Model-backed median latency | 3,907.9 ms | 3,117.3 ms | **2,109.2 ms** (−46.0% vs `9d96b7b`) |
| Model-backed P95 latency | 3,967.6 ms | 7,240.8 ms | **3,524.1 ms** (−51.3% vs `3bf884e`) |
| Worst observed latency | 3,989.1 ms (truncated) | 20,788.8 ms (`PC-14`) | **11,906.2 ms** (valid answer; `PC-14` now **< 1 ms**) |
| Model-backed median tokens | 340.0 | 271.5 | **178.5** |
| Retry rate | 11/16 (68.8%) | 1/16 (6.3%) | **0/16 (0.0%)** |

## Runtime Safeguards Added

- Early in-stream repetition abort every 12 streamed chunks starting at 24 chunks (`app/llm.py`).
- Elapsed-time-aware bounded retry deadline: `CHOICE_RETRY_DEADLINE_S` (default `12.0s`, remaining budget clamped to `[2.0s, 15.0s]`).
- `asyncio.CancelledError` remains explicitly re-raised.
