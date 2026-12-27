# Final Stage B Rerun Report (`06bc095`)

Executed on the **exact frozen 200-question benchmark** (`INDEPENDENT_700_AUDIT/FROZEN_STAGE_AB_200.jsonl`) with identical grading rules and deterministic reasoning bypassed (`ModelOnlyVoiceSession`, local Ollama `qwen3:4b-instruct-2507-q4_K_M`, zero code edits during evaluation).

## Measured Progression (Same Frozen 200 Questions)

| Run | Semantic Accuracy | Format Validity | Retries | `RC → PI` | `RI → PC` | Median Latency | MAX Latency | Exceptions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw Ollama (Stage A) | 171/200 (85.5%) | 184/200 (92.0%) | 0 | — | — | 1,641.8 ms | — | 0 |
| Stage B @ `3bbec32` | 169/200 (84.5%) | 177/200 (88.5%) | 35 | 24 | 22 | 1,115.8 ms | — | 0 |
| Stage B @ `3e85163` | 180/200 (90.0%) | 188/200 (94.0%) | 32 | 15 | 24 | 1,093.9 ms | 12,008.4 ms | 0 |
| **Stage B @ `06bc095`** | **190/200 (95.0%)** | **198/200 (99.0%)** | **29** | **9** | **28** | **1,103.7 ms** | **10,133.2 ms** | **0** |

## Latency Percentiles (`06bc095`)

- **P50:** `1,103.7 ms`
- **P95:** `8,646.7 ms`
- **P99:** `9,814.1 ms`
- **MAX:** `10,133.2 ms` (zero timeouts!)

## Paired Transition vs Previous Stage B (`3e85163`)

- **Recovered repetition-loop failures:** **`10 / 11`**
- **New regressions (`old_ok → new_fail`):** **`3`** (`AUD-FC-15` genuine/edge repetition loop, `AUD-FC-24` valid-format model arithmetic error, `AUD-OP-06` valid-format model ordering error)
- **Net gain over `3e85163`:** **`+10` (+5.0 pp)**
- **Net gain over `3bbec32`:** **`+21` (+10.5 pp)**
- **Net gain over Raw Ollama (`85.5%`):** **`+19` (+9.5 pp)**
