# Stage B Before vs After Report (Frozen 200-Question Audit)

Executed on the **exact frozen 200-question benchmark** (`INDEPENDENT_700_AUDIT/FROZEN_STAGE_AB_200.jsonl`) with **identical grading rules** and the deterministic reasoning shortcut bypassed in `ModelOnlyVoiceSession` (real local Ollama `qwen3:4b-instruct-2507-q4_K_M`, zero code edits to benchmark/grader).

## Summary Comparison

| Metric | Raw Ollama (Stage A) | Stage B Before (`3bbec32`) | Stage B After (`upgrade/intelligent-architecture`) | Delta (After vs Before) |
|---|---:|---:|---:|---:|
| Semantic accuracy | 171 / 200 (85.5%) | 169 / 200 (84.5%) | **180 / 200 (90.0%)** | **+11 (+5.5 pp)** |
| Format validity | 184 / 200 (92.0%) | 177 / 200 (88.5%) | **188 / 200 (94.0%)** | **+11 (+5.5 pp)** |
| Retries triggered | 0 | 35 | **32** | **−3** |
| Exceptions | 0 | 0 | **0** | 0 |
| Median latency (ms) | 1,641.8 | 1,115.8 | **1,093.9** | **−21.9 ms** |

## Paired Transition Matrix

| Transition | Before (`3bbec32` vs Raw) | After (`upgrade` vs Raw) | Delta |
|---|---:|---:|---:|
| `RC → PC` (stable success) | 147 | **156** | **+9** |
| `RC → PI` (pipeline regression) | 24 | **15** | **−9** |
| `RI → PC` (pipeline gain) | 22 | **24** | **+2** |
| `RI → PI` (shared gap) | 7 | **5** | **−2** |

## Direct Paired Comparison (After vs Before Stage B)

- **`old_fail → new_ok`:** **`13`**
- **`old_ok → new_fail`:** **`2`**
- **Net gain:** **`+11`** (Stage B now **outperforms Raw Ollama by `+4.5 pp`** even with deterministic routing disabled!)

## Remaining Open Note

- **`15` `RC → PI` cases remain** under the bypassed model-only path (mostly long multi-constraint flight questions). Because this benchmark has now been used for regression comparison, reserve a **fresh unseen benchmark** (such as `v8_en_only/blind_holdout_PRIVATE/` after external GPU pilot training) for final independent evaluation.
