# V8 Training Preflight Report (`0cbef87`)

- **Package:** [SKYLINE_V8_CORRECTIVE_PILOT.zip](file:///c:/Users/yajat/Downloads/twilio--main/twilio--main/deliverables/V8_CORRECTIVE_PILOT/SKYLINE_V8_CORRECTIVE_PILOT.zip) (`205,139` bytes)
- **Preflight Status:** **INFRASTRUCTURE `PASS` | DATASET DIVERSITY `NO-GO (NEEDS DE-INFLATION)`**
- **Local GPU Training:** **NOT RUN** (RTX 5050 thermal protection preserved).

## Checks Verified (CPU-Only)

| Check | Result |
|---|---|
| ZIP CRC integrity (`testzip()`) | **PASS** |
| SHA-256 manifest hashes | **ALL PASS** (`SHA256_ALL_OK=True`) |
| Forbidden files (`.env`, `blind_holdout`, `private`) | **0 found (PASS)** |
| Cross-split overlap (`dev`, `blind_1000`, `blind_200`) | **0 / 0 / 0 (PASS)** |
| `train_v8_corrective.py` AST syntax | **PASS** |
| `colab_v8_corrective_pilot.ipynb` structure | **PASS** (`4` cells) |
| Estimated token lengths (`v8_corrective_3000.jsonl`) | `min=148`, `p50=185`, `p95=359`, `max=497`, **`>2048: 0`** |
| Replay `tool_calls` empty-content turns | **`160` rows** (verify template masking in 1-step GPU diagnostic!) |
| Template inflation audit | **`NO-GO`**: `3,000` rows collapse to **`613`** unique prompts (`334` unique assistant replies) |

## External GPU Execution Steps (ONLY After De-inflating Corrective Pool)

1. Deduplicate or replace the `6` synthetic corrective categories to remove `(variant N)` inflation (`~113` unique corrective prompts + `500` unique replay rows as a clean minimal pilot).
2. Upload ZIP to Google Colab (T4/L4/A100) or Kaggle (T4/P100).
3. Run a **50-step `r=8` pilot** first (`pilot_config_r8.json`, `lr=1e-5`, assistant-only loss, eval at step `0`, `25`, `50`).
4. Run `r=16` ONLY if `r=8` shows insufficient learning without regression.
5. Export merged GGUF to a **separate Ollama tag** (`flight-assistant:v8-corr`) — never overwrite `qwen3:4b-instruct-2507-q4_K_M`.
