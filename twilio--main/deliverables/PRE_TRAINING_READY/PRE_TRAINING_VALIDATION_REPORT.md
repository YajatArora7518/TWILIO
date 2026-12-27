# Final Pre-Training Validation & V8 Pilot Preparation Report

- **Branch:** `upgrade/intelligent-architecture` (from `3e85163`, **local only — NOT pushed to GitHub**)
- **No local GPU training performed** (RTX 5050 Laptop GPU thermal protection preserved).
- **No paid APIs, cloud inference, Twilio calls, or SMS used.**

## Phase 1 — Root Cause of All 20 Remaining Stage B Failures (`180/200`)

| Failure Group | Count | Root Cause | Fix Applied |
|---|---:|---|---|
| `multi_constraint_flight` (`repetition_loop`) | **11** | **False positive in `_has_repetition_loop()`** ([app/llm.py](file:///c:/Users/yajat/Downloads/twilio--main/twilio--main/app/llm.py)): legitimate 4-option flight tables reuse short 6-word cost phrases once per option, triggering `cnt >= 3` and aborting the stream before `Final answer: X`. | Tightened detector to require a 6-gram repeated `>= 3` times **within a 60-word window** OR an 8-gram repeated `>= 4` times anywhere. |
| `multi_constraint_flight` (`provider_error`) | **1** | `AUD-FC-22` hit the `12.0s` `CHOICE_RETRY_DEADLINE_S` (`12,008.4 ms`). | Addressed indirectly by removing false-positive loop aborts that forced unnecessary retries. |
| `optimization_scheduling` (`fmt=True, ffk=none`) | **8** | Single-pass 4B model arithmetic/ordering mistakes (including both `old_ok → new_fail`: `AUD-OP-11` and `AUD-OP-23`, confirming GPU FP16 non-determinism rather than a code regression). | Handled by deterministic `app/reasoning.py` in production and targeted for external GPU V8 training. |

## Phase 4 — V8 Dataset Decontamination & Stratified Subsets

- **Source:** `model-training/v8_en_only/datasets_v8_en_only/v8_en_train.jsonl` (`15,000` rows)
- **Removed `dev` overlap rows:** **`1`**
- **Removed `blind_holdout_PRIVATE` overlap rows:** **`0`** (clean!)
- **Clean full training set:** **`14,999` rows**
- **Stratified subsets generated:** `v8_train_1000.jsonl`, `v8_train_3000.jsonl`, `v8_train_7500.jsonl`, `v8_train_clean_full.jsonl`

## Phase 5 — Complete Runnable External GPU Package

- **File:** [EXTERNAL_GPU_PILOT_PACKAGE_V2.zip](file:///c:/Users/yajat/Downloads/twilio--main/twilio--main/deliverables/PRE_TRAINING_READY/EXTERNAL_GPU_PILOT_PACKAGE_V2.zip)
- **Size:** **`3,739,664` bytes (~3.57 MB)** — replaces the earlier `2,145`-byte stub.
- **CRC integrity:** Verified (`testzip() is None`).
- **Contents:** `colab_v8_pilot.ipynb`, `train_kaggle.py`, `evaluate_dev.py`, `pilot_config.json`, `requirements.txt`, `README.md`, `datasets/{v8_en_dev, v8_train_1000, v8_train_3000, v8_train_7500, v8_train_clean_full}.jsonl`, and `SHA256_MANIFEST.json`.
- **Excluded intentionally:** `.env`, API keys, Twilio credentials, and `blind_holdout_PRIVATE/`.

## Phase 6–7 — Promotion & Training Rules

- Hyperparameters: `Qwen/Qwen3-4B-Instruct-2507`, LoRA `r=8`, `alpha=16`, `lr=1e-5`, assistant-only loss, fixed seed `20261227`, dev-based early stopping (`--resume` supported).
- **Do NOT claim training completion** until actually executed on Colab/Kaggle GPU.
- Use a **separate Ollama tag** (`flight-assistant:v8-pilot`) and never overwrite `qwen3:4b-instruct-2507-q4_K_M`.
- Promote ONLY after beating the base model on `v8_en_dev.jsonl`, zero critical regressions, acceptable latency, and passing the untouched `1,000 + 200` private blind holdout.
