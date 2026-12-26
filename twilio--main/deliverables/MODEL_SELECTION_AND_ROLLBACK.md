# Model Selection & Rollback Procedure

**Date:** 2026-12-26  
**Branch:** `repair/master-200-eval`  
**Frozen Pre-Repair Tag:** `freeze-pre-twilio-4d8a718` (commit `4d8a718`)  
**Protected Production Branch:** `main` (`fe2a1ca`)

## Selected Runtime Model (Winner)

- **Model:** **`qwen3:4b-instruct-2507-q4_K_M`** (Original Base Qwen3 4B Instruct, Q4_K_M GGUF)
- **Ollama Manifest Digest:** `0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0`
- **Model Blob SHA-256:** `85e4a5b7b8ef0e48af0e8658f5aaab9c2324c76c1641493f4d1e25fce54b18b9` (`2,497,280,480` bytes)
- **Runtime Configuration:** `AI_PROVIDER_MODE=local`, `OLLAMA_NUM_CTX=4096`, `OLLAMA_KEEP_ALIVE=5m`, **`100% GPU` (`3.2 GB` VRAM)** on RTX 5050 Laptop GPU
- **Cloud Fallback:** **DISABLED** (`gemini_active: false`)
- **Measured GPU Throughput:** **`92.3 tok/s`** decode median (`517.1 ms` native median, `0` think-tag leaks)

### Why Base Qwen3 4B Instruct Was Selected
1. **Verified Local Artifacts & Reproducibility:** Only Base Qwen3 4B (`qwen3:4b-instruct-2507-q4_K_M`) is compiled to Ollama GGUF and ready for 100% GPU runtime. V4 Step 90 exists only as a LoRA `.safetensors` adapter (`82106d7d...`) with historical regressions (`HOLD`). V7 Step 15 & Step 30 trained weights are **not present locally** (only the Colab package exists in `Downloads`, and external notes confirm V7 Step 30 failed its promotion gate).
2. **Application Guards Own Deterministic Logic:** Separating conversational AI from Python validation (`airports.py` country ambiguity incl. `USA`, `guards.py` date/budget/compound checks, `llm.py` promise-to-search retry, `llm_router.py` voice currency normalization & `CANCEL`/reset history fencing) resolves model weaknesses without risking LoRA forgetting.
3. **End-to-End Reliability:** See `TWILIO_200_Case_Results.json` and `TWILIO_Performance_Benchmark.json`.

## Preserved Training Artifacts (Untouched — No V8 Started)
- `model-training/exports/qwen3_flight_assistant_v4_en_backups-20261226T044124Z-1-001.zip` (contains V4 Step 90: `adapter_model.safetensors`, `SHA-256: 82106d7de2e9905c374274b5db68752e092c65d378a4003ae122624bb0683247`, `adapter_config.json`, `SHA-256: 1dd70e3aff24fba8720e3bb8c3360735915133b54e6fa8b9d60c90dccab605d1`)
- `model-training/exports/V5_EN_COMPLETE_BACKUP.zip`, `qwen3_flight_assistant_v5_en_external_gpu.zip`
- `model-training/exports/qwen3_flight_assistant_v6_en_external_gpu.zip`
- `C:\Users\yajat\Downloads\qwen3_flight_assistant_v7_en_colab.zip` (prepared package; not trained locally)

## Rollback Commands

```powershell
# 1. Roll back code to frozen pre-repair tag (4d8a718)
git fetch origin --tags
git checkout -b rollback/pre-twilio-4d8a718 freeze-pre-twilio-4d8a718

# 2. Restore baseline model in env & verify Ollama tag
$env:AI_PROVIDER_MODE = "local"
$env:LOCAL_LLM_MODEL = "qwen3:4b-instruct-2507-q4_K_M"
ollama list

# 3. Verify baseline tests (0 API credits)
cd twilio--main
..\.venv\Scripts\python.exe -m pytest -q tests/
```
