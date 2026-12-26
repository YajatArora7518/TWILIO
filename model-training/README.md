# Custom Qwen3 Flight Assistant — Isolated QLoRA Training Workspace

This workspace is completely isolated from the frozen **Local Flight Assistant v1.0** application at `..\twilio--main`.

- **Original inference model (untouched):** Ollama `qwen3:4b-instruct-2507-q4_K_M`
- **Original HF base model:** `Qwen/Qwen3-4B-Instruct-2507` (`apache-2.0`, `Qwen3ForCausalLM`, `7.51 GiB`)
- **Pre-quantized 4-bit training base:** `unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit` (`3.32 GiB`, NF4 + double quant + bf16 compute)
- **Target hardware:** Lenovo LOQ / Ryzen 7 250 / RTX 5050 Laptop GPU (`8 GB VRAM`) / `16 GB RAM` / Windows 11
- **Python environment:** `.\.venv` (Python `3.12.16` via `uv`, completely separate from `..\.venv`)

## Structure

- `configs/` — QLoRA hyperparameters (`qlora_pilot.yaml`)
- `datasets/` — `raw/`, `processed/`, `train/` (80%), `validation/` (10%), `test/` (10%) grouped by `family_id`
- `scripts/` — `build_dataset.py`, `baseline_eval.py`, `verify_cuda.py`, `train_qlora.py`
- `checkpoints/` — recoverable LoRA adapter checkpoints
- `adapters/` — saved pilot/full LoRA adapters
- `exports/` — merged/GGUF exports (after Checkpoint C approval)
- `benchmarks/` — baseline vs fine-tuned evaluation JSONs
- `reports/` — pilot/full training telemetry reports
- `logs/` — run logs
