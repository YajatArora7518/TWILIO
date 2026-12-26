# Qwen3-4B Flight Assistant — External GPU QLoRA Package (Checkpoint C3)

Portable, sanitized training package for **Google Colab (T4 16GB / L4 / A100)** or **Kaggle (T4/P100 16GB)**.

- **Base model:** `Qwen/Qwen3-4B-Instruct-2507` (`apache-2.0`, loaded via pre-quantized NF4 `unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit`, `3.32 GiB`, identical `Qwen3ForCausalLM` arch)
- **Dataset v2:** `808` train / `142` val (`950` total validated, `66.1%` tool / `33.9%` non-tool user-decision turns, `0` examples >3072 tokens, `0` unspoken currency labels)
- **Independent holdout:** `123` completely unseen examples (`holdout_fresh.jsonl`, untouched until final evaluation!)
- **Training cap:** **1 epoch** (`101` optimizer steps), clean LoRA init (`r=8`, `alpha=16`, `dropout=0.05`, `lr=4e-5`), lossless assistant-only loss (`lm_head` + CE only on `labels != -100`)
- **Selection rule:** Best checkpoint chosen by **composite reliability & zero-safety-regression gate** (`no_tool_precision`, `hallucination_safety`, `expired_token_explain`, `invalid_json_args`), **NOT** validation loss alone!
- **Privacy:** Zero `.env` files, zero API keys, zero real phone numbers, zero booking records, zero Gemini/SerpApi calls.

## Contents

```text
qwen3_flight_assistant_c3_pkg/
├── train_qwen3_flight_assistant_c3.ipynb   # Self-contained Colab/Kaggle notebook
├── configs/qlora_c3_external.yaml          # Exact 1-epoch clean LoRA config
├── scripts/portable_train_eval.py          # Lossless assistant-only loss trainer & strict evaluator
├── datasets_v2/
│   ├── train/train.jsonl                   # 808 validated examples
│   ├── validation/val.jsonl                # 142 validated examples
│   ├── holdout_fresh/holdout_fresh.jsonl   # 123 disjoint fresh holdout examples (final eval ONLY)
│   └── processed/validation_report_v2.json
├── ollama/Modelfile                        # Ready for local `flight-assistant:v1` import
├── requirements.txt
└── README.md
```

## Quick Start — Google Colab

1. Open [Google Colab](https://colab.research.google.com/) and switch runtime to **GPU** (`T4` free tier works; `L4`/`A100` faster with native BF16).
2. Upload `qwen3_flight_assistant_c3_external_gpu.zip` (Files panel → Upload, or mount Google Drive).
3. Unzip in Cell 1 (auto-detected if uploaded to `/content/`) and upload/open `train_qwen3_flight_assistant_c3.ipynb`.
4. Run Cells **1 → 8** in order. Cell 8 zips `outputs/best_flight_assistant_adapter.zip` + `outputs/c3_report.json` for download.
5. **Optional Cell 9:** Merges LoRA with `Qwen/Qwen3-4B-Instruct-2507` (checks free RAM >= 14 GB & disk >= 20 GB first!) and exports `flight-assistant-v1-q4_k_m.gguf` via `llama.cpp`.

## Quick Start — Kaggle

1. Upload `qwen3_flight_assistant_c3_external_gpu.zip` as a private Kaggle Dataset (e.g. `qwen3-flight-c3`).
2. Create a new Notebook → Settings → Accelerator: **GPU T4 x2** (or **P100**) + **Internet: On**.
3. Import `train_qwen3_flight_assistant_c3.ipynb` and attach your uploaded dataset.
4. Run Cells **1 → 8** (the notebook auto-detects `/kaggle/input/...` and copies files into `/kaggle/working/c3_pkg`).
5. Download `outputs/best_flight_assistant_adapter.zip` (and optional `flight-assistant-v1-q4_k_m.gguf` from Cell 9).

## Estimated Training Requirements (1 Epoch = 101 Steps)

| External GPU | Compute Dtype | Est. Time (1 ep) | Est. Peak VRAM | Eval (Base + 4 ckpts + Holdout) |
|---|---|---:|---:|---:|
| NVIDIA **T4 (16 GB)** | `float16` (auto) | ~`35–50 min` | ~`6.5 GB` | ~`25–35 min` |
| NVIDIA **P100 (16 GB)** | `float16` (auto) | ~`30–40 min` | ~`6.5 GB` | ~`20–30 min` |
| NVIDIA **L4 (24 GB)** | `bfloat16` (auto) | ~`18–25 min` | ~`5.5 GB` | ~`12–18 min` |
| NVIDIA **A100 (40 GB)** | `bfloat16` (auto) | ~`8–12 min` | ~`6.0 GB` | ~`6–10 min` |

## Local Ollama Import (After Downloading GGUF)

> **Never overwrite `qwen3:4b-instruct-2507-q4_K_M`!**

Place `flight-assistant-v1-q4_k_m.gguf` next to `ollama/Modelfile`, then run:

```powershell
cd "<project>\model-training\exports\qwen3_flight_assistant_c3_pkg\ollama"
ollama create flight-assistant:v1 -f Modelfile
ollama list
```

Test custom model through Ollama's OpenAI-compatible endpoint before changing the app:

```powershell
ollama run flight-assistant:v1 "Find flights from Delhi to Mumbai"
```

## Experimental App Activation & Instant Rollback

Only **after** verifying `flight-assistant:v1` passes the 150 automated tests and 98 app evaluation scenarios:

```powershell
# Experimental override (without editing frozen .env!)
$env:AI_PROVIDER_MODE = "local"
$env:LOCAL_LLM_MODEL = "flight-assistant:v1"
```

**Instant Rollback:** Unset `LOCAL_LLM_MODEL` or set `$env:LOCAL_LLM_MODEL = "qwen3:4b-instruct-2507-q4_K_M"` (the original base model stays untouched in Ollama).
