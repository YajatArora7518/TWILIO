# Qwen3-4B Flight Assistant — V3-EN External GPU QLoRA Package (English-Only)

High-accuracy **English-only** specialization package for `Qwen/Qwen3-4B-Instruct-2507` (via NF4 `unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit`). Preserves all prior multilingual V3 and C3 artifacts untouched.

## What V3-EN Retains & Improves
1. **RC-1 Fixed:** Official **non-thinking** `Qwen/Qwen3-4B-Instruct-2507` chat template (`has_<think>: False`, `pad_token=<|endoftext|>`, `eos_token=<|im_end|>`) + exact span masking (`0` leaked `<tool_response>` / `<|im_start|>user` / `<think>` tokens).
2. **RC-2 Fixed:** Balanced user-decision turns (`train: 54.4%` tool / `45.6%` non-tool) + per-turn weighted CE loss (`direct_no_tool: 1.8`, `tool_call: 1.0`, `post_tool_reply: 0.6`) with optional unweighted control config (`exp_en_a_unweighted_ctrl.yaml`).
3. **RC-3 Fixed:** `select_checkpoint.py` requires strict accuracy improvement over base AND zero regression on `tool_recall`, `tool_precision`, `no_tool`, `safety`, `expired`, `invalid_json_args == 0`, and `think_tag_leaks == 0`.
4. **RC-4 Fixed:** Controlled lower-LR 15-step experiments starting with **EN-A** (`r=8, lr=5e-6`), then optional **EN-B** (`r=8, lr=1e-5`) and **EN-C** (`r=16, lr=2e-5`).
5. **RC-5 Fixed:** `evaluate.py` covers **`14/14` categories** with `tool_call_precision`, `tool_call_recall`, `airport_resolution`, `date_resolution`, `clarification_acc`, and `memory_acc`.
6. **RC-6 Eliminated:** 100% English-only natural spoken utterances (including Indian English, ASR typos, self-corrections, hesitation, relative dates, and polite English redirects when asked for another language) — zero Devanagari anywhere.

## Realistic Runtime Estimates (Grounded in Measured C3 Colab T4 Performance!)
- **Measured C3 T4 speed:** `101` steps took `4,642 s` (`~46.0 s/step`); evaluation took `~11–13 s/probe`. V3-EN speed is **not yet measured**.

| Stage | Colab **T4 (16 GB, `fp16`)** | Colab **L4 (24 GB, `bf16`, est.)** | Colab **A100 (40 GB, `bf16`, est.)** |
|---|---:|---:|---:|
| One 15-step experiment (`EN-A`/`B`/`C`) | **`~11–13 min`** | `~5–7 min` | `~2–3 min` |
| One dev-val eval (`90` probes, `14/14` cats) | **`~16–20 min`** | `~8–10 min` | `~4–5 min` |
| Extended 60–100-step run (only if approved) | **`~46–85 min`** | `~22–42 min` | `~10–20 min` |
| One-time fresh holdout (`90` probes × 2) | **`~33–39 min`** | `~16–20 min` | `~8–10 min` |
| Optional **full** 400-row holdout eval (× 2) | **`~2.5–2.9 hr`** | `~75–90 min` | `~35–45 min` |

## Disconnect Recovery & Google Drive Persistence
See [RECOVERY_AND_PERSISTENCE.md](RECOVERY_AND_PERSISTENCE.md) for full details:
- Authorized Google Drive backups (`step_5`, `step_10`, `step_15`) with adapter + optimizer + scheduler + RNG + exact `sample_cursor` + SHA-256 `backup_manifest.json`.
- Post-save & post-copy SHA-256 verification + mandatory non-zero `lora_B` weight-update checks before eval.
- Per-probe JSONL resumable evaluation mirrored to Drive after every single probe.
- Skips completed **EN-A** (`70.0%`), preserves **70.0% / `val_loss=0.9623`** baseline, prioritizes **EN-B** recovery/retraining (`step_15 → 10 → 5`).

## Local Ollama Import (ONLY After Holdout Promotion Gate Passes!)
```powershell
ollama create flight-assistant:v1 -f ollama/Modelfile
$env:AI_PROVIDER_MODE = "local"
$env:LOCAL_LLM_MODEL = "flight-assistant:v1"
```
**Instant Rollback:** `$env:LOCAL_LLM_MODEL = "qwen3:4b-instruct-2507-q4_K_M"` (original base model is never deleted).
