# Qwen3-4B Flight Assistant — V3 External GPU QLoRA Package

Fixes **all 6 confirmed root causes** from C3 (`V3_ROOT_CAUSE_ANALYSIS.md`):
1. **RC-1 Fixed:** Uses official **non-thinking** `Qwen/Qwen3-4B-Instruct-2507` chat template (`has_<think>: False`, `pad_token=<|endoftext|>`) + exact span masking (`0` leaked `<tool_response>` / `<|im_start|>user` / `<think>` tokens).
2. **RC-2 Fixed:** `~52.5%` tool / `~47.5%` non-tool user-decision turns (`2,865` train / `359` val / `353` fresh holdout) **PLUS** per-turn balanced loss weighting (`direct_no_tool: 1.8`, `tool_call: 1.0`, `post_tool_reply: 0.6`).
3. **RC-3 Fixed:** `select_checkpoint.py` requires **strict improvement over base overall accuracy** AND zero regression on `tool_recall`, `no_tool_precision`, `hallucination_safety`, `expired_token_explain`, `invalid_json_args`, and `think_tag_leaks`.
4. **RC-4 Fixed:** Lower LR controlled 15-step experiments (`exp_a: r=8, lr=5e-6`, `exp_b: r=8, lr=1e-5`, `exp_c: r=16, lr=2e-5`) with behavioral checkpoints every `5` steps.
5. **RC-5 Fixed:** `evaluate.py` covers **ALL categories** in every split and logs exact sampling metadata.
6. **RC-6 Fixed:** All Hindi Devanagari prompts map to canonical English city names in `search_live_flights` args (`AirportIndex.resolve()` verified).

## Realistic Runtime Estimates (Grounded in Actual C3 Colab T4 Measurements!)
- **C3 measured actual Colab T4 speed:** `101` steps took **`4,642 s` (`77.4 min` → `~46.0 s/step`!)**; evaluation took **`~11–13 s/probe`**.

| Stage | Colab **T4 (16 GB, `fp16`)** | Colab **L4 (24 GB, `bf16`)** | Colab **A100 (40 GB, `bf16`)** |
|---|---:|---:|---:|
| Short 15-step experiment (`exp_a/b/c`) | **`~11–13 min`** each | ~`5–7 min` each | ~`2–3 min` each |
| Behavioral eval (`90` probes/ckpt, `14/14` cats) | **`~16–20 min`** per ckpt | ~`8–10 min` per ckpt | ~`4–5 min` per ckpt |
| Extended 100-step run (only if approved) | **`~75–85 min`** | ~`35–42 min` | ~`15–20 min` |
| One-time fresh holdout (`90` probes × 2) | **`~33–39 min`** | ~`16–20 min` | ~`8–10 min` |

## Local Ollama Import (ONLY After Holdout Promotion Gate Passes!)
```powershell
ollama create flight-assistant:v1 -f ollama/Modelfile
$env:AI_PROVIDER_MODE = "local"
$env:LOCAL_LLM_MODEL = "flight-assistant:v1"
```
**Instant Rollback:** `$env:LOCAL_LLM_MODEL = "qwen3:4b-instruct-2507-q4_K_M"` (original base model never deleted).
