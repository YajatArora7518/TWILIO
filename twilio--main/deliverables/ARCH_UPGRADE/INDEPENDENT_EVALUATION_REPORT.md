# Independent Evaluation Report

## Measured Results Available Right Now (700 Executions on `3bbec32`)

| Stage | Executions | Semantic Accuracy | Format Validity | Notes |
|---|---:|---:|---:|---|
| Stage A — Raw Ollama (`qwen3:4b-instruct-2507-q4_K_M`) | 200 | **171/200 (85.5%)** | 184/200 (92.0%) | `multi_constraint_flight` 25/35, `strict_instruction` 9/15 |
| Stage B — Model-Backed Pipeline (det shortcut bypassed) | 200 | **169/200 (84.5%)** | 177/200 (88.5%) | `RC→PI=24`, `RI→PC=22`, `retries=35` |
| Stage C — Deterministic Engine (independent oracle) | 100 | **100/100 (100.0%)** | 100/100 (100.0%) | P50 `0.252 ms`, `0` exceptions |
| Stage D — ConversationRelay (120 model-invoked) | 200 | **200/200 (100.0%)** | — | `state_corrupt=0`, `0` exceptions |
| **Combined 700 Audit** | **700** | **640/700 (91.4%)** | — | **`0` exceptions** |

## Target Honesty Check (95%+ Independent Model-Only Target)

- **Has 95%+ strict accuracy been reached on the raw/model-only 200-question benchmark?** **NO** (Raw: `85.5%`, Model-backed pipeline: `84.5%`).
- **Pending Full-Scale Evaluation:** `model-training/v8_en_only/blind_holdout_PRIVATE/` (`1,000` single-turn English questions + `200` multi-turn English calls) remains **untouched and pending** full execution once a fine-tuned model pilot or full ablation harness is run.
- **No fabricated scores:** Zero claims of 95%+ model-only accuracy are made.
