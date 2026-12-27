# Model Ablation Report (External GPU Pilot Pending)

- **Active Base Model:** `qwen3:4b-instruct-2507-q4_K_M` (`digest=0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0`)
- **Local GPU Training:** **NOT RUN** (RTX 5050 Laptop GPU thermal protection preserved).
- **External Pilot Package Ready:** [EXTERNAL_GPU_PILOT_PACKAGE.zip](file:///c:/Users/yajat/Downloads/twilio--main/twilio--main/deliverables/FINAL_ARCH_VALIDATION/EXTERNAL_GPU_PILOT_PACKAGE.zip) (`r=8`, `alpha=16`, `lr=1e-5`, assistant-only loss, fixed seed `20261227`).

## Measured Comparison Available Today

| Candidate | Dataset / Suite | Measured Accuracy | Status |
|---|---|---:|---|
| Base `Qwen3-4B-Instruct-2507` | VAL90 (historical) | `78.9%` (71/90) | Active baseline |
| Preserved V4 Step 90 | VAL90 (historical) | `90.0%` (81/90) | Preserved, HOLD |
| Base `qwen3:4b-instruct-2507-q4_K_M` | Independent 700 Audit — Stage A Raw | **`85.5%` (171/200)** | Active baseline |
| Base + Pipeline (det bypassed) | Independent 700 Audit — Stage B (Before → After) | `84.5%` (169/200) → **`90.0%` (180/200)** | Verified (`+5.5 pp`) |
| Deterministic Engine (`app/reasoning.py`) | Independent 700 Audit — Stage C | **`100.0%` (100/100)** | Active |
| Full ConversationRelay (120 model-invoked) | Independent 700 Audit — Stage D | **`100.0%` (200/200)** | Active |
| `v8_en_only` Pilot Candidate | `v8_en_dev.jsonl` | **PENDING EXTERNAL GPU** | Blocked on Colab/Kaggle GPU |

Do not promote any trained candidate until it strictly beats the base model on `v8_en_dev.jsonl` under identical inference conditions.
