# Model Training Report

- **Base Model:** `qwen3:4b-instruct-2507-q4_K_M` (`digest=0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0`)
- **Local Training Status:** **HALTED** (hardware thermal protection)

## Hardware Constraint

Previous local QLoRA training runs on the Lenovo LOQ RTX 5050 Laptop GPU (`8,151 MiB` VRAM) triggered the thermal safety cutoff twice. Per safety requirements, **no local GPU fine-tuning was started** during this architecture upgrade.

## Historical Adapter Lineage (Preserved Intact)

| Version | Key Measured Result | Promotion Status |
|---|---|---|
| Base `Qwen3-4B-Instruct-2507` | VAL90 `78.9%`; Independent 700 Audit Stage A **`85.5%`** (171/200) | Active baseline |
| V4 Step 90 | VAL90 `90.0%` (81/90) | HOLD (minor regressions) |
| V5 Step 10/20/30 | VAL90 `84.4%` / `84.4%` / `83.3%` | Rejected (overfitting/regression) |
| V6/V7 checkpoints | Preserved in `model-training/` | Not promoted |
| `v8_en_only` (`15,000` train) | Ready for external Colab/Kaggle pilot (`0` exact dups) | **Not yet trained** |

## Recommended Next Controlled Pilot (External GPU Only)

1. Run semantic near-duplicate & family-split decontamination on `v8_en_only/datasets_v8_en_only/v8_en_train.jsonl` vs `blind_holdout_PRIVATE/`.
2. Execute a short LoRA pilot (`r=8`, `alpha=16`, `lr=1e-5`, assistant-only loss) on an eligible external GPU (Colab/Kaggle) with persistent checkpointing.
3. Promote ONLY if it beats base `qwen3:4b-instruct-2507-q4_K_M` under identical evaluation conditions with zero critical regressions.
