# Training Data Audit (`model-training/`)

Measured SHA-256 exact-duplicate scan across all active English-only and legacy JSONL splits (excluding `.venv` and duplicate `pkg/` export mirrors):

| Dataset Split | Rows | Exact Duplicates | Size (bytes) | Notes |
|---|---:|---:|---:|---|
| `datasets/processed/validated.jsonl` | 612 | 0 | 4,956,934 | V1 legacy |
| `datasets_v2/processed/validated_v2.jsonl` | 950 | 0 | 6,016,025 | V2 corrective |
| `datasets_v2/holdout_fresh/holdout_fresh.jsonl` | 123 | 0 | 785,007 | V2 holdout |
| `datasets_v3/train/train.jsonl` | 2,865 | 0 | 18,167,673 | V3 multilingual |
| `datasets_v3_en/train/train.jsonl` | 3,035 | 0 | 19,297,647 | V3 English-only |
| `v4_en/datasets_v4_en/v4_train.jsonl` | 2,294 | 0 | 14,882,758 | V4 Step 90 (90% VAL90) |
| `v5_en/datasets_v5_en/v5_train.jsonl` | 740 | 0 | 4,881,356 | V5 (regressed to 84.4%) |
| `v6_en/datasets_v6_en/v6_train.jsonl` | 1,040 | 0 | 6,660,722 | V6 stratified pool |
| `v8_en/datasets_v8_en/v8_train.jsonl` | 5,356 | 0 | 33,837,787 | V8 draft |
| **`v8_en_only/datasets_v8_en_only/v8_en_train.jsonl`** | **15,000** | **0** | **68,961,216** | **English-only training pool** |
| `v8_en_only/datasets_v8_en_only/v8_en_dev.jsonl` | 395 | 0 | 2,511,986 | Dev split |
| `v8_en_only/blind_holdout_PRIVATE/blind_1000_en_questions.jsonl` | 1,000 | 0 | 165,689 | **PRIVATE untouched blind set** |
| `v8_en_only/blind_holdout_PRIVATE/blind_200_en_calls.jsonl` | 200 | 0 | 51,354 | **PRIVATE untouched blind calls** |

## Findings

- **Exact duplicates:** `0` across every inspected dataset file.
- **Holdout protection:** `blind_holdout_PRIVATE/` files remain strictly untouched and excluded from all training/prompt engineering.
- **Scope note:** Semantic near-duplicate clustering & cross-split family decontamination should be run on an external Colab/Kaggle CPU job prior to launching any new `v8_en_only` QLoRA pilot.
