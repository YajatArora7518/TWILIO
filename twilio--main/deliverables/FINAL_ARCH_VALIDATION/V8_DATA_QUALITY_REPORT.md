# V8 Training Data Quality Report (`v8_en_only`)

- **File audited:** `model-training/v8_en_only/datasets_v8_en_only/v8_en_train.jsonl`
- **Rows:** `15,000`
- **Unique normalized user prompts:** `15,000` (`0` exact user duplicates)
- **Invalid conversation structures (`BAD_STRUCT`):** `0`

## Cross-Split Contamination Check

| Target Split | Exact Normalized User Overlap with `v8_en_train.jsonl` | Status |
|---|---:|---|
| `v8_en_dev.jsonl` (`395` rows) | **`1`** | **Flag — remove that 1 row before external GPU pilot** |
| `blind_holdout_PRIVATE/blind_1000_en_questions.jsonl` (`1,000` rows) | **`0`** | **CLEAN** |

## Estimated Token-Length Distribution

| Min | P50 | P95 | Max | `> 3072` | `> 4096` |
|---:|---:|---:|---:|---:|---:|
| 1,067 | 1,119 | 1,346 | 1,374 | **0** | **0** |

## Category Distribution (`15,000` rows)

| Category | Count |
|---|---:|
| `multi_turn_corrections` | 3,500 |
| `flight_searches_constraints` | 3,000 |
| `aviation_knowledge` | 2,000 |
| `natural_conversational_en` | 1,500 |
| `ambiguity_clarification` | 1,500 |
| `capability_honesty` | 1,000 |
| `safety_privacy_refusals` | 1,000 |
| `booking_sms_consent` | 1,000 |
| `provider_failures_interruptions` | 500 |

- **No additional synthetic rows generated.**
- **Private blind holdout (`1,000` questions + `200` calls)** remains untouched and excluded from `EXTERNAL_GPU_PILOT_PACKAGE.zip`.
