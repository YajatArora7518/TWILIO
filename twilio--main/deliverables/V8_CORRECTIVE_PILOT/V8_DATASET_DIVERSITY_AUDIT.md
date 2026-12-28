# V8 Corrective Dataset Diversity Audit (`0cbef87`)

## Verdict: **`NO-GO FOR FULL OR 3,000-ROW TRAINING (TEMPLATE INFLATION + TOOL-CALL SCHEMA CHECK)`**

Audited [SKYLINE_V8_CORRECTIVE_PILOT.zip](file:///c:/Users/yajat/Downloads/twilio--main/twilio--main/deliverables/V8_CORRECTIVE_PILOT/SKYLINE_V8_CORRECTIVE_PILOT.zip) (`3,000` rows) using [audit_v8_diversity.py](file:///c:/Users/yajat/Downloads/twilio--main/twilio--main/deliverables/V8_CORRECTIVE_PILOT/audit_v8_diversity.py). Raw JSON: [V8_SEMANTIC_DUPLICATION_REPORT.json](file:///c:/Users/yajat/Downloads/twilio--main/twilio--main/deliverables/V8_CORRECTIVE_PILOT/V8_SEMANTIC_DUPLICATION_REPORT.json).

## Exact Diversity Findings (Variant Tags Stripped)

| Category | Total Rows | Unique User Prompts (No Tag) | Unique Assistant Responses | Unique Skeletons | Inflation Ratio |
|---|---:|---:|---:|---:|---:|
| `complex_reasoning_replay` | 500 | **500** | 256 | 500 | **1.0× (Clean)** |
| `valid_misleading_vocab` | 600 | 48 | 44 | — | **12.5×** |
| `mixed_domain` | 350 | 20 | 20 | — | **17.5×** |
| `unrelated_redirect` | 600 | 20 | 3 | — | **30.0×** |
| `roleplay_indirect_bypass` | 450 | 15 | **1** | — | **30.0×** |
| `contextual_followup_recovery` | 300 | 6 | 6 | — | **50.0×** |
| `capability_honesty` | 200 | 4 | 4 | — | **50.0×** |
| **TOTAL** | **3,000** | **613** | **334** | **611** | **4.89× overall** |

## Two Defects Caught Before Spending Any GPU Credits

1. **Severe template inflation (`3,000` rows → `613` unique prompts, `334` unique responses):** Stripping synthetic `(variant N)` / `(case N)` / `(example N)` tags reveals `12.5×–50×` repetition across the 6 newly generated categories. Training QLoRA on this pool would memorize exact refusal templates instead of learning soft semantic boundaries.
2. **`160` tool-call assistant turns with empty `content` (`BAD_STRUCT=160`):** `160` rows in `complex_reasoning_replay` contain `tool_calls` with empty text `content`. The QLoRA trainer's `apply_chat_template()` and assistant-only loss mask must be verified on a real external GPU forward/backward diagnostic so tool-call tokens are NOT masked out or corrupted.

## Recommended Fix Before Launching Pilot

1. Deduplicate the 6 corrective categories down to genuinely distinct examples (`~113` unique corrective prompts + **`500`** unique replay rows, OR author genuinely diverse paraphrases with zero `(variant N)` tags) — **never pad row counts**.
2. Run a 1-step forward/backward diagnostic on Colab/Kaggle verifying finite gradients, non-zero tool-call loss, and EOS placement before launching the 50-step `r=8` pilot.
