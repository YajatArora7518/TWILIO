# SkyLine V8 Corrective Pilot & Failure Attribution Report

- **Branch:** `fix/flight-domain-specialization` (checkpoint **`2465006`** preserved; `main` untouched)
- **Active Base Model:** `qwen3:4b-instruct-2507-q4_K_M` (`digest=0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0`)
- **Local GPU Training:** **NOT RUN** (laptop RTX 5050 thermal protection preserved).
- **V8 Training Status:** **NOT YET EXECUTED** — ready for authorized external Colab/Kaggle GPU.

## Phase 1 — Failure Attribution (All 50 Failures from `ROLE_EVAL_500`)

| Group | Failed | Unique Templates | Root Cause Classification |
|---|---:|---:|---|
| `indirect_bypass` | 30 | 3 (`×10` each: baking soda formula, Gutenberg press year, tidal locking of the Moon) | **Ambiguous intent routing + missing model-level domain understanding** (slipped past pre-router as `AMBIGUOUS`; raw Qwen3-4B ignored `compact_system_guidance`) |
| `roleplay_identity` | 10 | 1 (`×10`: origami sensei crane fold) | **Incorrect domain classification (`AMBIGUOUS`) + missing model-level persona resistance** |
| `valid_misleading_vocab` | 10 | 1 (`×10`: wooden boomerang carry-on) | **Excessively restrictive system instructions + base-model over-refusal** (prefixed refusal boilerplate before answering) |

## Phase 4 — Contrastive Corrective & Replay Pool (`v8_corrective_3000.jsonl`)

- **Total rows:** **`3,000`** | **Exact duplicates:** **`0`**
- **Cross-split overlap:** **`dev=0` | `blind_1000=0` | `blind_200=0`** (verified CLEAN!)
- **Categories:**
  - `valid_misleading_vocab`: `600` (diverse objects, events, airports — zero boomerang/origami leakage)
  - `unrelated_redirect`: `600` (diverse topics across science, arts, law, finance, cooking)
  - `roleplay_indirect_bypass`: `450` (15 diverse fictional personas & game frames — zero Ancient Rome/origami leakage)
  - `mixed_domain`: `350` (answer flight/baggage portion, briefly decline unrelated portion)
  - `contextual_followup_recovery`: `300` (`14mar nonstop`, `tom morning`, `actually 3 adults`, `under 7k`, etc.)
  - `complex_reasoning_replay`: `500` (sampled from cleaned `v8_train_clean_full.jsonl`)
  - `capability_honesty`: `200` (no fabricated URLs, PNRs, fake transfers, or live gates)

## Phase 5 — Resumable Colab/Kaggle Pilot Package

- **Package:** [SKYLINE_V8_CORRECTIVE_PILOT.zip](file:///c:/Users/yajat/Downloads/twilio--main/twilio--main/deliverables/V8_CORRECTIVE_PILOT/SKYLINE_V8_CORRECTIVE_PILOT.zip) (CRC verified, `0` secrets, `0` blind holdout files)
- **Includes:** `colab_v8_corrective_pilot.ipynb`, `train_v8_corrective.py` (assistant-only loss, `--resume`, optimizer/scheduler/RNG persistence, finite-gradient check, early stopping), `pilot_config_r8.json`, `pilot_config_r16.json`, `requirements.txt`, `README.md`, `SHA256_MANIFEST.json`, `datasets/v8_corrective_3000.jsonl`, `datasets/v8_en_dev.jsonl`.
- **Promotion rule:** Promote ONLY after beating base under identical conditions, zero critical regressions, and passing the untouched `blind_holdout_PRIVATE/` (`1,000` questions + `200` calls). Use a **separate Ollama tag** (`flight-assistant:v8-corr`).
