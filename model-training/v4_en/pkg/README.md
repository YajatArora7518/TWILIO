# Qwen3-4B Flight Assistant — V4-EN External GPU Package (Root-Cause Fixed!)

Isolated V4-EN workspace built directly from forensic inspection of `V3_EN_COMPLETE_BACKUP.zip` (`reports/V4_ROOT_CAUSE_ANALYSIS.md`).

## Key V4-EN Fixes
1. **Step-1 `LR=0.0` Bug Fixed:** `build_smooth_cosine_scheduler()` starts linearly at `lr/warmup` instead of `0.0`, decays to a `10%` floor, and logs exact LR + unique sample exposure every step.
2. **Real Exposure & Targeted Corrective Data (`2,294` rows):** `1,019` brand-new contrastive corrective examples (disjoint from `val` and untouched `holdout_fresh`) + `1,275` replay rows with **all `30` train + `4` val unspoken `max_stops=0` label bugs fixed**.
3. **Dual Versioned Evaluator (`scripts/evaluate_v4.py`):** Reports **BOTH** `strict_v3_en` AND `corrected_v4_en` (semantic booking-rank equivalence matching `app/llm.py` schema), saves `raw_output` on EVERY probe, supports fast `screen_30` screening before full `val_90`, and persists every probe atomically to Google Drive (`/content/drive/MyDrive/qwen3_flight_assistant_v4_en_backups/`).
4. **Adapter Effectiveness Diagnostic (`scripts/diagnostic_adapter.py`):** Verifies `disable_adapter()` vs loaded adapter logit deltas, `<tool_call>` vs clarification token probability shifts, and target log-prob deltas before committing to long runs.
5. **Meaningful Promotion Gate (`scripts/select_checkpoint_v4.py`):** Requires full real `base_val_eval.json`, **`>= +3` net probe gain** (not 1-probe noise!), exact paired McNemar p-value reporting, and zero regression on recall/precision/no-tool/safety/expired/memory/JSON/`<think>`.

## Realistic Colab T4 Estimates (Grounded in EN-B Measured Speed: `~44 s/step`, `~15.5 s/probe`)
| Stage | Colab **T4 (`fp16`)** | Colab **L4 (`bf16`, est.)** | Colab **A100 (`bf16`, est.)** |
|---|---:|---:|---:|
| Phase F learnability diagnostic (`24` steps + diag) | **`~18–20 min`** | `~8–10 min` | `~4–5 min` |
| Full `base_val_eval.json` (`90` probes, once) | **`~23 min`** | `~10–12 min` | `~5–6 min` |
| Fast screening eval (`screen_30`, 30 probes) | **`~7–8 min`** | `~3–4 min` | `~2 min` |
| **V4-A** (`120` steps, `41.8%` exposure, 4 ckpts) | **`~88–92 min`** | `~40–45 min` | `~18–22 min` |
| Full `val_90` eval (promising ckpt only) | **`~23 min`** | `~10–12 min` | `~5–6 min` |
| Untouched `holdout_fresh` (`90` probes × 2, once) | **`~46 min`** | `~20–24 min` | `~10–12 min` |

*Do NOT launch all experiments automatically. Run Phase F diagnostic first, verify real target log-prob shift, then run V4-A (`save_steps=30`, Drive-resumable across disconnects!).*
