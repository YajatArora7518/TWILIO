# V6-EN Recovery & Persistence Instructions (Google Colab)

- **Source init checkpoint (Exp A/C):** `/content/drive/MyDrive/qwen3_flight_assistant_v4_en_backups/v4_a_corrective_r8_lr2e5/step_90/` (SHA-256 verified against `references/v4_step_90_manifest.json`).
- **Separate V6 backup folder:** `/content/drive/MyDrive/qwen3_flight_assistant_v6_en_backups/`
- **Never deletes or overwrites V4 or V5 backups.**

## Execution Steps
1. Upload `qwen3_flight_assistant_v6_en_external_gpu.zip` and `train_qwen3_flight_assistant_v6_en.ipynb` to Colab (T4 / L4 / A100).
2. Run **Cells 1–5** (mounts Drive, verifies V4 Step 90 SHA-256, checks `v6_non_tool_pool` & `v6_tool_pool` loss masks, loads bundled real `base_v4_val_90.json`).
   - *(Optional, Item 5)* If you want the missing **V4 Step 90 raw `VAL_90` JSONL** for full 90-probe V4-vs-V6 comparison, flip `RUN_V4_S90_VAL90_RERUN = True` in **Cell 5** (`~20–23 min` on T4; saves `eval_progress/v4_s90_val90_rerun.jsonl` + Drive mirror).
3. Flip **`RUN_V6_TRAINING = True`** in **Cell 6** (`v6_a_stratified_from_v4s90`: `60` stratified `4 non-tool + 4 tool` rows/step @ `lr=3e-6`, saves atomic verified checkpoints at `step_15/30/45/60`). **Genuine in-loop `SCREEN_30` early stopping runs right inside `train_v6.py` after each save step** and aborts training immediately if critical regressions occur. On disconnect, rerun Cells 1–6 to auto-resume from exact cursor!
4. Run **Cell 7** (`RUN_SCREEN_EVAL = True`) — aggregates/reuses the in-loop `SCREEN_30` JSONL without re-running completed probes, printing `strict`, `corrected`, and `app_assisted` separately.
5. Run **Cell 8** (`RUN_FULL_VAL_EVAL = True`) **ONLY** for shortlisted checkpoint(s) from Cell 7.
6. Run **Cell 9** (`select_checkpoint_v6.py`) — enforces strict V6 promotion gate (`>=86/90`, `>=90%` strict, `48/48` recall, `6/6` mem, `6/6` rt, `26/26` ap, `6/6` safe, `12/12` exp, zero regressions).
7. Keep **`RUN_FINAL_HOLDOUT = False`** (Cell 10) and **`RUN_GGUF_EXPORT = False`** (Cell 12) until Cell 9 passes!
