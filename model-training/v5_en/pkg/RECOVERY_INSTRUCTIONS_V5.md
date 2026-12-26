# V5-EN Recovery & Execution Instructions (Google Colab)

## Prerequisites on Google Drive
- Confirm V4 Step 90 backup exists at:
  `/content/drive/MyDrive/qwen3_flight_assistant_v4_en_backups/v4_a_corrective_r8_lr2e5/step_90/`
  *(Verified in local backup archive: `8/8` files SHA-256 OK, `lora_b_l2=1.303074`, `r=8, alpha=16`.)*
- V5 writes ALL new checkpoints & probe logs to a **separate** folder:
  `/content/drive/MyDrive/qwen3_flight_assistant_v5_en_backups/`

## Exact Colab Steps
1. Upload `qwen3_flight_assistant_v5_en_external_gpu.zip` and `train_qwen3_flight_assistant_v5_en.ipynb` to Colab (GPU runtime: T4 / L4 / A100).
2. Run **Cells 1–5** (mounts Drive, verifies `step_90` SHA-256 against bundled `references/v4_step_90_manifest.json`, verifies `v5_train.jsonl` loss masks, loads bundled real `base_v4_val_90.json` — **zero repeated baseline GPU eval!**).
3. Flip **`RUN_V5_TRAINING = True`** in **Cell 6** (`30` steps from V4 Step 90 with fresh optimizer @ `lr=5e-6`, saves atomic SHA-256-verified checkpoints at `step_10`, `step_20`, `step_30`; `~20–23 min` on T4).
   - If disconnected mid-run, rerun Cells 1–6 — auto-resumes from exact `sample_cursor` with optimizer, scheduler, and RNG states restored!
4. Flip **`RUN_V5_VAL_EVAL = True`** in **Cell 7** (evaluates **`step_30 → step_20 → step_10`** on the exact `VAL_90` probe set, `probes_hash: b743c2233b1053e9`, saving every probe + `raw_output` immediately to Drive!).
5. Run **Cell 8** (`select_checkpoint_v5.py`) — compares vs BOTH real `base_v4_val_90.json` (`71/90 = 78.9%`) AND **V4 Step 90** (`81/90 = 90.0%`), enforcing zero critical regressions.
6. Keep **`RUN_FINAL_HOLDOUT = False`** (Cell 9) and **`RUN_GGUF_EXPORT = False`** (Cell 11) until Cell 8 returns `CANDIDATE_PASS_NEEDS_HOLDOUT`.
7. Cell 10 packages & mirrors `v5_en_results_bundle.zip` to Drive for local review and rollback-safe Ollama deployment (`flight-assistant:v1`).
