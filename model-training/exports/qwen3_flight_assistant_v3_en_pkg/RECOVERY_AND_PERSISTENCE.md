# V3-EN Crash-Safe Recovery & Google Drive Persistence Guide

## Prior Session Status (Preserved!)
- **Original English baseline:** **`70.0%`** (`val_loss = 0.9623`, config: `per_cat_cap=6, seed=4001, english_only=True, max_new_tokens=160, do_sample=False`).
- **EN-A (`r=8, lr=5e-6`):** **COMPLETED** — steps `5`, `10`, and `15` all scored `70.0%` → **skipped by default** to conserve Colab GPU quota.
- **EN-B (`r=8, lr=1e-5`):** **PRIORITIZED** — reached `val_loss = 0.9186` at step 10 (`-0.0437` vs base `0.9623`), completed step 15, final save unconfirmed before runtime reset. Behavioral eval pending.
- **Independent holdout (`holdout_fresh.jsonl`):** **UNTOUCHED** (`RUN_FINAL_HOLDOUT = False`).

## What Was Added for Disconnect Protection
1. **Authorized Google Drive Persistence (Cell 1):** Mounts Drive (`USE_GOOGLE_DRIVE = True`) into `/content/drive/MyDrive/qwen3_flight_assistant_v3_en_backups` and runs a write/read/delete probe.
2. **Full Atomic Checkpoint State (`scripts/checkpoint_utils.py`, `scripts/train.py`):** Every `5` steps (`step_5`, `step_10`, `step_15`), saves:
   - `adapter_model.safetensors`, `adapter_config.json`, tokenizer files
   - `training_state.pt`: optimizer state, scheduler state, Python/NumPy/PyTorch/CUDA RNG states, exact `sample_cursor` inside deterministic permutation, `loss_history`, `val_history`, `best_val_loss`, `elapsed_seconds`
   - `trainer_meta.json` + `backup_manifest.json` (SHA-256 + byte size of every file)
3. **Post-Save & Drive Integrity Verification:** Stages to `.staging_*`, fsyncs, atomically swaps, and **re-verifies every SHA-256 hash on Google Drive**. Also saves & syncs `train_summary.json` after every checkpoint.
4. **Adapter Weight-Update Verification (Before Every Expensive Eval!):** Both on-disk (`verify_adapter_weights_updated`) and in-memory (`verify_loaded_peft_model`) verify finite tensors and **non-zero `lora_B` L2 norm** before spending 16–20 min on evaluation.
5. **Per-Probe Resumable Evaluation (`scripts/evaluate.py`):** Writes every completed probe immediately as JSONL with `fsync()`, mirrors atomically to Drive, verifies `probes_hash`, and merges local + Drive completed records on restart — **zero repeated probes**.
6. **Exact Step Ordering to Save Quota:** Cell 8 evaluates **`step_15` → `step_10` → `step_5`** so the final/strongest checkpoints are scored first.

## Exact Recovery Instructions (After Colab Reset)
1. Upload the updated `qwen3_flight_assistant_v3_en_external_gpu.zip` (and `train_qwen3_flight_assistant_v3_en.ipynb`) to Colab or `MyDrive/`.
2. **If you already have old EN-B files on Drive** (e.g. `step_10` or `step_15`), place them under:
   `/content/drive/MyDrive/qwen3_flight_assistant_v3_en_backups/exp_en_b_r8_lr1e5/step_10/` (or `step_15/`).
   - If you also saved `base_val_eval.json`, place it at `/content/drive/MyDrive/qwen3_flight_assistant_v3_en_backups/base_val_eval.json`.
   - *Note:* If old checkpoints lack `backup_manifest.json` / `training_state.pt` (from the pre-persistence run), Cell 7 will safely log that no verified resumable checkpoint was found and cleanly retrain EN-B (`15` steps, `~11–13 min` on T4) with full Drive backups at steps `5`, `10`, and `15`.
3. Run **Cells 1–5** (authorizes Google Drive, verifies GPU, dataset, and zero-leak loss masks — ~2–3 min).
4. Run **Cell 6** (reuses Drive `base_val_eval.json` if present, otherwise records the known `70.0% / val_loss=0.9623` screening reference so you don't burn 16–20 min re-evaluating base!).
   - *Important:* Before final promotion/holdout (Cell 12), set `USE_KNOWN_BASELINE_REF = False` once to store full per-category baseline floors (`tool_recall`, `tool_precision`, `safety`, `expired`).
5. Run **Cell 7** (auto-skips EN-A, recovers or retrains **EN-B** with verified Drive backup after steps `5`, `10`, `15`).
6. Run **Cell 8** (verifies `lora_B` weight updates on disk & in memory, then evaluates **`step_15` → `step_10` → `step_5`** saving every probe to Drive immediately). If disconnected mid-eval, simply rerun Cells 1–8 and evaluation resumes at the exact next probe!
7. Run **Cell 9** to review the comparison table (`EN-B` vs `70.0%` baseline). Keep `RUN_EXTENDED = False` and `RUN_FINAL_HOLDOUT = False` until results justify moving forward.
8. Respect Colab GPU limits: if Colab warns or disconnects, wait for quota reset and simply resume — **zero completed step or probe will be lost**.
