# Remaining Weaknesses and Open Items

1. **Model-Only Accuracy Below 95% Target:** Raw Ollama `qwen3:4b-instruct-2507-q4_K_M` scored **85.5%** (171/200) and the bypassed Stage B pipeline scored **84.5%** (169/200) on the Independent 700 Audit.
2. **Stage B `RC→PI = 24` Regressions:** Concentrated in `multi_constraint_flight` (12/35) and `optimization_scheduling` (27/35) when deterministic routing was bypassed. This upgrade added `salvage_unambiguous_choice_draft()` to `app/recovery.py` and wired it into `app/llm.py` retry timeout/failure paths, **but Stage B has not yet been re-run on `upgrade/intelligent-architecture`** to measure the exact delta.
3. **Full Ablation (Phase 11) & `1,000 + 200` Blind Suite Pending:** The untouched `v8_en_only/blind_holdout_PRIVATE/` suite (`1,000` single-turn + `200` multi-turn) and full 6-way fine-tuned ablation remain pending external GPU pilot training.
4. **Local GPU Fine-Tuning Halted:** RTX 5050 Laptop GPU thermal cutoffs prevent safe local QLoRA training; use Colab/Kaggle for controlled `v8_en_only` pilots.
5. **External Real-World Verification Pending:** Twilio PSTN calls, SMS delivery, and live booking handoff verification remain on hold until on or after **January 5, 2027**.
6. **External `IQ` Audit Artifacts Missing:** Previously flagged as `BLOCKED — ORIGINAL ARTIFACTS UNAVAILABLE`.
