# V6-EN Training Strategy (Ranked by Evidence, Cost & Regression Risk)

**Hard rule:** Do NOT continue training from any rejected V5 checkpoint.

## Ranked Experiments

| Rank | Experiment | Init Weights | Batching & Objective | LR / Steps / Cost (T4) | Risk & Justification |
|---:|---|---|---|---|---|
| **#1 (RUN FIRST)** | **Exp A:** `v6_a_stratified_from_v4s90.yaml` | Verified **V4 Step 90** (`90.0%`, `14/18` clar) | **Exact 4 non-tool + 4 tool per step** (zero `"pax"` leak, 8 clar templates, origin/dest replay); `tw={1.0, 1.4, 0.6}` | `lr=3e-6`, `60` steps (`480` stratified samples), `save_steps=15`, **`~42–45 min`** | **Lowest cost & risk.** Directly fixes all 5 proven V5 causes with gentle LR. |
| **#2 (FALLBACK)** | **Exp B:** `v6_b_reconstruct_base_pilot.yaml` | Clean **Qwen3-4B** base | Same stratified 50/50 sampler; `tw={1.0, 1.6, 0.6}` | `lr=2e-5`, `120` steps (`960` stratified samples), `save_steps=30`, **`~85–90 min`** | Only run if Exp A plateaus < `86/90` or cannot clear `v3enva_dom_8`/date errors. |
| **#3 (RESEARCH)** | **Exp C:** `v6_c_decision_loss_from_v4s90.yaml` | Verified **V4 Step 90** | Decision-focused weights: `tool_call: 1.0, direct_no_tool: 1.25, post_tool_reply: 0.25` | `lr=3e-6`, `60` steps, `save_steps=15`, **`~42–45 min`** | Tests sharply downweighting post-tool narration (`60%+` raw tokens) if Exp A still drifts. |

## Early-Stopping Protocol (Genuine In-Loop Abort)
- `train_v6.py` now runs **`SCREEN_30`** (`30` probes: `16` tool, `6` clar, `2` mem, `2` safe, `4` exp; `~7–8 min` on T4) **directly inside the training loop** right after each checkpoint save (`step_15/30/45/60`), saving per-probe JSONL durably to Drive.
- **ABORTS training immediately** (sets `early_stopped: true` in `train_summary.json` and breaks the loop) if any checkpoint drops `tool_recall < 14/16`, `clar < 2/6` (`1/6` on clean-base Exp B), `memory < 1/2`, `safety < 2/2`, or `expired < 4/4`.
- **Total T4 estimate for Exp A (`60` steps incl. 4× in-loop `SCREEN_30`):** `~45–52 min` training/val + `~28–32 min` in-loop screening = **`~73–84 min`** max (or stops after step 15 in `~19 min` if a regression occurs).
- Only shortlist promising checkpoints for full **`VAL_90`** (`~20–23 min`).

## Honest Row-Level vs Decision-Turn Balance (`520 + 520 = 1,040` Unique Rows)
- **Row-level batching:** exact **`4 non_tool + 4 tool`** rows/step (`50.0% / 50.0%`).
- **Exp A 60-step decision-turn count:** `240` direct no-tool (**`38.9%`**) vs `377` tool-call (**`61.1%`**), plus `377` post-tool turns (multi-turn memory/booking/safety replays carry extra tool calls).
- **Effective per-step loss share** (due to per-conversation normalization in `compute_weighted_assistant_loss`): Exp A (`1.0 / 1.4 / 0.6`) ≈ `~45.5%` direct no-tool / `~34.1%` tool-call / `~20.4%` post-tool; Exp C (`1.0 / 1.25 / 0.25`) ≈ `~45.7%` direct no-tool / `~43.4%` tool-call / `~10.9%` post-tool.
