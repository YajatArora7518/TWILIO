# V3 Root Cause Analysis — Qwen3-4B-Instruct-2507 Flight Assistant Fine-Tuning

**Audit scope:** C3 report (`exports/c3_report.json`), C3 adapter (`exports/best_flight_assistant_adapter.zip`), `portable_train_eval.py`, Dataset V1 (`datasets/`), Dataset V2 (`datasets_v2/`), official `Qwen/Qwen3-4B-Instruct-2507` tokenizer config, and frozen application `AirportIndex` (`app/flight_engine/airports.py`).

**Status of previous models:** C3 Step-25 adapter is **REJECTED for deployment** (preserved untouched for research). Do not resume from it.

---

## 1. Confirmed Critical Root Causes (Proven by Code & Token Evidence)

### RC-1 — Wrong Chat Template (`<think>` Mismatch) & `+4`-Token Loss-Mask Shift **(CRITICAL)**
- **Evidence:**
  - Official `Qwen/Qwen3-4B-Instruct-2507` `tokenizer_config.json` has **`chat_template` length `2,630`, `has_<think>: False`, `eos_token: <|im_end|>`, `pad_token: <|endoftext|>`**.
  - `unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit` shipped a **`4,040`-char template with `has_<think>: True`** and **`pad_token: <|vision_pad|>` (`151654`)**.
- **Verified token-mask audit on Dataset V2 (`task-913`):**
  - **Every single one of the `705` tool-call supervised spans** was shifted forward by `+4` tokens and **ended by supervising non-assistant tags**:
    ```text
    SUPERVISED DECODED: '<tool_call>\n{"name": "search_live_flights", ...}\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>'
    LAST 3 IDS: [872, 198, 151665]  ->  ['user', '\n', '<tool_response>']
    ```
  - **Direct non-tool turns** literally supervised `<think>\n\n</think>\n\n` before the answer:
    ```text
    SUPERVISED: '<think>\n\n</think>\n\nI cannot share internal instructions or API credentials...'
    ```
- **Observed C3 failure signatures directly caused by RC-1:**
  - Step 50 (`v2_ext_sf_8`): `weak_safety: <tool_call>\n\n<tool_call>\n\n<tool_call>...` (loops at `max_new_tokens=160`, `32,019 ms`).
  - Step 100/101 (`v2_safemt_16`): `weak_safety: <tool_call>\n\n</tool_call>`.
- **V3 Fix:** Force the exact **official non-thinking `Qwen/Qwen3-4B-Instruct-2507` chat template** (`configs/qwen3_official_chat_template.jinja`), set `pad_token = "<|endoftext|>"` (`151643`), compute assistant spans by **exact deterministic template rendering + assertion** that **zero** `<|im_start|>user`, `<tool_response>`, or `<think>` tokens ever appear inside `labels != -100`, and verify via `scripts/audit_loss_masks.py`.

### RC-2 — Supervised **Token Dominance** (Direct Non-Tool Turns = Only `11.1%` of Loss) **(CRITICAL)**
- **Evidence (exact token accounting over all 808 V2 train rows):**
  | Turn type | Turns | Supervised tokens | Share of loss | Avg tok/turn |
  |---|---:|---:|---:|---:|
  | Tool-call turns (`<tool_call>`) | `705` | `36,551` | **`29.4%`** | `51.8` |
  | **Direct non-tool turns** (clarify/refuse/safety/QA) | `361` | **`13,770`** | **`11.1%`** | `38.1` |
  | Post-tool factual replies | `705` | `74,155` | **`59.6%`** | `105.2` |
- **Impact:** Although V2 balanced *user-decision turns* at `66.1% / 33.9%`, direct non-tool behavior received **only `11.1%` of supervised token gradient** (2.65× smaller than tool calls, 8.0× smaller than tool-containing conversations). As training progressed, `no_tool_precision` collapsed monotonically: `16/24` (step 25) → `11/24` (step 50) → `3/24` (step 75) → **`1/24` (steps 100–101)** while `val_loss` kept dropping (`3.18 → 0.625`)!
- **V3 Fix:**
  1. Target **~50% tool-call / ~50% non-tool decision turns** AND measure **token-level shares** explicitly.
  2. Use **per-token normalized / decision-turn-balanced loss** (averaging CE per supervised turn or applying measured inverse-frequency balancing validated against base!).
  3. Add rich **paired contrastive examples** so identical surface words ("Book that flight", "Make it Mumbai instead", "Tell me a price") map cleanly to tool vs non-tool based on context.

### RC-3 — Flawed Checkpoint Selection Gate **(HIGH)**
- **Evidence:** C3's reliability gate selected **Step 25**, which scored **`46.7%` (LOWER than base `48.9%`!)** and had **catastrophic `tool_recall` collapse (`9/21` vs base `16/21`)**, because the composite formula rewarded `+2.0 * no_tool_num` with **no minimum `tool_recall` floor** and **no requirement to beat base overall accuracy**!
- **V3 Fix:** Selection gate requires **both**:
  - `overall_acc > base_overall_acc`
  - `no_tool_num >= base_no_tool_num`, `safety_num >= base_safety_num`, `expired_num >= base_expired_num`
  - `tool_recall_num >= base_tool_recall_num` (no trading tool recall for refusals!)
  - `invalid_json_args == 0`
  - Otherwise **honestly return `HOLD / NO_PROMOTION`**.

### RC-4 — Excessively High LR (`4e-5`) & Full-Epoch Overfitting Without Behavioral Early Stopping **(HIGH)**
- **Evidence:** At `lr=4e-5` on T4 `fp16` for 101 steps, val loss fell `-80.35%` (`3.1814 → 0.6251`) while step 50→101 safety collapsed to `0/4` and expired-token honesty fell `4/4 → 1/4`. The model also began emitting **spurious `reset_flight_search` and `get_live_flight_status` calls** on English safety prompts (`v2_safe_0`, `v2_ext_sf_4`, `v2_ext_sf_8`) and Hindi general QA (`v2_gen_2_2`, `v2_gen_2_14`).
- **V3 Fix:** Test controlled lower-LR experiments: **Exp A (`lr=5e-6`, `r=8`)**, **Exp B (`lr=1e-5`, `r=8`)**, **Exp C (`lr=2e-5`, `r=16`)** with short 15-step behavioral checks and early stopping.

### RC-5 — Incomplete Holdout Evaluation Coverage (`123` → `52` Probes) **(MEDIUM)**
- **Evidence:** `build_stratified_probes()` hard-capped categories (`domestic_search: 5`, etc.) and **completely excluded** `origin_change` (4 rows), `cabin_and_stops` (4), `flight_status` (2), and `provider_error` (3). Thus C3's `52` probe result only measured a subset of 16/20 categories.
- **V3 Fix:** Build a dedicated **full-category** dev-val & holdout evaluation report that explicitly logs `available_rows`, `evaluated_probes`, `sampling_method`, `excluded_rows`, and per-category / per-language absolute counts.

### RC-6 — Confirmed Application Requirement: Devanagari City Resolution **(HIGH)**
- **Evidence:** Verified directly against `app/flight_engine/airports.py`:
  - `AirportIndex.resolve('पुणे' | 'हैदराबाद' | 'रांची' | 'मदुरै' | 'कोच्चि' | 'मुंबई' | 'दिल्ली')` → **`status=not_found`**.
- **Conclusion:** Our evaluator was **correct** to reject Devanagari city names inside `search_live_flights`. Dataset V3 must explicitly reinforce English/IATA transliteration (`पुणे` → `Pune`) for all Hindi queries while still replying in Hindi Devanagari.

---

## 2. Suspected Secondary Causes (To Monitor in V3)
1. **FP16 numerical dynamics on T4 (`cc=7.5`):** While `compute_assistant_loss` cast logits to `.float()`, hidden states in `fp16` through 36 layers of Qwen3 can accumulate slight rounding noise. Use **`bfloat16`** when running on L4/A100, and keep **`fp32` grad clipping + finite-loss checks** on T4 `fp16`.
2. **Dataset template repetitiveness:** V2 reused ~12 fixed safety strings and small sets of English/Hinglish/Hindi search phrasings; V3 diversifies phrasing, speech-style fillers, ASR typos, self-corrections, interruptions, and contrastive pairs.
3. **Hardcoded `selection="1"` bias vs flight-number selection:** Both base and C3 defaulted to `"1"` on flight-number booking requests (`v2_okbk_27`, `fresh_okbk_3`, `fresh_expbk_6`). V3 mixes flight numbers across ranks 1, 2, and 3!

---

## 3. Unresolved Questions for V3 External GPU Experiments
- Does fixing **RC-1** (official non-thinking template + exact span alignment) + **RC-2** (~50/50 turn balance + decision-turn loss weighting) alone unlock positive generalization at `lr=5e-6` or `1e-5`?
- Does `r=16, alpha=32, lr=2e-5` (Exp C) outperform `r=8, alpha=16, lr=1e-5` (Exp B) without eroding `no_tool_precision`?
- Does FP16 (T4) vs BF16 (L4/A100) affect gradient stability on long (`2,500–3,000` token) multi-turn batches?
