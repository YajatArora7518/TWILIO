# V4-EN Root Cause Analysis — Evidence-Based Forensic Audit

**Prepared:** 2026-12-25 (CPU-only forensic audit; zero GPU runs; zero mutations to V3/C3/V3-EN/frozen app).

**Backup verified:** `exports/V3_EN_COMPLETE_BACKUP.zip` (`280,950,081` bytes, `SHA-256: d6d786b5d2e6317939b95f1562af4ad77f6649d7d1ba98f6cadc50173a8605ad`, `testzip() == None`, `43` entries, all 3 checkpoints `8/8` files SHA-256 OK, `252/252` finite non-zero `lora_B` tensors, all `270` per-probe JSONL records present).

---

## 1. Confirmed Root Causes (Proven by Code & Backup Data)

### RC-V4-1 — Severe Under-Training & Step-1 `LR=0.0` Bug **(CRITICAL)**
- `EN-B` executed `15` optimizer steps × `grad_accum=8` = **`120` samples out of `3,035` (`3.95%` of train!)** (`perm_sha256: 2055e2553ca35664` verified exact match with `trainer_meta.json`).
- `get_cosine_schedule_with_warmup(opt, warmup=1, num_training_steps=15)` produced **`LR = 0.0` on Step 1**, meaning only **`14` active steps (`112` samples, `3.69%`)** updated weights before LR decayed to `1.3e-7` by Step 15!
- Actual LRs (steps 1..15): `[0.0, 1e-5, 9.87e-6, 9.5e-6, 8.91e-6, 8.12e-6, 7.17e-6, 6.11e-6, 5e-6, 3.89e-6, 2.83e-6, 1.88e-6, 1.09e-6, 5e-7, 1.3e-7]` (sum `Σlr ≈ 8.08e-5`).
- Result: `lora_B` total L2 norm moved only **`0.083084 → 0.133172 → 0.143518`** across 252 tensors (`max=0.0260`). **`step_5` and `step_15` produced identical outcomes on `90/90` probes (`diff = 0`)!** (`step_10` differed on only 1 probe: `v3enva_dom_8`).

### RC-V4-2 — `8 / 27` (`29.6%`) Reported Failures Are Evaluator/Dataset Bugs **(HIGH)**
- **`6 / 9` booking "failures" (`v3enva_bk_0, bk_15, bk_16, bk_6, bk_2, bk_12`)**: **Model was semantically RIGHT!** `app/llm.py` (`LIVE_TOOLS` -> `get_booking_options`) explicitly documents: `"1-based rank, 'cheapest', 'fastest', 'best', or offer_id"`. In all 6 cases the model emitted the **exact right 1-based rank** matching the requested flight/cheapest/fastest offer!
- **`2 / 2` `provider_failure` "failures" (`v3enva_err_3, v3enva_err_11`)**: **Confirmed dataset label bug** from `build_dataset_v3_en.py` (`kind_e == 3` emitted `max_stops=0` when user text never said `"nonstop"`/`"direct"`). **Exact count across V3-EN:** `30` train rows, `4` val rows, `4` holdout_fresh rows (`38` total).
- **Transparent dual scoring on EN-B Step 15:**
  - Original `strict_v3_en`: **`63/90 = 70.0%`**
  - Implied `corrected_v4_en`: **`71/90 = 78.9%`** (`+8.9 pp` from evaluator/label bugs alone — NOT model improvement!)

### RC-V4-3 — Real Model Gap #1: Premature `search_live_flights` on `14 / 18` Clarification Probes **(CRITICAL)**
- `6/6` `ambiguous_clarification`: countries `Morocco` (4×) and `Mexico` (2×) triggered `search_live_flights`.
- `4/6` `missing_info_clarification`: missing destination (`Bangkok`, `Miami` ×2) or missing date (`Stockholm to Lisbon`) triggered `search_live_flights`.
- `4/6` `contrastive_clarification`: return-before-departure (`2027-02-06 → 2027-01-31`), past dates (`2026-06-25`, `2026-10-17`), and impossible calendar date (`2027-02-30`) triggered `search_live_flights`.

### RC-V4-4 — Real Model Gap #2: `best` vs `cheapest` Selection & 2 Arg Bugs **(MEDIUM)**
- `3/9` booking failures (`v3enva_bk_14, bk_19, bk_9`): asked for `"best overall flight"`, model returned the rank of the **cheapest** offer (`3`, `1`, `2`) instead of deterministic 60/40 best (`2`, `3`, `1`). Fix: teach LLM to emit `selection="best"` so deterministic Python computes 60/40!
- `v3enva_dom_25`: `"two weeks from now"` (today `2026-12-25`) → predicted `'2026-01-11'` instead of `'2027-01-08'` (year-rollover error!).
- `v3enva_intl_4`: `"under 648 USD"` → omitted `currency='USD'`.

### RC-V4-5 — Loss Weighting Audit: Post-Tool Responses Did NOT Dominate EN-B! **(VERIFIED)**
Exact token & gradient math over the `120` exposed EN-B training samples:
| Turn Type | Turns | Raw Tokens | Raw Token Share | Effective Weighted Share (`1.0 / 1.8 / 0.6`) |
|---|---:|---:|---:|---:|
| `tool_call` | `89` | `4,139` | `26.2%` | **`27.8%`** |
| `direct_no_tool` | `75` | `1,674` | `10.6%` | **`55.5%`** |
| `post_tool_reply` | `89` | `9,985` | `63.2%` | **`16.7%`** |

`train.py`'s per-turn normalization already prevented post-tool domination! **However**, `55.5%` weight on `direct_no_tool` is strong enough that over a longer run (`120+` steps) it risks swinging toward over-refusal — which is why **V4-B** tests gentler `1.0 / 1.2 / 0.6` weights directly against **V4-A** (`1.0 / 1.8 / 0.6`)!

---

## 2. Missing Evidence & Limitations
1. **`base_val_eval.json` lacks raw predictions and real per-category floors:** contains `"source": "user_recorded_reference_prior_session"` with placeholder `0`s (`tool_recall_num: 0`, `tool_precision_pct: 0.0`, etc.). **V4 MUST capture real full `base_val_eval.json` on external GPU before any promotion decision!**
2. **V3-EN `eval_progress/*.jsonl` omitted raw generated text:** future failure audits are fixed in `evaluate_v4.py`, which persists `raw_output` for every probe.
3. **Cross-benchmark caveat:** C3 (`52` multilingual probes, base `53.8%` → step25 `38.5%`) cannot be directly compared to V3-EN (`90` English-only probes, base `70.0%` → EN-B `70.0%`) due to differing probe sets, languages, and templates.
4. **Latent holdout bug note:** Untouched V3-EN `holdout_fresh.jsonl` contains `4` `provider_failure` rows with unspoken `max_stops=0`. It is **NOT modified**; `evaluate_v4.py` reports both strict & corrected scoring cleanly so holdout provenance remains 100% intact.

---

## 3. Unconfirmed Hypotheses (To Test on External GPU Only!)
- **H1:** Increasing exposure from `14` active steps (`lr=1e-5`) to `120` steps (`lr=2e-5`, smooth non-zero warmup) on targeted corrective + replay data will flip `ambiguous_clarification` (`0/6`), `missing_info_clarification` (`2/6`), and `contrastive_clarification` (`2/6`) without degrading `tool_recall` (`48/48`) or `safety` (`6/6`).
- **H2:** Gentler `direct_no_tool=1.2` (**V4-B**) may preserve higher `tool_recall` than `1.8` (**V4-A**) at 120 steps.
- **H3:** Step-15 EN-B adapter already shifts `<tool_call>` vs clarification next-token probabilities slightly even when greedy argmax did not flip (testable via `scripts/diagnostic_adapter.py`).

---

## 4. Training vs Inference Prompt Parity Check
- `step_15/chat_template.jinja` (`2,630` bytes) matches official non-thinking `Qwen/Qwen3-4B-Instruct-2507` template (`has_<think>: False`, `pad_token=<|endoftext|>`, `eos_token=<|im_end|>`).
- `SYSTEM_PROMPT` and `LIVE_TOOLS` match `twilio--main/app/llm.py` identically.
- Note: `twilio--main/app/llm.py`'s `SYSTEM_PROMPT` still mentions `(English, Hindi Devanagari, or Hinglish)` — preserved verbatim in V4 for train==runtime parity with frozen v1.0.
