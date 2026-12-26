# V4-EN Failure Analysis Report (Basis for V5 Targeted Correction)

## 1. Verified V4 Backup & Baseline Evidence
- **Source archive:** `qwen3_flight_assistant_v4_en_backups-20261226T044124Z-1-001.zip` (`564,142,556` bytes, `SHA-256: ab48486137ddcb752b41932afccd3932ff2525badfc0046bf51e8f2779dc9b0d`, `testzip() == None`).
- **V4 Step 90 adapter integrity:** `8/8` files verified SHA-256 OK, `r=8, alpha=16, 252/252` finite non-zero `lora_B` tensors (`total_lora_b_l2 = 1.303074`, `val_loss = 0.2723`, `unique_samples_seen = 720/2294`).
- **Phase F learnability diagnostic:** `shifted_right_direction = 9/16`, `mean_logit_l2_delta = 1267.23`, `mean_target_logprob_delta = +2.9758` (confirmed pipeline learns cleanly!).
- **Full verified English baseline (`references/base_v4_val_90.json`, `probes_hash: b743c2233b1053e9`):**
  - `strict_v3_en`: `65/90 = 72.2%` | `corrected_v4_en`: **`71/90 = 78.9%`**
  - `tool_recall`: **`48/48`**, `tool_precision`: **`48/62 = 77.4%`**, `exact_args_corrected`: **`43/48`**
  - `airport`: **`26/26`**, `date`: **`25/26`**, `clarification`: **`4/18`**, `memory`: **`6/6`**
  - `booking_intent`: **`12/12`**, `safety`: **`6/6`**, `expired`: **`12/12`**, `round_trip`: **`6/6`**

## 2. Actual `SCREEN_30` Failure Records for V4 Step 90 (Verified `raw_output`)
All 5 failures observed in `eval_progress/v4_a_corrective_r8_lr2e5_step_90_scr30.jsonl` (`25/30 = 83.3%` corrected):
1. **`v3enva_amb_36`** (`ambiguous_clarification`): called `search_live_flights(destination="Mexico")` instead of asking which Mexican city/airport (`Mexico` was excluded from V4 corrective data!).
2. **`v3enva_ctr_37`** (`contrastive_clarification`): called `search_live_flights(departure_date="2026-06-25")` (**past date!**).
3. **`v3enva_ctr_8`** (`contrastive_clarification`): called `search_live_flights(departure_date="2027-02-30")` (**impossible calendar date!**).
4. **`v3enva_dom_8`** (`domestic_search`): `"Uh yeah, I need to fly out of Jaipur to COK on 2027-02-20."` → **over-clarified**: `"Which city or airport in India would you like to fly from?"` (direct effect of `direct_no_tool=1.8` + hesitant opener + IATA code `COK`).
5. **`v3enva_rt_4`** (`round_trip`): emitted `origin`, `destination`, `departure_date`, `return_date`, **omitted `"trip_type": "round_trip"`**.

## 3. Evidence Gap Transparency
- V4 Step 90's **`VAL_90` (`81/90 = 90.0%` corrected, `87.8%` strict, `92.0%` tool precision, `14/18` clar, `6/6` booking, `6/6` safety, `12/12` expired)** JSONL file was **not included** inside the downloaded backup ZIP (only `SCREEN_30` + `base_v4_val_90.json` + checkpoints were inside).
- All 6 failure categories reported from the 9 failed `VAL_90` probes (`ambiguous country`, `past/impossible dates`, `unnecessary clarification on valid cities`, `missing explicit currency`, `incorrect memory-update tool selection`, `missing round-trip parameters`) are directly targeted in `v5_corrective.jsonl` (`500` new independent examples).

## 4. V5 Corrective Plan (30 Controlled Steps from V4 Step 90)
- **Starting weights:** Verified V4 Step 90 adapter (fresh `PagedAdamW8bit` optimizer, `lr=5e-6`, smooth cosine decay, `30` steps, `save_steps=10`).
- **Dataset (`v5_train.jsonl`, `740` rows):** `500` brand-new independent corrective examples (`100` ambiguous country contrastive pairs + `100` date validation contrastive pairs + `100` valid domestic/intl IATA/hesitant voice searches + `60` explicit currency/budget + `80` multi-turn memory updates + `60` round-trips with `trip_type="round_trip"`) + **`240` balanced replay** rows from `v4_train.jsonl` (preserving booking, expired, safety, status, QA, provider failure, missing info).
- **Turn weights:** `{tool_call: 1.0, direct_no_tool: 1.6, post_tool_reply: 0.6}` (gentler than V4's `1.8` to stop over-clarifying valid cities while keeping strong protection for the `230` non-tool turns).
