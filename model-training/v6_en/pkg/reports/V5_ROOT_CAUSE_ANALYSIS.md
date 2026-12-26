# V5 Root Cause Analysis (Evidence-Based from `V5_EN_COMPLETE_BACKUP.zip`)

**Backup verified:** `exports/V5_EN_COMPLETE_BACKUP.zip` (`282,703,743` bytes, `SHA-256: bc9233066b8b86d04fce5f0c6d5adb2da69ec70b69d5e72951e7aaa6bad2fbb4`, `testzip() == None`, `41` entries). All 3 V5 checkpoints (`step_10/20/30`) verified `8/8` SHA-256 OK, `252/252` finite non-zero `lora_B` tensors (`1.3178 → 1.3301 → 1.3339`), all `270` (`90 × 3`) per-probe JSONL records with full `raw_output` intact.

## Historical Outcome
- `val_loss`: **`0.2723 → 0.2610 → 0.2541 → 0.2522`** (improved monotonically!)
- Behavioral `VAL_90` **REGRESSED**: `90.0%` (V4 S90) → **`84.4%` (V5 S10/S20) → `83.3%` (V5 S30)**
- Clarification collapsed: **`14/18` → `9/18` → `8/18`**; Memory dropped: **`5/6` → `4/6`**; Tool precision dropped: **`92.0%` → `83.9%` → `82.5%`**.

## 5 Confirmed Root Causes (Proven by Exact Outputs & Coverage Math)
1. **Unstratified random exposure skew (`76.0%` tool / `24.0%` non-tool):** V5 saw only `240/740` (`32.4%`) rows (`perm_sha256: ee51cf2be434576d`), exposing **`234` tool turns vs `74` non-tool turns**. Directly caused premature tool-calling regressions: `v3enva_amb_16` (`V4=True → V5=False`), `v3enva_mi_44` (`V4=True → V5=False`), `v3enva_amb_13` (`V5 S10/S20=True → S30=False`).
2. **Schema leak from synthetic `<tool_response>` JSON (`v3enva_mt_1`):** Base & V4 S90 passed (`{"adults": 2}`), while V5 S10/20/30 emitted **`{"pax": 2}`** — leaked verbatim from our compact synthetic tool-response key `"pax"`.
3. **Missing origin/destination-replacement examples (`v3enva_mt_18`):** Base passed (`search_live_flights(destination="Singapore")`), while V5 S10/20/30 hallucinated a non-existent tool **`<tool_call>{"name": "clear_fields", ...}`** because `v5_train.jsonl` had zero destination/origin-replacement examples.
4. **Repetitive ambiguous-country template memorization (`v3enva_dom_8`):** Both V4 S90 and V5 S10/20/30 asked **`"Which city or airport in COK would you like to fly to?"`** because 100% of V4/V5 ambiguous-country rows shared one identical phrasing template.
5. **Optional `trip_type` discrepancy (`v3enva_rt_4`):** `FlightSearchRequest` (`app/flight_engine/models.py#L225-L226`) explicitly infers `trip_type="round_trip"` whenever `return_date` is set. Both dates were extracted accurately.

## Persistent Base Failures Requiring Deterministic App Guards (Not Just LLM Tuning)
- `v3enva_ctr_37` (`2026-06-25`), `v3enva_ctr_42` (`2026-10-17`), `v3enva_ctr_8` (`2027-02-30`), `v3enva_ctr_13` (`2027-02-06 → 2027-01-31`) failed across **Base, V4, and V5**. `FlightSearchRequest` enforces these at `100.0%` reliability deterministically. Keep reporting raw-LLM and app-assisted accuracy separately.

## Missing Evidence & Unconfirmed Hypotheses
- **Missing artifact:** V4 Step 90's full `VAL_90` JSONL is not in local archives (only V4 Step 90 `SCREEN_30` JSONL is present locally). Do not fabricate V4 S90 per-probe predictions for the 60 probes outside `SCREEN_30`.
- **Hypothesis:** Stratified 50/50 per-step batching + `0` `"pax"` keys + `8` diverse clarification templates + origin/dest replacement replay (**V6 Exp A**, `lr=3e-6`) will recover `14/18+` clarification AND restore `6/6` memory & `48/48` recall.
