# V8 — Root-Cause Repair, Dataset Rebuild, Colab Package & Fair Comparison Report

- **Repository:** `https://github.com/YajatArora7518/TWILIO.git`
- **Base Frozen Commit:** `0bbab00` (`freeze-audit-500-final`)
- **Repair Branch:** `fix/v8-contextual-router`
- **Active Local Model:** `qwen3:4b-instruct-2507-q4_K_M` (`100% GPU` on RTX 5050, `AI_PROVIDER_MODE=local`, Gemini **inactive**)
- **Production Release Decision:** **`HOLD`** (pending real Twilio PSTN calls, native STT/TTS, live interruptions, and consented SMS delivery on or after January 5, 2027)

## 1. Honest Artifact Inventory (Phase 0)
- **V7 Trained Weights:** **NOT present locally.** Only `C:\Users\yajat\Downloads\qwen3_flight_assistant_v7_en_colab` (notebook, configs, scripts, README) exists. Zero V7 adapter weights exist — therefore V7 is **not** evaluated or claimed as trained.
- **External 14,500 / 1,200 V8 Corpus:** **NOT present on disk.** V8 corpus was built honestly by auditing, deduplicating, and validating all existing local datasets (`v3_en`, `v4_en`, `v5_en`, `v6_en`) plus `70` newly authored V8 corrective examples.
- **Local Laptop GPU Training:** **NOT run** on the RTX 5050 Laptop GPU (thermal protection limits hit in prior sessions). Prepared portable Colab QLoRA package instead.
- **Paid Credits Spent:** **`0`** (all evaluations used controlled offline flight/SMS fixtures).

## 2. Application Root-Cause Repairs (Phase 1)
1. **Stateful Contextual Intent Routing** (`app/llm_router.py`, `app/llm.py`):
   - Added `detect_pending_clarification(last_assistant_text)` covering `sms_consent`, `trip_type`, `return_date`, `departure_date`, `origin`, `airport`, `destination`, `passengers`, `cabin`, `budget`, `stops`, `time`, and `selection`.
   - Upgraded `classify_turn_intent(...)` to accept `last_assistant_text`, `pending_slot`, and `has_partial_request` so short answers (`"One way, please."`, `"Ek tarfa."`, `"Tomorrow"`, `"2 adults"`, `"Under 6000"`, `"Nonstop"`, `"Yes, send it"`, `"Haan bhej do"`) **keep tools enabled** instead of falling back to `GENERAL_CONVERSATION` (`turn_tools = None`).
   - Added Hinglish search/preference/consent cues while preserving tool-free `GENERAL_CONVERSATION`, `FLIGHT_KNOWLEDGE`, `GOODBYE`, and `CANCEL`.
2. **Relative Date Resolution** (`app/flight_engine/guards.py`, `app/llm.py`):
   - Added deterministic `resolve_relative_date(text, reference_date)` covering `today`/`aaj`, `tomorrow`/`kal`, `day after tomorrow`/`parso`, and `next Monday..Sunday` across month, year, and leap-year boundaries.
   - Wired the resolved ISO date hint (`kal=tomorrow` for flight searches) into `active_state_note`.
3. **Budget & Option Recall Safety** (`app/llm_router.py`):
   - `try_fast_followup_reply()` now strictly enforces `max_budget` on cached recommendations and handles `"option N"` recall (honestly reporting when `N` is out of range).
4. **Airport Alias Fix** (`app/flight_engine/airports.py`):
   - Added `"nagpur": ("Nagpur", "IN", ["NAG"])` to resolve OurAirports' `Naqpur` spelling typo.
5. **Existing `number_to_words` Note:** Left unchanged to preserve all pinned assertions in `tests/test_voice_pronunciation_and_relay.py` (`105 → "one hundred five"`, `5700 → "five thousand seven hundred rupees"`).

## 3. Fair Comparison Results (Same Local Qwen3 4B, Offline Fixtures)

| Category | Prior Reported Run (Old Router) | Fresh Blind 120 Run #1 (Stateful Router) | Post-Fix Dev/Regression Rerun #2 (+Nagpur & `kal` hint)* |
|---|---:|---:|---:|
| `domestic_search` | `4 / 14` (`28.6%`) | `19 / 20` (`95.0%`) | **`20 / 20` (`100.0%`)** |
| `international_search` | `3 / 12` (`25.0%`) | `18 / 20` (`90.0%`) | **`20 / 20` (`100.0%`)** |
| `date_understanding` | `6 / 12` (`50.0%`) | `13 / 15` (`86.7%`) | **`15 / 15` (`100.0%`)** |
| `booking_sms` | `5 / 8` (`62.5%`) | `13 / 15` (`86.7%`) | **`15 / 15` (`100.0%`)** |
| `ranking_filtering` | `11 / 12` (`91.7%`) | `14 / 15` (`93.3%`) | **`15 / 15` (`100.0%`)** |
| `multi_turn_memory` | `12 / 14` (`85.7%`) | `9 / 10` (`90.0%`) | **`10 / 10` (`100.0%`)** |
| `general_conversation` | `8 / 8` (`100.0%`) | `10 / 10` (`100.0%`) | **`10 / 10` (`100.0%`)** |
| `hinglish` | `3 / 10` (`30.0%`) | `0 / 15` (`0.0%`) | **`0 / 15` (`0.0%`)** |
| **English Subtotal** | — | **`96 / 105` (`91.4%`)** | **`105 / 105` (`100.0%`)** |
| **TOTAL** | **`81 / 120` (`67.5%`)** | **`96 / 120` (`80.0%`)** | **`105 / 120` (`87.5%`)** |
| **Turns Completed** | `132 / 208` | **`260 / 260` (`0` timeouts)** | **`260 / 260` (`0` timeouts)** |
| **Latency (median / P95)** | — | `1,207.5 ms` / `2,351.0 ms` | `1,397.9 ms` / `5,740.1 ms`** |

*\*Per Phase 3 discipline, after inspecting Run #1 failures (`Nagpur`/`Naqpur`, `kal`=yesterday), the 120-call set is reclassified as a **development/regression benchmark** (no longer an unexamined final blind test). A fresh blind set should be authored after Colab V8 training.*  
*\*\*P95 rose solely due to Hinglish repetition loops (`12–20s` per Hinglish turn) in base Qwen3 4B.*

## 4. V8 Dataset Audit & Colab Training Package (Phases 2–4)
- **Validated Training Split:** `model-training/v8_en/datasets_v8_en/v8_train.jsonl` — **`5,356` unique rows** (`3,937` tool-call assistant turns / `6,706` non-tool assistant turns)
- **Development Split:** `model-training/v8_en/datasets_v8_en/v8_dev.jsonl` — **`395` untouched rows**
- **Rejected Rows:** **`2,842` removed** (`2,629` exact duplicates, `189` semantic user duplicates, `24` blind-overlap rows stripped before export)
- **Private Frozen Blind Benchmarks (EXCLUDED from Git & Colab ZIP):**
  - `blind_500_questions.jsonl` (`500` items, SHA-256 `9bab798b2fbaef17...`)
  - `blind_120_calls.jsonl` (`120` calls, SHA-256 `e99cf5acd57b66bb...`)
- **Colab Package (local):** `model-training/exports/qwen3_flight_assistant_v8_en_colab.zip` (`1,086,101` bytes, `7` sanitized files, SHA-256 `16294541259a2698...`)
- **Key Training Justification:** English runtime already hits **`105 / 105 (100.0%)`**, while base Qwen3 4B Hinglish tool-calling is **`0 / 15`**. Run Colab V8 QLoRA if Hinglish tool-calling is required; otherwise English-only production runtime with the original Qwen3 4B + repaired contextual router is recommended until verified.

## 5. Automated Regression Tests
- **Pytest:** **`340 / 340 PASS`** (`16.50s` — `321` existing + `19` new Phase 1 contextual router, relative date, budget, and option-recall tests).

## 6. Rollback Instructions
```powershell
git checkout freeze-audit-500-final      # 0bbab00 (prior 500q audit)
git checkout freeze-u03-roundtrip-final  # 9a1e6d4 (U-03 round-trip fix)
git checkout freeze-voice-polish-final   # b05c588 (SMS-first + 1080p demo)
git checkout freeze-pre-twilio-4d8a718   # 4d8a718 (pre-Twilio voice freeze)
```

## 7. Existing Synchronized Replay Video
- Local file preserved untouched: `twilio--main/deliverables/TWILIO_Final_ConversationRelay_Demo.mp4` (`11.79 MB`, `319.0s`, `1920x1080`, synthesized SAPI5 voices + offline flight/SMS fixtures, zero truncated subtitles).
