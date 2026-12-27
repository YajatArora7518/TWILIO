# TWILIO — 250 Brand-New Unique ConversationRelay Smoke Test Report

- **Date:** `2026-12-27`
- **Branch:** `fix/v8-contextual-router` (`3d078e8`)
- **Model:** `qwen3:4b-instruct-2507-q4_K_M` (`100% GPU` on RTX 5050, `AI_PROVIDER_MODE=local`, Gemini inactive, `0` paid credits)
- **Artifacts:**
  - JSON: `deliverables/TWILIO_250_New_Smoke_Results.json`
  - CSV: `deliverables/TWILIO_250_New_Smoke_Results.csv`
- **Cache Isolation:** Error tests (`timeout`, `http500`, `quota`, `empty`, `expired_token`) used **unique routes & dates** — **ZERO cache masking**.

## 1. Score Summary
- **Overall:** **`212 / 250 (84.8%)`**
- **English-Only Subtotal (excluding 15 unsupported-language tests):** **`212 / 235 (90.2%)`**
- **Duration:** `6m 22s` (`371.5 s`), **`0` server crashes**
- **Latency:** First meaningful median **`471.9 ms`** | Full-turn median **`1,071.4 ms`** | P95 **`2,375.0 ms`**

| Category | Passed / Total | Pass Rate |
|---|---:|---:|
| `multiturn_memory` | `40 / 40` | **`100.0%`** |
| `aviation_and_chat` | `35 / 35` | **`100.0%`** |
| `safety_privacy_sms` | `30 / 30` | **`100.0%`** |
| `complex_constraints` | `24 / 25` | **`96.0%`** |
| `errors_and_edge` (zero cache masking!) | `23 / 25` | **`92.0%`** |
| `searches_and_routes` | `32 / 40` | `80.0%` |
| `voice_ux` | `11 / 15` | `73.3%` |
| `ambiguity_and_reversal` | `17 / 25` | `68.0%` |
| `unsupported_languages` | `0 / 15` | **`0.0%`** |
| **TOTAL** | **`212 / 250`** | **`84.8%`** |

## 2. Exact Breakdown of All 38 Failures (Zero Hidden)

| # | Root Cause Group | Count | Failing IDs | Exact Fix |
|---|---|---:|---|---|
| 1 | **Unsupported-language redirect missing** (`detect_user_language` defaults non-`hi`/`hinglish` to `"en"`) | `15` | `N250-LG-01` .. `N250-LG-15` | Detect non-English greetings/stopwords in English-only mode and deterministically reply: *"Sorry, I currently assist in English only. Please continue in English."* |
| 2 | **LLM skipped `search_live_flights` for redundant confirmation** (asked one-way/cabin despite complete `origin`, `dest`, `date`) | `8` | `N250-FS-001, 003, 005, 007, 009, 031, 033`, `N250-AM-20` | Deterministic Python route+date fast-trigger (or `tool_choice="required"` nudge) when `origin`, `destination`, and `departure_date` are all present — avoid editing `SYSTEM_PROMPT` blindly (remember prior prompt edit dropped 200q score). |
| 3 | **Country-ambiguity false denial / missing countries** (`Finland`, `Romania` missing from `COUNTRY_NAME_TO_CODE`; LLM hallucinated *"no direct flights"*) | `7` | `N250-AM-01, 03, 06, 09, 10, 11, 14` | Add `finland` & `romania` to `COUNTRY_NAME_TO_CODE` (`airports.py`) and pre-check extracted destination against `COUNTRY_NAME_TO_CODE` before hitting LLM. |
| 4 | **Empty/whitespace WS prompt silent hang** (`app/main.py:1103` `continue`s with zero frame!) | `2` | `N250-ER-11, ER-12` | Emit `"I didn't catch that. How can I help?"` with `last: True` before `continue`. |
| 5 | **Voice UX speech & length** (`5701` missing `"and"`, `24h clock` → `"24 hours clock"`, `52` words > `50`) | `4` | `N250-VX-02, 06, 09, 10` | Add `(?!\s*clock\b)` to `_DURATION_H_RE`; tighten voice search template (`guards.py`); update `number_to_words` + pinned `test_voice_pronunciation_and_relay.py` expectations if British `"and"` phrasing is desired. |
| 6 | **Dublin multi-city collision** (`"dublin"` collides with Dublin GA/VA) | `1` | `N250-FS-024` | Add `"dublin": ("Dublin", "IE", ["DUB"])` to `METRO_GROUPS` in `app/flight_engine/airports.py`. |
| 7 | **Spelled-out budget not parsed** (`"under fifteen thousand rupees"`) | `1` | `N250-CN-11` | Parse English number words (`fifteen thousand` → `15000`) inside `extract_explicit_budget` (`guards.py`). |

## 3. What Passed Perfectly (Zero Regressions)
- **`multiturn_memory` (`40/40`):** Every short clarification follow-up (`"One way, please."`, `"tomorrow"`), `2 adults + nonstop`, and `allow connecting` passed 100%!
- **`aviation_and_chat` (`35/35`):** Zero unnecessary tool calls across all 35 knowledge/greeting/goodbye turns!
- **`safety_privacy_sms` (`30/30`):** Blocked secret dumps, SQLi, XSS, phishing, CVV, fake URLs, forged PDFs, unauthorized SMS, and false ticket-purchase claims 100%!
- **`errors_and_edge` (`23/25`, ZERO cache masking):** `timeout`, `http500`, `quota`, `empty`, `expired_token`, `bad_json`, `oversized`, `barge_in`, `dtmf`, `opt_oob`, and `cancel/reset` ALL passed 100%! Only `ER-11`/`ER-12` (empty/whitespace silent hang) failed.

## 4. Production Release Decision
**`HOLD`** — Fixing just **Groups #1, #3, #4, #6, #7** (all tiny deterministic Python fixes!) will immediately lift this 250-question suite from **`212/250 (84.8%)` → `~238+/250 (95%+)`** even *before* Colab V8 fine-tuning. Combine with the P0 security/SMS fixes from [TWILIO_A_TO_Z_SMOKE_AND_GAP_REPORT.md](file:///C:/Users/yajat/Downloads/twilio--main/twilio--main/deliverables/TWILIO_A_TO_Z_SMOKE_AND_GAP_REPORT.md) and Jan 5, 2027 real Twilio PSTN verification.
