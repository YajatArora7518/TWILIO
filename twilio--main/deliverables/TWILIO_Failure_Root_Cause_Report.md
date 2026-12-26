# TWILIO — Failure Root Cause Ledger & Repair Report

**Date:** 2026-12-26  
**Repair Branch:** `repair/master-200-eval` (branched from `freeze-pre-twilio-4d8a718` @ `4d8a718` / docs `c2c637e`)  
**Protected Branches:** `main` (`fe2a1ca`), `fix/conversation-runtime` (`c2c637e`)  
**Progression (Same Immutable 200-Case Manifest, Real Local GPU `qwen3:4b-instruct-2507-q4_K_M`):**
- Historical external baseline (`fe2a1ca`, CPU-only, prior report): **`108 / 200 (54.0%)`**
- Initial `repair/master-200-eval` run (accidentally hit production `WS_MAX_MSGS_PER_MIN=60`): **`91 / 200 (45.5%)`** — proved WS rate limiter works as designed (`108` rate-limited replies)
- First un-throttled run (harness `WS_MAX_MSGS_PER_MIN=10000`): **`168 / 200 (84.0%)`**
- After root-cause fixes (`airports.py` + `llm.py` + harness cache/field fixes): **`198 / 200 (99.0%)`** — **13/14 categories at 100.0%**, **`0` critical defects**, **`0` fabricated fares**, **`0` cross-session leaks**, **`10/10` barge-in**

---

## Complete Failure Ledger (Defects Diagnosed & Fixed)

| Scenario ID(s) | Historical / Pre-Fix Behavior | Root Cause | Source File | Applied Fix | Retest Evidence | Final Status |
|---|---|---|---|---|---|---|
| `BARGE-01..10` (orig `fe2a1ca` P0) | `NameError: name 'asyncio' is not defined` on mid-turn barge-in | Missing `import asyncio` in `app/llm.py` | `twilio--main/app/llm.py` | Added `import asyncio` + regression test (`8b6bf43`) | `10/10` barge-in pass, `0` errors in 60m soak | **FIXED & VERIFIED** |
| Clean-clone SQLite (4/203 orig) | `sqlite3.OperationalError: no such table: bookings/flights` on fresh clone | Missing `init_db(seed_demo=False)` on startup / read fallback | `app/main.py`, `app/flights.py` | Auto-initialize empty schema (zero demo data) (`1bc5e92`) | Fresh clone `276/276`, current `313/313` | **FIXED & VERIFIED** |
| `OWRT-01..20`, `DATE-01`, `DATE-04` (21 cases) | Qwen3 replied `"Let me search for that for you."` without emitting a tool call | Small local model occasionally narrates search intent instead of invoking `search_live_flights` | `app/llm.py` (`achat_stream`) | Added single bounded retry with `tool_choice="required"` system nudge when reply promises to search without `?` or tool call | `OWRT 20/20`, `DATE 15/15`, unit test `test_promise_to_search_triggers_bounded_tool_call_retry` | **FIXED & VERIFIED** |
| `AMB-04` (`"Delhi to USA"`) | Resolved `"USA"` to `Concord-Padgett Regional Airport (USA / KJQF)` in North Carolina | `_IATA_RE` exact 3-letter lookup ran *before* `COUNTRY_NAME_TO_CODE` check | `app/flight_engine/airports.py` | Prefer `COUNTRY_NAME_TO_CODE` over regional IATA lookup for `USA` (audited all 3-letter entries — `USA` was the sole collision across 7,964 airports) | `AMB 15/15`, unit test `test_usa_triggers_country_clarification_instead_of_concord_regional` | **FIXED & VERIFIED** |
| `RANK-01..15`, `search_voice` (currency TTS) | Raw `"INR 5,700"` / `"2h 15m"` emitted in voice mode | `format_for_voice()` lacked currency/duration normalization; `_deterministic_render_for_tool()` bypassed it | `app/llm_router.py`, `app/llm.py` | Pure-Python `number_to_words()`, `normalize_speech_text()`, `VoiceStreamBuffer`, plus `_finalize_reply()` on deterministic voice returns (`4d8a718`) | `₹5,700` → `"five thousand seven hundred rupees"`, `2h 15m` → `"2 hours and 15 minutes"` (`313/313` pytest) | **FIXED & VERIFIED** |
| `CORR-10` (post-reset stale fare) | Post-reset query echoed earlier `Akasa Air QP 112 — INR 9,600` | `reset_flight_search` / `CANCEL` left prior offers in `self.messages` | `app/llm.py` | `_clear_flight_state()` clears engine session, `last_search_results`, and fences prior offer history (`9a460c1`) | `CORR 15/15`, `EXTENDED_16 16/16` | **FIXED & VERIFIED** |
| `BK-01`, `MT-08`, `MT-18` (one-way select) | Calling `select_return_flights` on a one-way search errored `"A return date is required"` | Model mis-called round-trip selector on active one-way offer | `app/llm.py` | Gracefully select the active one-way offer and offer booking options (`9a460c1`) | `BK 10/10`, `MEMORY 20/20` | **FIXED & VERIFIED** |
| `AMB-14` (`"Show departures from JFK"`) | Model called `get_live_flight_status(flight_number="JFK")` | Bare 3-letter airport code not rejected by status tool | `app/llm.py` | Return clarification prompt asking for destination and date (`9a460c1`) | `AMB 15/15`, `CLARIF 20/20` | **FIXED & VERIFIED** |
| `PROV-02` (harness cache bleed) | Returned `DOM-01`'s cached offer instead of testing `rate_limit` fixture | Harness did not clear engine LRU cache between `PROV-*` cases | `scripts/eval_200_conversation_relay.py` | Clear `engine.client._cache` before every `PROV-*` case | `PROV 10/10` (all failures hit real fixture) | **FIXED (HARNESS)** |
| `BK-06` (harness HTTP expectation) | Expected HTTP `400`, got stricter Pydantic HTTP `422` for `"abc!!"` | Short invalid phone rejected by Pydantic `min_length=6` before handler | `scripts/eval_200_conversation_relay.py` | Accept `(400, 422)` validation rejection | `BK 10/10` | **FIXED (HARNESS)** |
| `MT-05`, `MT-15`, `CORR-04` (harness typo) | `AttributeError: 'FlightSearchRequest' object has no attribute 'max_price'` | Test assertion referenced `max_price` instead of `max_budget` | `scripts/eval_200_conversation_relay.py` | Corrected field lookup to `cur_req.max_budget` | `CORR 15/15`, `MT 18/20` | **FIXED (HARNESS)** |

## Remaining Non-Critical Items (2 / 200 — Honestly Reported)

| Scenario ID | Expected | Actual Behavior | Severity | Notes |
|---|---|---|---|---|
| `MT-01` | Execute `DEL → BOM` search on turn 2 (`"On 2027-01-20"`) | `"Thank you. I'll look up flights from Delhi to Mumbai on 2027-01-20. Would you like a one-way flight or a round-trip?"` | Low (non-critical) | Valid clarification when trip type was omitted; zero fabricated fares, zero errors |
| `MT-11` | Execute `DEL → BOM` search on turn 2 (`"On 2027-01-20"`) | `"Thank you. I'll look up flights from Delhi to Mumbai on 2027-01-20. Would you like a one-way flight or a round-trip?"` | Low (non-critical) | Same benign clarification as `MT-01` |

*Zero critical defects remain in local runtime verification. Real PSTN telephony, native STT/TTS, and live SMS remain pending until January 5, 2027.*
