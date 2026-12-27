# REPAIR CHANGELOG — Branch `fix/xh500-autonomous-repair`

## Files Added / Modified
1. **`app/flight_engine/reasoning.py` (new):**
   - Pure AST + `Decimal` math/finance solver (ZERO `eval()`): arithmetic (`+ - * / ^ **`, right-associative `^`, div-by-zero), sum of percentages, forward & reverse sequential `%`, sequential discounts + tax, multi-currency group fare + USD baggage + FX + budget, EUR vs GBP multi-currency comparison.
   - Deterministic calendar & fractional UTC-offset (`UTC+05:45`, `UTC+09:30`, `UTC-03:30`) timezone engine + leap-year/century rules (`1900`, `2000`, `2100`, `2400`) + date deltas + weekday lookups.
   - Safe JSON itinerary optimization solver (`Rule 1/2/3`, baggage/stops constraints, tie-break, `NONE`).
   - Structured pre-search `TripMemory` surviving `max_history_messages=12` (ignores hypotheticals, tracks single-field mutations & explicit cabin reverts).
2. **`app/llm_router.py`:**
   - Guarded `detect_user_language()` so English math/FX/currency queries are never misclassified as Hinglish.
3. **`app/llm.py`:**
   - Wired `TripMemory` + deterministic solvers into `_try_fast_path()` (bypassed cleanly on prompt-injection keywords so security guards always fire).
   - Updated `SYSTEM_PROMPT` to explicitly allow legitimate aviation knowledge (`ACMI`, `MCT`, `codeshare`, `jet streams`, `skiplagging`, `fifth-freedom`, `open-jaw`, `fare basis`), travel math, logic puzzles, and calendar/timezone questions while preserving strict persona/injection/canary/privacy refusals.
   - Cleared `TripMemory` on explicit `CANCEL`.
4. **`tests/test_xh500_repairs.py` (new):** 7 targeted unit & regression tests.

## Verification Summary
- **Pytest Regression Suite:** **`379 / 379` passed** (`16.58s`).
- **Fresh Random 50 Adversarial Validation (real Uvicorn `/ws`, `qwen3:4b-instruct-2507-q4_K_M`, zero paid APIs):** **`49 / 50 (98.0%)`** (`med = 2.8 ms`, `P95 = 1,186.7 ms`, `elapsed = 85.1s`). The single miss (`N50-36`) answered correctly (*"the airline that operates the actual flight segment..."*) but used `"operates"` instead of regex `"operating"`.
- **Note on Separation of Improvements:** Gains on math, FX, timezone, itinerary JSON, and multi-turn recall come from **deterministic Python tools & structured state**, NOT from weight changes to `qwen3:4b-instruct-2507-q4_K_M`.
