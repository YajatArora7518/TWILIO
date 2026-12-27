# Root Cause Analysis — Phases 2–8

## 1. Phase 1 Residual Failures (`PC-14`, `PC-15`)

- **Root Cause (`PC-14`):** `Hypothetical: 3 travelers, total budget 15000 incl 300/traveler fees, max 1 stop...` required the 4B local model to simultaneously compute `(base + 300) × 3`, filter `stops <= 1`, check `total <= 15000`, and emit `Final answer: X`. It lacked an explicit `"letter only"` phrase so `_try_hypothetical_flight_choice` skipped it, and the model exhausted both `768` and `1,024` tokens (`1,792` tokens, `20,788.8 ms`).
- **Root Cause (`PC-15`):** `Hypothetical: max 2 stops, max 180m, fastest under or at 7000...` again bypassed the rigid template parser and went to the 4B model, which emitted a valid format (`505` tokens) but confused the inclusive boundary `<= 7000` (picking `A: 6900 / 175m` instead of `C: 7000 / 160m`).
- **Generalized Fix (`3bbec32`):** Implemented `evaluate_hypothetical_flights` + `_try_general_flight_choice` using exact `Decimal` math, supporting arbitrary traveler counts, per-passenger & per-booking fees, strict `<` vs inclusive `<=` for both budget and duration, stop limits, fastest/cheapest objectives, deterministic tie-breaking, no-eligible detection, and mixed-currency refusal.

## 2. Missing Deterministic Guard Categories

- **Calendar & UTC Range Crashes (`2027-02-29`, `UTC+25:00`):** Absent in `6b21caf`'s `app/reasoning.py`; ported `_parse_iso_date_safe`, `_parse_utc_tz_safe`, and `_try_temporal_query` from `39f5d81`.
- **Negative Fractional Powers (`(-1)^0.5`) & Unicode Operators (`⋅`, `–`, `—`):** `_Parser` rejected fractional exponents uniformly without distinguishing real-number domain errors, and normalized only `×`, `÷`, `−`. Both fixed.
- **JSON Itinerary Optimization:** Absent in `6b21caf`; ported `ItineraryCandidate` + `_try_itinerary_json` using structural `JSONDecoder.raw_decode`, refusing negative/fractional/non-finite fields, refusing mixed currencies without FX rates, and never defaulting missing `airport_change` to `False`.

## 3. Defects Caught During Our Own Implementation & Dev Stress Test

- **`int.is_finite()` AttributeError:** Caught immediately by `test_no_eligible_and_tie_breaking` (passing `duration_min=150` as `int`). Fixed by coercing `base_price` and `duration_min` through `_to_finite_decimal()`.
- **`DS-HU-02` (`"Explain what a nonstop flight is."`):** `_try_known_aviation_definition` regex didn't allow `"explain what ... is"`. Generalized the pattern; `250/250` passed afterward.
- **Test-Generator Clock Formatting Bug:** Initial `run_dev_stress_250.py` produced invalid strings like `13:00 PM` and `13:30 AM`; corrected to a proper `_fmt12()` helper.

## 4. Latency Regressions (Phase 3)

- **Unbounded Streaming Degeneration:** Previously `_has_repetition_loop()` ran only *after* streaming completed, letting loops burn all `768` tokens. Now checked every 12 streamed chunks starting at 24 chunks to abort early (`stream_finish_reason = "repetition_loop"`).
- **Fixed `25.0s` Retry Timeout:** Replaced in `app/llm.py` with an elapsed-time-aware deadline (`CHOICE_RETRY_DEADLINE_S`, default `12.0s`, remaining timeout clamped to `[2.0s, 15.0s]`).
- **Early Deterministic Routing:** Moving `PC-14`/`PC-15`-class constraint math, temporal validation, and JSON itinerary optimization into deterministic Python reduced latency on those turns from **3–20.8 seconds** down to **0.23 ms median / 0.64 ms P95**.
