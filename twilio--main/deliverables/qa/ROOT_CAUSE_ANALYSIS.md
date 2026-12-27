# Root Cause Analysis — QA Autonomous Repair

- **All 38 Iteration 1 failures** mapped cleanly to 7 generalized defects (zero hardcoded answers):
  1. `15` unsupported languages → fixed via deterministic `is_unsupported_language()` short-circuit (`0` LLM tokens).
  2. `8` redundant confirmations → fixed via broadened `_TRIP_TYPE_CLARIFY_RE` (preserving `_MISSING_CORE_FIELD_RE` protection).
  3. `7` country-ambiguity false denials → fixed via `"romania"` alias + deterministic `COUNTRY_NAME_TO_CODE` check on no-tool denial text.
  4. `4` voice UX defects → fixed `"hundred and"` phrasing (`5701`), `(?!\s*clock\b)` on `_DURATION_H_RE`, and shorter voice template.
  5. `2` empty/whitespace WS hangs → fixed by emitting concise prompt with `last: True`.
  6. `1` Dublin collision → added `"dublin": ("Dublin", "IE", ["DUB"])`.
  7. `1` spelled-out budget → added English number-word parser inside `extract_explicit_budget`.
- **2 remaining Iteration 2 items (`N250-AM-25`, `N250-ER-21`):** Transient `24–26s` GPU latency exceeded the harness's `22s` client timeout (not functional logic defects).
