# SkyLine — A-to-Z Repair Report

- **Base checkpoint:** `9636bfc` (`fix/flight-domain-specialization`)
- **Rollback branch:** `checkpoint/pre-gap-closure-9636bfc`
- **Isolated development branch:** `fix/a-to-z-gap-closure`
- **Batch 1 commit:** `67e648a`
- **Batch 2 commit:** `b1bd684`
- **Baseline pytest:** `559 passed in 23.47s`
- **Post-repair pytest:** `572 passed` (`559` existing + `13` new gap-closure regression tests in `tests/test_gap_closure_regressions.py`)
- **Production-ready status:** **NO** (critical remaining architectural/live-eval items listed in `SKYLINE_REMAINING_LIMITATIONS.md`).

## Repaired Defects

| ID | Severity | File | Fix Applied |
|---|---|---|---|
| G-01 | Critical | `app/llm.py` | Populated `self._verified_urls` inside `_serialize_booking_result()` (direct GET URLs, handoff interstitials, leg links, fallback search URL) and cleared on `_clear_flight_state()` so `ground_booking_urls()` keeps legitimate links and still strips unverified URLs. |
| G-02 | High | `app/llm.py` | Replaced fake `"I've queued ... for SMS."` fast-path reply with an honest response stating no SMS was sent because no recipient phone number is linked. |
| G-03 | High | `app/flight_engine/client.py` | Bounded `_InflightCoalescer._results` with `OrderedDict(max_results=256)` to prevent unbounded RAM growth. |
| G-04 | High | `app/flight_engine/airports.py` | Fixed `GOA` collision: exact uppercase `GOA` resolves to Genoa (`["GOA"]`, Italy); `Goa` / `goa` city names resolve to `["GOI", "GOX"]` (India). Removed closed `"ataturk": "ISL"` nickname. |
| G-05 | High | `app/flight_engine/airports.py` | Hub nickname matcher now checks remaining prefix tokens against city/country/metro/name so `"Paris Heathrow"` / `"London Narita"` cannot silently hijack to `LHR` / `NRT`. |
| G-06 | High | `app/main.py` | `POST /api/flights/send-sms` validates `handoff_url` host against `PUBLIC_BASE_URL` (or `request.base_url`/loopback when unset) and rebuilds the link server-side. |
| G-07 | High | `app/flights.py`, `app/llm.py` | Upgraded AviationStack flight status URL from plaintext `http://` to `https://` only, and wrapped async `aexecute_tool()` call in `await asyncio.to_thread(...)`. |
| G-08 | High | `app/flight_engine/booking.py` | Separate-ticket pricing only sums leg prices when **all** present legs have positive numeric prices in compatible currencies; otherwise returns `None`. |
| G-09 | Medium | `app/flight_engine/security.py` | Hardened `is_safe_http_url()` to reject embedded credentials (userinfo), malformed ports, and loopback/private/link-local/reserved IPs unless `allow_local=True`. |
| G-10 | Medium | `app/flight_engine/handoff.py` | Tightened CSP `form-action https:;`, added `PRAGMA busy_timeout=5000;`, `PRAGMA auto_vacuum=INCREMENTAL;`, and `PRAGMA incremental_vacuum(32);`. |
| G-11 | Medium | `app/flight_engine/guards.py` | Re-validated booking and fallback URLs via `is_safe_http_url()` before emitting Markdown links in `format_deterministic_booking_reply()`. |
| G-12 | Medium | `app/flight_engine/ranking.py` | Replaced unsafe substring airline matching with exact/code/word-boundary matching ignoring generic tokens (`air`, `lines`, `airlines`, `airways`). |
| G-13 | Medium | `app/flight_engine/session.py` | Clearing `trip_type` also drops stale `return_date`; `select_offer()` prefers exact compact flight-number equality and bounded matching so `"6E 12"` cannot match `"6E 123"`. Imported missing `re`. |
| G-14 | Medium | `app/flight_engine/serpapi_monitor.py` | Added 20s negative-caching cooldown on Account API errors using `self._ttl`. |
| G-15 | Medium | `app/llm_router.py` | Fixed `_DATE_CUE_RE` so modal verb `"may"` is not treated as a date; extended `_PENDING_SPEECH_TAIL_RE` to hold split `https?://` fragments in `VoiceStreamBuffer`. |
| G-16 | Medium | `app/reasoning.py` | Added negative lookahead to budget regexes so `"at most 120 minutes"` is not misparsed as a monetary budget cap. |
| G-17 | Medium | `app/sms.py`, `app/main.py` | Added `_sms_log_lock` and `get_sms_log_snapshot()` for thread-safe SMS log reads. |
| G-18 | Medium | `app/main.py` | `api_flights_booking_options` now respects `PUBLIC_BASE_URL` when generating handoff URLs. |
| G-19 | Medium | `static/index.html` | Escaped `'` in `escapeHtml()`, added `try/catch` + button disable guard in `sendHandoffSms()`, and stopped 2s polling loop on HTTP 401. |
| G-20 | High | `tests/` | Replaced tautological `or True` assertions in `test_conversation_runtime_fixes.py` and `test_security_audit_fixes.py`; added 13 regression tests in `tests/test_gap_closure_regressions.py`. |
| G-21 | Medium | `scripts/run_qa_suite.ps1` | Replaced stale `Downloads\twilio--main\.venv` path with portable repo-relative `$PSScriptRoot` path. |

## Subagent Note
- ChatGPT Codex CLI (`codex-cli 0.180.0`, `gpt-6.2-sol`) hit the authenticated account's usage limit during the initial read-only audit (`try again at 2:45 PM`). Four parallel native `research` auditors completed the read-only code audit instead.
