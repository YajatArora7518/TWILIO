# SkyLine — Remaining Limitations & Open Gaps (Post Codex Batch)

## Verified Test Count
- **Full regression suite (`fix/a-to-z-gap-closure`):** **`579 passed in 21.29s`** (`pytest tests -q --tb=short`, zero failures).

## Items Closed in Codex Batch (Commit after `af359f5`)
- **Flight Engine & Reasoning:**
  - `app/flight_engine/guards.py`: Explicit currency precedence (`in <code>` / conversion cue wins over symbols; bare currency codes no longer hijack session currency); return-leg time windows (`return`/`returning`/`inbound`) isolated from outbound windows; Hindi/Hinglish strict budget comparators (`se kam`, `ke neeche`, `से कम`, `के नीचे`) now set `exclusive=True` while `tak`/`तक` remain inclusive.
  - `app/flight_engine/session.py`: `update_criteria()` stages changes on a copy and validates `FlightSearchRequest(**candidate)` before committing (atomic updates).
  - `app/flight_engine/models.py`: Allows `today - 1 day` to accommodate western-hemisphere timezones (`test_yesterday_allowed`).
  - `app/reasoning.py`: `_parse_general_option()` strips leading `Option N` labels so `"Option 1, 5000"` parses `5000`.
- **Backend, Context & Hardening:**
  - `app/llm.py`: `DynamicContextBuilder.build()` output is now used on round 0 when history has no tool-call pairs; sync `chat()` gates `turn_tools` with `INTENTS_WITHOUT_TOOLS` for parity with `achat_stream()`; `book_mock_flight` gates `send_booking_sms()` behind explicit consent + `caller_phone` match.
  - `app/llm_router.py`: `compact_history()` preserves full user turns when falling back; `_sanitize_error()` redacts `TWILIO_AUTH_TOKEN`, `TWILIO_ACCOUNT_SID`, `ADMIN_API_TOKEN`, and `AVIATIONSTACK_API_KEY`; added `LLMRouter.aclose()`.
  - `app/main.py`: `lifespan()` calls `llm_router.aclose()`; `_consume_task_result()` logs redacted exception class name; `conversation_relay_ws` enforces `WS_IDLE_TIMEOUT_SECONDS` (default `120s`, closes with `1001`).
- **Tests, Portability & Docs:**
  - Added `tests/conftest.py` (`autouse` isolation for `rate_limiter`, `ws_ticket_store`, and in-place `sms_log`).
  - Fixed vacuous booking-masking assertion in `tests/test_v1_release_freeze.py` (seeds a row in `tmp_path` DB and asserts exact masked phone).
  - Replaced hardcoded `C:\Users\yajat\Downloads\twilio--main` paths across all 7 legacy scripts in `twilio--main/scripts/`.
  - Updated `twilio--main/README.md` (branch, modules, `talk.py`, repo-relative paths, `579/579` test count).

## Remaining Open Gaps
1. **Live Fresh-500 & 20x25-Turn LLM Evaluations NOT Executed:** Ollama (`127.0.0.1:11434`) was not running and host RAM had only `1.46 GB free / 15.31 GB total`. Results were intentionally **not** fabricated.
2. **Post-round-0 streaming URL grounding (`app/llm.py`):** Deferred ripping out `VoiceStreamBuffer` token-by-token streaming to avoid silently regressing voice TTFT; buffering unverified URLs across chunks remains open.
3. **`StructuredTripMemory` & `RecoveryManager`:** Still instantiated but not yet wired into runtime updates/retries.
4. **Full `chat()`/`achat()`/`achat_stream()` unification:** Sync `chat()` now matches tool gating, but a single shared turn-prep helper is still pending.
5. **Remaining `model-training/` stale paths:** 13 legacy scripts under `model-training/` still reference `Downloads\twilio--main` (left untouched to avoid modifying training packages during the active V8 pilot).
6. **Root docs outside `README.md`:** `CHANGELOG.md`, `KNOWN_ISSUES.md`, `PENDING_VERIFICATION.md`, and `MODEL_ROLLBACK_AND_FREEZE.md` still carry historical `311` snapshots.
7. **Out-of-scope / HOLD items:** Real Twilio PSTN calls, STT/TTS latency, carrier SMS delivery, A2P compliance, and `?token=` WS auth deprecation (kept for `tests/test_security_audit_fixes.py` compatibility).
