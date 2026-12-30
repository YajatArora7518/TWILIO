# SkyLine — Remaining Limitations & Open Gaps

## Evaluation Block (Honest Disclosure)
- **Live Fresh-500 & 20x25-Turn LLM Evaluations NOT Executed:** Ollama (`http://127.0.0.1:11434`) was not running during this session, and host RAM had only `1.79 GB free / 15.31 GB total`. Running `qwen3:4b-instruct-2507-q4_K_M` live for 500 conversations + 20×25-turn sessions was deferred rather than fabricating synthetic scores or risking OOM thrashing.
- **No fabricated results:** `SKYLINE_FRESH_500_RESULTS.json`, `SKYLINE_FRESH_500_TRANSCRIPTS.jsonl`, `SKYLINE_LONG_CONTEXT_RESULTS.json`, and `SKYLINE_PERFORMANCE_BEFORE_AFTER.json` were intentionally **not** fabricated.

## Remaining Architectural & Functional Gaps
1. **Unified conversation pipeline:** `chat()`, `achat()`, and `achat_stream()` still diverge in tool gating, KB injection, and format contracts; refactor into one shared turn-prep helper.
2. **`DynamicContextBuilder`:** Built/compacted messages are still discarded in `VoiceSession.achat_stream()` (`llm.py:2039-2048`).
3. **`StructuredTripMemory` & `RecoveryManager`:** Still instantiated but not wired into validated runtime updates/retries.
4. **Origin-timezone date validation:** `FlightSearchRequest` still validates departure date against `APP_TIMEZONE` (`Asia/Kolkata`) instead of the origin airport's local timezone (`models.py:224-228`).
5. **`guards.py` compound parsing:** Currency hijack on bare codes, return-leg time window overwriting outbound window, and Hindi/Hinglish strict budget (`se kam`/`ke neeche`) handling.
6. **`reasoning.py` `_parse_general_option()`:** Still needs guard against `"Option 1, 5000"` parsing `1` as price.
7. **`session.py` atomic updates:** `update_criteria()` mutates `partial_criteria` before `build_request()` validation.
8. **`tests/conftest.py`:** Add `autouse` isolation for `DB_PATH`, `handoff_store`, `live_board`, `rate_limiter`, `ws_ticket_store`, and `sms_log`.
9. **Stale `Downloads\` paths:** 7 legacy Python scripts in `twilio--main/scripts/` and 13 scripts in `model-training/` still hardcode `C:\Users\yajat\Downloads\twilio--main\...`.
10. **Root documentation drift:** `README.md`, `CHANGELOG.md`, `KNOWN_ISSUES.md`, `PENDING_VERIFICATION.md`, and `MODEL_ROLLBACK_AND_FREEZE.md` still describe `311` tests instead of `572`.
11. **V8 training scripts preserved:** `model-training/v8_en_only/scripts/train_v8_en_only.py` line 149 was updated locally to `including_emulation=False` (unstaged) to avoid T4 BF16 emulation; all V8 datasets, checkpoints, adapters, and `blind_holdout_PRIVATE/` remain untouched.
12. **Pending real-world verification (out of scope):** Real Twilio PSTN calls, STT/TTS latency, carrier SMS delivery, and A2P compliance remain on HOLD.
