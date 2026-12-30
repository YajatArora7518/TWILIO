# SkyLine — Security Verification Summary

## Verified Controls (Active on `fix/a-to-z-gap-closure`)
- **URL validation (`app/flight_engine/security.py`):** Rejects non-http(s) schemes, whitespace, embedded userinfo (`https://trusted@evil.com`), malformed ports, and loopback/private/link-local/reserved IPs by default (`allow_local=False`).
- **Booking URL grounding (`app/llm.py`):** `_verified_urls` is populated only from tool-serialized verified booking/handoff/fallback URLs and cleared on reset. Unverified URLs continue to be stripped by `ground_booking_urls()`.
- **SMS handoff origin validation (`app/main.py`):** Rejects mismatched `handoff_url` hosts (`invalid_handoff_origin`) and rebuilds the link server-side.
- **CSP hardening (`app/flight_engine/handoff.py`):** `form-action https:;` prevents plaintext HTTP downgrade on POST handoff forms.
- **External flight status TLS (`app/flights.py`):** AviationStack requests use `https://` exclusively (never plaintext `http://`).
- **Test coverage:** Verified in `tests/test_gap_closure_regressions.py` and `tests/test_security_audit_fixes.py`.

## Open Security Items (Not Yet Repaired)
1. Post-round-0 streaming in `VoiceSession.achat_stream()` still yields chunks before `_finalize_reply()` runs (`app/llm.py:2174-2240`).
2. `_validate_twilio_request` trusts `x-forwarded-proto` / `x-forwarded-host` without checking `TRUST_PROXY_HEADERS` (Twilio/proxy scope — deferred).
3. `_authorize_websocket` still accepts `?token=` query parameter (can leak `ADMIN_API_TOKEN` in URL/access logs).
4. `conversation_relay_ws` lacks an idle timeout on `websocket.receive_text()`.
5. `llm_router.py:_sanitize_error()` omits `TWILIO_AUTH_TOKEN`, `TWILIO_ACCOUNT_SID`, `ADMIN_API_TOKEN`, and `AVIATIONSTACK_API_KEY`.
6. No `SMS_ENABLED=true` feature flag / spend cap on `/api/flights/send-sms`.
7. `static/index.html` inline `onclick` handlers should be migrated to `data-*` attributes with delegated event listeners.
