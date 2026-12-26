# Changelog

All notable changes to the **SkyLine Voice AI Flight Assistant** are documented here.

## [Unreleased] — `fix/conversation-runtime`

- **Fixed barge-in cancellation crash (`app/llm.py`):** The 60-minute soak test's cancellation probe caught a real missing `import asyncio` causing `NameError` inside `except asyncio.CancelledError:` during mid-turn interruptions. Added `import asyncio` + regression test in `tests/test_behavioral_defect_fixes.py` (full suite now **`277 passed in 12.89s`**).
- **Completed genuine 60-minute local stability soak test (`reports/STABILITY_60MIN_REPORT.json`):** `3,604.4s` wall-clock (`60` samples), **`1,077` turns**, **`0` errors**, **`0` secret leaks**, **`0` session-isolation violations**, median **`656.4 ms`**, P95 **`1,929.8 ms`**, VRAM flat **`3,124–3,128 MiB`**, GPU temp **`31–37 °C`**, idle GPU **`0%`**, all fault probes green (`expired_token`, `quota_error`, `round_trip`, `cancel`, `unreachable_ollama`), `0` SerpApi/Twilio/Gemini credits.

### Security, Behavioral & Fresh-Install Hardening (Pre-Release Pass)
- **WebSocket & proxy security (`app/main.py`, `.env.example`):** Added `_authorize_websocket` (`ADMIN_API_TOKEN` Bearer/`X-Admin-Token`/`?token=`, loopback-only when unset, CSWSH `Origin` allowlist), single-use TTL-bound `_WsTicketStore` minted by validated `POST /twiml` (locks Twilio `CallSid`), per-connection WS message rate limiting (`WS_MAX_MSGS_PER_MIN=60`), trusted-proxy `_get_client_ip` (`TRUST_PROXY_HEADERS=false`, `TRUSTED_PROXY_IPS=127.0.0.1,::1`) preventing spoofed `X-Forwarded-For` bypasses, XML-escaped TwiML host construction, `X-Frame-Options: DENY`, reserved/malformed `session_id` rejection, SMS phone regex validation, and caller/secret redaction in WS logs. Added **`17`** regression tests (`tests/test_security_audit_fixes.py`).
- **Behavioral defect fixes (`app/llm.py`):** Caught by converting the 60 routing cases into real application-level tests (`scripts/eval_60_behavioral_and_extended.py`): (1) `select_return_flights` gracefully selects active one-way offers instead of failing with a round-trip error; (2) `CANCEL` intent deterministically clears `last_search_results` and session state; (3) `_clear_flight_state()` fences prior offer messages on `reset_flight_search` / `CANCEL` so stale fares never leak afterward; (4) `get_live_flight_status` rejects bare 3-letter airport codes (e.g. `JFK`) with a clarifying prompt. Added **`4`** regression tests (`tests/test_behavioral_defect_fixes.py`). Results: **`20/20` search, `20/20` clarification, `20/20` memory, round-trip `ok`, `16/16` extended conversation**.
- **Fresh-clone SQLite initialization (`app/main.py`, `app/flights.py`):** Caught by isolated clean GitHub clone install (`4/275` failed on missing `data/flights.db`). Now calls `init_db(seed_demo=False)` in FastAPI lifespan and gracefully initializes empty schema on missing-table `OperationalError` in `_read_db()` and `search_flights()` (zero demo rows seeded). Added `tests/test_clean_install_schema.py` — full suite now **`276 passed in 13.12s`**.
- **Desktop & mobile visual polish (`static/index.html`):** Fixed mobile badge wrapping on `OFFICIAL SERPAPI ACCOUNT API` (`flex-wrap`, `white-space: nowrap`) and shortened truncated desktop Origin/Destination placeholders (`City or IATA (e.g. DEL/BOM)`). Re-verified via isolated headless Chrome CDP on `1440×900` and `390×844` (`0` console errors, `0` network failures, `horizOverflow: false`).
- **Added 60-minute local stability harness:** `scripts/stability_60min.py` monitors latency, RAM, VRAM, GPU temp/util, RSS, cache/handoff size, errors, and 4-session isolation across `3600s` (0 SerpApi/Twilio/Gemini credits).

### Security & Production Hardening (P0/P1)
- **Complete endpoint authentication:** Extended `_require_admin_access` (`ADMIN_API_TOKEN` constant-time Bearer/`X-Admin-Token`, or loopback-only `403` when unset) to `GET /api/bookings`, `GET /api/sms-log`, `GET /api/engine/status`, and `GET /api/flights` (all `/api/serpapi/*` and `/api/flights/*` endpoints already protected).
- **PII & secret protection in `/api/sms-log`:** Masked recipient phone numbers (`_mask_phone`) and redacted any secrets in message bodies (`redact_secrets`) on shallow copies without mutating raw internal state.
- **Per-IP sliding-window rate limiting:** Added `_SlidingWindowRateLimiter` returning `429` with `Retry-After` on `/api/flights/search` (`RATE_LIMIT_SEARCH_PER_MIN=20`), `/api/flights/select-return`, `/api/flights/booking-options`, `/api/flights/send-sms` (`RATE_LIMIT_SMS_PER_MIN=5`), and `/api/serpapi/refresh` (`RATE_LIMIT_REFRESH_PER_MIN=10`).
- **Twilio webhook signature validation (`/twiml`):** Added `_validate_twilio_request` using `twilio.request_validator.RequestValidator` when `TWILIO_VALIDATE_SIGNATURE=true` (reconstructing URL from `PUBLIC_BASE_URL` or forwarded headers), failing closed (`403`) on missing/invalid signature or missing `TWILIO_AUTH_TOKEN`, and restricting to loopback when disabled locally.
- **Fixed silent form-parsing bug in `/twiml`:** Replaced `request.form()` (which silently failed because `python-multipart` is not installed) with stdlib `urllib.parse.parse_qsl` for `application/x-www-form-urlencoded` bodies so real Twilio webhook signatures validate cleanly with zero extra dependencies.
- **Dashboard auth & error polish (`static/index.html`):** Added `adminHeaders()` to `/api/flights`, `/api/bookings`, and `/api/sms-log` fetches with clean `401` handling, and fell back to `data.detail` (FastAPI `HTTPException`) alongside `data.message` across search, return-leg, and booking error banners.
- **Updated `.env.example`:** Added placeholders for `TWILIO_VALIDATE_SIGNATURE`, `RATE_LIMIT_SEARCH_PER_MIN`, `RATE_LIMIT_SMS_PER_MIN`, and `RATE_LIMIT_REFRESH_PER_MIN`.
- **Reconciled runtime suite counts:** Documented exact **130 unique cases** (`20` basic + `20` aviation + `20` search + `20` clarification + `20` memory + `10` interruptions + `10` invalid WS + `10` provider-failure classifiers), correcting the earlier "140-case" label.
- **New regression suite:** `tests/test_p1_production_hardening.py` (**`51` new tests**; full suite now **`254 passed in 11.15s`**).

### Fixed
- **Removed demo flights from production:** Purged 38 seeded/expired flights from `data/flights.db` (backup preserved locally, excluded from Git). Disabled automatic demo seeding in `app/seed.py` (`init_db()` defaults to `seed_demo=False`).
- **Removed silent mock flight-status fallback:** `app/flights.py::get_live_flight_status()` now returns an honest `unavailable` status instead of fabricated gate/terminal/delay data when `AVIATIONSTACK_API_KEY` is missing or fails.
- **Fixed stale results across browser refresh & tabs:** Upgraded `app/flight_engine/live_board.py` to a bounded LRU, session-scoped store with monotonic `generation` / `request_id` checks. Each dashboard load uses a fresh ephemeral `crypto.randomUUID()` session ID (never stored in `localStorage`/`sessionStorage`), preventing old results or late async responses from restoring after refresh or Reset.
- **Graceful Twilio SMS error handling:** `POST /api/flights/send-sms` now catches provider exceptions and returns a redacted `502 sms_provider_error` rather than an unhandled `500` error when Twilio credentials are inactive.

### Added
- **Official SerpApi Account API & live dashboard monitor** (`app/flight_engine/serpapi_monitor.py`): `GET /api/serpapi/status`, `GET /api/serpapi/usage`, `GET /api/serpapi/analytics`, `POST /api/serpapi/refresh` with shared 60-second caching, coalescing, `75% / 90% / 100%` quota warnings, masked API key, and separate local flight search analytics (`avg`/`P95` latency, cache hit %, credits saved, redacted recent activity).
- **Separate `One Way` (default) and `Round Trip` modes** in `static/index.html` and `POST /api/flights/search` (`return_date` hidden/stripped for one-way; required and validated for round-trip).
- **Round-trip return-leg & booking workflow:** `POST /api/flights/select-return` (uses provider `departure_token`), `POST /api/flights/booking-options` (returns verified `/book/{handoff_id}` handoff links with `is_confirmed_booking: false`), and optional consented `POST /api/flights/send-sms`.
- **Complete `Reset` button & backend endpoint** (`POST /api/flights/reset`): aborts pending requests via `AbortController`, clears UI and target session state with zero SerpApi credits, and preserves bookings, SMS logs, analytics, global caches, and active voice calls.
- **Zero-credit local airport autocomplete:** `AirportIndex.suggest()` and `GET /api/airports/suggest?q=...` powered by the local 7,964-airport index (cities, airport names, IATA codes, multi-airport metros).
- **Popular route shortcuts** (zero auto-credits until the user clicks Search) and explicit opt-in **`Sync voice searches`** toggle (unchecked by default so new tabs never expose another caller's search).
- **Admin protection:** `_require_admin_access` enforces constant-time `ADMIN_API_TOKEN` (`Authorization: Bearer` / `X-Admin-Token`) when configured, or loopback-only access (`403` for remote callers) when unset.

### Tests
- `tests/test_serpapi_dashboard.py` (`17` mocked tests)
- `tests/test_live_board_no_demo.py` (`7` mocked tests)
- `tests/test_p0_trip_reset_workflow.py` (`6` mocked tests)
- Full regression suite: **`180 passed in 8.20s`** (mocked transports, 0 credits).

## [v1.0.0] — Frozen Baseline (`main` @ `c77534d` → `0a2c244`)
- Local Qwen3 (`qwen3:4b-instruct-2507-q4_K_M`) + Ollama runtime, global SerpApi flight search engine, deterministic ranking/guards, SQLite booking handoffs, WebSocket ConversationRelay server, `150/150` baseline automated tests, and V3–V6 external GPU QLoRA preparation packages.
