# Changelog

All notable changes to the **SkyLine Voice AI Flight Assistant** are documented here.

## [Unreleased] — `fix/conversation-runtime`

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
