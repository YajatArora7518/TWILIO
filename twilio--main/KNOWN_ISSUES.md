# Known Issues & Status Matrix

Last updated: **2026-12-26** (branch: `fix/conversation-runtime`)

## Status Summary

| Component | Status | Verification Basis |
|---|---|---|
| Global live flight search (SerpApi Google Flights) | **Implemented & Verified** | Live HTTP (`DEL → BOM`, `2027-01-20`, `54` real offers) + mocked tests |
| Official SerpApi Account API & quota monitor | **Implemented & Verified** | Live `/account.json` (`HTTP 200`, `20/250` used, `230` left, 60s cache) |
| Zero demo flights / no silent mock fallback | **Implemented & Verified** | `data/flights.db` purged (`38 → 0`), `init_db()` empty by default, pytest |
| Session-scoped `LiveFlightBoard`, Reset & Refresh fix | **Implemented & Verified** | `180/180` pytest + live HTTP tab-isolation & reset checks |
| One-Way / Round-Trip separation & return-leg API | **Implemented & Verified (Mocked)** | Full mocked workflow verified; live round-trip dashboard click test pending |
| Local airport autocomplete & popular route shortcuts | **Implemented & Verified** | Live `/api/airports/suggest` (`DEL`, `London` metro, 0 credits) |
| Booking handoff interstitial (`/book/{id}`) | **Implemented & Verified** | SQLite persistence, TTL purge, non-auto-purchasing disclaimer |
| Local Qwen3 (`qwen3:4b-instruct-2507-q4_K_M`) | **Preserved (Not Modified)** | Baseline v1.0 verified; Gemini remains inactive |
| Browser visual screenshots | **Pending / Tool Unavailable** | `chrome_devtools` MCP & `playwright` unavailable in agent session |
| Real Twilio voice calls & live SMS delivery | **Blocked / On Hold** | Configured Twilio Account SID returns `HTTP 401` (`auth account does not exist`) |
| V6-EN fine-tuned QLoRA GPU training | **Prepared, Not Started** | CPU-verified Colab bundle ready; awaiting explicit approval for GPU run |

## Active Limitations & Known Issues

1. **Twilio SMS delivery returns `HTTP 401`:** The configured Twilio SID in `.env` is inactive/non-existent. `POST /api/flights/send-sms` catches the error cleanly and returns a redacted `502 sms_provider_error` without pretending the message was sent.
2. **Legacy read endpoints require auth before public hosting:** SerpApi monitoring and live-flight mutation endpoints (`/api/serpapi/*`, `/api/flights/search`, `/api/flights/select-return`, `/api/flights/booking-options`, `/api/flights/reset`, `/api/flights/send-sms`) enforce `ADMIN_API_TOKEN` or loopback-only access. Before exposing the server publicly, also protect `/api/bookings` and `/api/sms-log` behind auth middleware and configure HTTPS `PUBLIC_BASE_URL`.
3. **In-memory analytics & session board:** Local flight analytics (`GET /api/serpapi/analytics`) and `LiveFlightBoard` reset on server restart by design (so stale/expired flight offers never persist). Bookings and booking handoffs persist in SQLite.
4. **External checkout intentionally unautomated:** `/book/{id}` stops at a user-clicked handoff link/form and never submits external payment or checkout forms.
5. **No automated browser screenshots in this session:** Verified via full pytest suite (`180/180`) and live HTTP requests against `http://127.0.0.1:8000`; manual visual verification in Chrome is recommended.
6. **Upstream SerpApi billing counter lag:** `/account.json` usage updates asynchronously and can take a few seconds to reflect a fresh live search.
