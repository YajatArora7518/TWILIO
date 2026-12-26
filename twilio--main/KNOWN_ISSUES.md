# Known Issues & Status Matrix

Last updated: **2026-12-26** (branch: `fix/conversation-runtime`)

## Status Summary

| Component | Status | Verification Basis |
|---|---|---|
| Global live flight search (SerpApi Google Flights) | **Implemented & Verified** | Live HTTP (`DEL → BOM` `57`, `DEL → BKK` `12`, `DEL ↔ DXB` `13/10`) + pytest |
| Official SerpApi Account API & quota monitor | **Implemented & Verified** | Live `/account.json` (`HTTP 200`, `31/250` used, `219` left, 60s cache) |
| Zero demo flights / no silent mock fallback | **Implemented & Verified** | `data/flights.db` purged (`38 → 0`), `init_db()` empty by default, pytest |
| Session-scoped `LiveFlightBoard`, Reset & Refresh fix | **Implemented & Verified** | `254/254` pytest + live HTTP tab-isolation & reset checks |
| One-Way / Round-Trip separation & return-leg API | **Implemented & Verified** | Live `DEL ↔ DXB` (`13` out / `10` ret / `14` booking options) + mocked pytest |
| Local airport autocomplete & popular route shortcuts | **Implemented & Verified** | Live `/api/airports/suggest` (`DEL`, `London` metro, 0 credits) |
| Booking handoff interstitial (`/book/{id}`) | **Implemented & Verified** | SQLite persistence, TTL purge, `is_confirmed_booking: false` disclaimer |
| Endpoint auth, WS auth, rate limiting & PII masking | **Implemented & Verified** | `ADMIN_API_TOKEN`, single-use `/twiml` WS tickets, CSWSH Origin, trusted proxy XFF, rate limits, PII masking (`68` security tests) |
| Twilio `/twiml` webhook signature validation | **Implemented & Verified (Mocked)** | `RequestValidator` + stdlib `parse_qsl` + XML escaping; live webhook pending Jan 5 |
| Twilio credentials (`Account.json`) | **Resolved (Read-Only HTTP 200)** | Previous `HTTP 401` resolved (`status=active`, `type=Trial`, $0 read-only check) |
| Local Qwen3 (`qwen3:4b-instruct-2507-q4_K_M`) | **Verified Sole Active LLM** | `AI_PROVIDER_MODE=local`, `gemini_active: false`, `ollama list` confirmed (`2.5 GB`) |
| 60-case behavioral & 16-turn extended suite | **Implemented & Verified** | `SEARCH 20/20`, `CLARIF 20/20`, `MEMORY 20/20`, round-trip `ok`, `EXTENDED 16/16` (0 SerpApi credits) |
| Desktop & mobile visual/interactive dashboard | **Verified (Headless Chrome CDP)** | `1440×900` & `390×844`: `0` console/network errors, `horizOverflow: false`, mobile badge & placeholder fixed |
| Clean GitHub clone install (`fix/conversation-runtime`) | **Verified (Fix Committed)** | `pip install -r requirements.txt` OK, `.env` absent, auto-DB-schema bug fixed (`276/276` pytest) |
| Voice pronunciation (currency, durations, streaming) | **Implemented & Verified** | `₹5,700` → `"five thousand seven hundred rupees"`, `2h 15m` → `"2 hours and 15 minutes"` across split stream & deterministic replies (`311/311` pytest + live local Qwen3 audit) |
| 60-minute local stability soak test | **Implemented & Verified** | `3,604.4s`, `1,077` turns, `0` errors/leaks/isolation violations, median `656.4 ms`, P95 `1,929.8 ms`, VRAM `3,124–3,128 MiB`, `31–37 °C` |
| Real Twilio PSTN calls & live SMS delivery | **On Hold (Jan 5, 2027)** | Deferred until Twilio credits become available & user approves |
| V6-EN fine-tuned QLoRA GPU training | **Prepared, Not Started** | V4/V5/V6 artifacts preserved under `model-training/exports/` |

## Active Limitations & Known Issues

1. **Real Twilio PSTN calls & live SMS delivery deferred:** Previous `HTTP 401` is resolved (`Account.json` returned `HTTP 200 OK`, `status=active`, `type=Trial`). No paid calls or SMS have been sent yet; final real-world verification is scheduled on or after **January 5, 2027**.
2. **`.env` hardening flags before public deployment:** `.env.example` documents `ADMIN_API_TOKEN` and `TWILIO_VALIDATE_SIGNATURE=true`. Set both (plus an HTTPS `PUBLIC_BASE_URL`) before exposing the server beyond `127.0.0.1` — `.env` was intentionally left untouched during local verification.
3. **In-memory analytics, rate limiter & session board:** Local flight analytics (`GET /api/serpapi/analytics`), per-IP rate-limit windows, and `LiveFlightBoard` reset on server restart by design (so stale/expired flight offers never persist). Bookings and booking handoffs persist in SQLite.
4. **External checkout intentionally unautomated:** `/book/{id}` stops at a user-clicked handoff link/form and never submits external payment or checkout forms.
5. **Automated browser screenshots unavailable in this session:** Attempting to connect the browser subagent failed (`DevToolsActivePort` ENOENT — Chrome remote debugging disabled). All interactive dashboard contracts, empty/loading/error states, and live HTTP responses were verified programmatically; manual visual review in Chrome is listed in [PENDING_VERIFICATION.md](PENDING_VERIFICATION.md).
6. **Runtime suite count correction:** Legacy scripts/reports referred to a "140-case suite"; the actual reconciled total is **130 unique test cases** (`20` basic + `20` aviation + `20` search + `20` clarification + `20` memory + `10` interruptions + `10` invalid WS + `10` provider-failure classifiers).
7. **Upstream SerpApi billing counter lag:** `/account.json` usage updates asynchronously and settled from `30/250` to `31/250` (`219` remaining) after the previous 4-call live verification run.
