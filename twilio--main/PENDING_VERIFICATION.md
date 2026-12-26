# Pending Real-World Verification Checklist

**Project Status:** **Development Complete — Final Production Release Pending Real-World Twilio Verification**  
**Freeze Date:** **2026-12-26**  
**Planned Resume Date:** **On or after January 5, 2027** (once Twilio credits are available and user approves)  
**Branch / Checkpoint:** `fix/conversation-runtime` (local checkpoint created; **not pushed without explicit approval**)

---

## Completed & Verified Locally (Zero Twilio Spend)

- **Automated Regression Suite:** **`203 / 203 PASS`** (exceeds `180/180` baseline; mocked transports, `0` Twilio/SerpApi credits)
- **ConversationRelay Voice Smoke Test (local WS + live `qwen3:4b-instruct-2507-q4_K_M`):** **`4 / 4 PASS`** (word spacing fixed in voice streaming, `dtmf 0` empty-state fix verified, `<900 ms` warm aviation Q&A)
- **140-Case Conversational Runtime Checks:** Basic `20/20`, Aviation `20/20`, Search routing `20/20`, Clarification `20/20`, Memory `20/20`, Interruptions `10/10`, Invalid inputs `10/10`, Provider error classifier `8/8`
- **SerpApi Account API & Quota Monitor:** Live `/account.json` verified (`HTTP 200`, 60s shared cache, `75%/90%/100%` warnings, masked API key, zero secret leakage)
- **Demo Data Removal:** `data/flights.db` backed up locally (gitignored) and purged (`38 → 0` flights); `init_db()` defaults to empty schema
- **One-Way / Round-Trip, Reset, Session Isolation & Autocomplete:** Implemented and verified via pytest + live HTTP (`DEL → BOM`, `2027-01-20`, `54` real offers, zero-credit sort/filter/reset/autocomplete)
- **Twilio Credentials Verified (Read-Only, $0):** Updated Twilio credentials returned **`HTTP 200 OK | status=active | type=Trial`** on free read-only `GET Account.json` (previous `HTTP 401` resolved; **no paid calls or SMS sent during freeze**).
- **Final E2E Runtime Suite (clean server startup):** **`4/4`** smoke (true cold start `4,301.1 ms`, warm layover `572.3 ms`), **`140/140`** suite (`basic 20/20`, `aviation quality 20/20`, `search/clarif/memory routing 20/20 each`, `interruptions 10/10`, `invalid inputs 10/10`, `provider failures 10/10`), natural multi-turn switching, concurrent session isolation, and live SerpApi domestic (`57`), international (`12`), round-trip (`13` out / `10` ret), and booking handoff (`14` options, `INR 34,155`). See `reports/FINAL_E2E_RUNTIME_VERIFICATION.json`.

---

## Pending Real-World Tests (Resume On or After January 5, 2027)

### 1. Real Twilio Voice Calls (ConversationRelay PSTN)
- [ ] Configure public HTTPS tunnel/domain and set `PUBLIC_BASE_URL` in `.env`
- [ ] Point Twilio phone number Voice webhook (`POST /twiml`) to `<PUBLIC_BASE_URL>/twiml`
- [ ] Place an inbound test call and confirm welcome greeting plays clearly
- [ ] Test natural conversation (`"Hi"`, `"What is a layover?"`, `"What can you help me with?"`) — verify clear TTS word spacing and zero errors
- [ ] Test barge-in / mid-sentence interruption and confirm graceful cancellation without stale `"these flights"` references
- [ ] Test DTMF `0` (before and after search) and DTMF `1`–`3` (selecting a live flight option)
- [ ] Test end-to-end live One-Way & Round-Trip flight searches over voice

### 2. Real SMS Delivery
- [ ] Verify updated Twilio credentials succeed on a single consented SMS handoff test (`POST /api/flights/send-sms` with `consent: true`)
- [ ] Confirm SMS arrives containing verified `/book/{handoff_id}` link and explicit `"NOT a confirmed reservation"` disclaimer
- [ ] Confirm `/api/sms-log` records the real `twilio` delivery mode and SID safely

### 3. Complete End-to-End Booking Verification
- [ ] Walk a real One-Way booking handoff (`Search → Select → Booking Options → /book/{id}`)
- [ ] Walk a real Round-Trip booking handoff (`Search → Select Outbound → Select Return → Booking Options → /book/{id}`)
- [ ] Confirm fare revalidation warning displays if provider price changes
- [ ] Confirm handoff expires cleanly (`HTTP 410`) after TTL and never auto-purchases tickets

### 4. Browser Visual & Security Verification
- [ ] Manually inspect `http://127.0.0.1:8000/` in Chrome (desktop & mobile width) — note automated screenshots were skipped because `chrome_devtools` MCP and `playwright` were unavailable
- [ ] Visually confirm `One Way` / `Round Trip` toggle, airport autocomplete dropdown, popular route chips, `Reset`, live results table, booking drawer, and SerpApi Account Monitor
- [ ] Set a strong `ADMIN_API_TOKEN` in `.env` and also protect legacy read endpoints (`GET /api/bookings`, `GET /api/sms-log`) before any public deployment

---

## Freeze Rules Active Until January 5, 2027

- No paid Twilio calls or SMS
- No repeated Twilio retries
- No unnecessary SerpApi flight searches
- No new features or architectural changes
- No unapproved pushes to GitHub
- No exposure of `.env` or API credentials
