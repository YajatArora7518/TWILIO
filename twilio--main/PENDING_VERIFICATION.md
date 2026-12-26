# Pending Real-World Verification Checklist

**Project Status:** **Local Hardened Development — `PASS` | Final Production Telephony Release — `HOLD` (Pending Real-World Twilio Verification)**  
**Updated Date:** **2026-12-26**  
**Planned Resume Date:** **On or after January 5, 2027** (once Twilio credits are available and user approves)  
**Branch:** `fix/conversation-runtime` (verified fixes committed & pushed; **`main` not modified**)

---

## Completed & Verified Locally (Zero Twilio Spend)

- **Automated Regression Suite:** **`311 / 311 PASS`** in `21.63s` (`277` prior + `34` voice pronunciation, streaming buffer, deterministic voice render, barge-in & relay recovery tests)
- **Live Local Voice & Currency Pronunciation Audit (`reports/FINAL_PREPROD_VOICE_AUDIT.json`):** `₹5,700` → `"five thousand seven hundred rupees"`, `2h 15m` → `"2 hours and 15 minutes"`, `layover_warm` TTFT `72.0 ms` (`623.9 ms` total), `cheapest_voice_fastpath` `0.4 ms`, `search_voice` `891.2 ms`, barge-in cancel `True`, post-interrupt recovery `True`, session isolation `True` (`0` SerpApi/Twilio/Gemini credits)
- **RAM Attribution Audit:** Python app RSS stayed **`38.1–104.8 MB`** (`39.1 MB` final); high system RAM (`87.1%` used) came from desktop apps (`chrome` `4.38 GB`, `Memory Compression` `1.60 GB`, `Antigravity IDE` `1.45 GB`, `ChatGPT` `1.17 GB`)
- **Genuine 60-Minute Local Stability Soak Test:** **`PASS`** (`3,604.4s`, `1,077` turns, `0` errors, `0` secret leaks, `0` isolation violations, median `656.4 ms`, P95 `1,929.8 ms`, VRAM `3,124–3,128 MiB`, GPU temp `31–37 °C`, `0` SerpApi/Twilio/Gemini credits; see `reports/STABILITY_60MIN_REPORT.json`)
- **60-Case Application-Level Behavioral & 16-Turn Extended Suite:** `SEARCH 20/20`, `CLARIF 20/20`, `MEMORY 20/20`, round-trip `ok=True`, `EXTENDED 16/16` (live local `qwen3:4b-instruct-2507-q4_K_M`, mocked SerpApi, `0` credits; median `722.9 ms`, P95 `1,446.6 ms`)
- **Desktop & Mobile Visual Dashboard Verification (Headless Chrome CDP):** `1440×900` & `390×844`, `0` console errors, `0` network failures, `horizOverflow: false`, inline round-trip validation, London metro autocomplete, `Reset` verified; mobile badge wrap and truncated placeholders fixed
- **Clean GitHub Clone Install Check:** `git clone --depth 1` confirmed zero `.env` leaked, clean `pip install -r requirements.txt` succeeded, fresh-clone missing-DB bug fixed (`init_db(seed_demo=False)`)
- **P0/P1 Security Hardening:**
  - `_require_admin_access` (`ADMIN_API_TOKEN` Bearer/`X-Admin-Token`, or loopback-only `403` when unset) enforced on **all 13 sensitive endpoints**, including `/api/bookings`, `/api/sms-log`, `/api/engine/status`, `/api/flights*`, and `/api/serpapi/*`
  - PII phone masking & secret redaction verified on `/api/sms-log` and `/api/bookings`
  - Per-IP sliding-window rate limiting (`429` + `Retry-After`) verified on search, return-leg, booking-options, SMS, and SerpApi refresh
  - Twilio `/twiml` `X-Twilio-Signature` validation verified (strict mode + loopback fallback); fixed silent missing-`python-multipart` form-parsing bug using stdlib `urllib.parse.parse_qsl`
  - Dashboard `static/index.html` updated with `adminHeaders()` on `/api/flights`, `/api/bookings`, `/api/sms-log` and `data.message || data.detail` error display fallback
- **Local LLM Confirmation:** `AI_PROVIDER_MODE=local`, `default_provider=local`, `gemini_active=false`, `local_model=qwen3:4b-instruct-2507-q4_K_M` (`ollama list`: `0edcdef34593`, `2.5 GB`)
- **Reconciled Conversational Runtime Suite (130 Unique Cases — previously mislabeled "140-case"):**

| Category | Unique Cases | Verification Mode | Result |
|---|---:|---|---|
| `BASIC_20` | 20 | Routing + Live local Qwen3 WS E2E | `20/20` |
| `AVIATION_20` | 20 | Routing + Live local Qwen3 WS E2E (keyword check) | `20/20` |
| `SEARCH_20` | 20 | Deterministic intent routing only | `20/20` |
| `CLARIF_20` | 20 | Deterministic intent routing only | `20/20` |
| `MEMORY_20` | 20 | Deterministic intent routing only | `20/20` |
| `interruptions_10` | 10 | Live local Qwen3 WS E2E (5× DTMF `0` + 5× interrupt) | `10/10` |
| `invalid_inputs_10` | 10 | Live local Qwen3 WS E2E (malformed/oversized/unknown frames) | `10/10` |
| `provider_failures_10` | 10 | Unit / mocked `classify_runtime_error` | `10/10` |
| **Total Unique Suite Cases** | **130** | **60 live WS + 60 routing + 10 unit/mocked** | **130/130** |

  *Separately recorded (not counted in the 130):* `4/4` voice smoke turns (`cold start 4,301.1 ms`, warm layover `572.3 ms`), `5` natural multi-turn switching turns, `2` concurrent sessions, and `4` live SerpApi calls (`DEL→BOM` `57`, `DEL→BKK` `12`, `DEL↔DXB` `13` out / `10` ret / `14` booking options, `INR 34,155`). See `reports/FINAL_E2E_RUNTIME_VERIFICATION.json`.
- **SerpApi Account API & Live Quota:** `connected` (`Free Plan`, `31/250` used, `219` remaining, `12.4%`, masked key `fd8b...90be`, 60s shared cache; `0` flight-search credits spent during this hardening pass)
- **Twilio Credentials Verified (Read-Only, $0):** `GET Account.json` returned `HTTP 200 OK | status=active | type=Trial` (previous `HTTP 401` resolved)
- **Demo Data Purged & Training Artifacts Preserved:** `data/flights.db` empty by default; V4/V5/V6 training ZIPs and backups intact under `model-training/exports/`

---

## Final Real-World Verification Checklist (On or After January 5, 2027)

### 0. Pre-Flight Production Security & Host Config (Do Before Turning On Calls)
- [ ] Generate and set a strong `ADMIN_API_TOKEN` in `.env`
- [ ] Set `TWILIO_VALIDATE_SIGNATURE=true` in `.env`
- [ ] Configure a public HTTPS tunnel/domain and set `PUBLIC_BASE_URL=https://<your-domain>` in `.env`
- [ ] Set `TRUST_PROXY_HEADERS=true` **only** if running behind a trusted reverse proxy (keep `TRUSTED_PROXY_IPS` tightly scoped, e.g. `127.0.0.1,::1`)
- [ ] Set `ALLOWED_ORIGINS` if accessing the dashboard from a custom origin
- [ ] Confirm `AI_PROVIDER_MODE=local` and `LOCAL_LLM_MODEL=qwen3:4b-instruct-2507-q4_K_M` (`gemini_active: false`)
- [ ] Confirm rate limits (`RATE_LIMIT_SEARCH_PER_MIN=20`, `RATE_LIMIT_SMS_PER_MIN=5`, `RATE_LIMIT_REFRESH_PER_MIN=10`, `WS_MAX_MSGS_PER_MIN=60`) are active
- [ ] Close heavy idle desktop apps (Chrome tabs, ChatGPT, Steam) if running on the 16 GB laptop host so free RAM stays >4 GB alongside Ollama

### 1. Real Twilio Voice Calls (ConversationRelay PSTN)
- [ ] Point Twilio phone number Voice webhook (`POST`) to `<PUBLIC_BASE_URL>/twiml`
- [ ] Verify signed Twilio webhook returns `HTTP 200` with `<ConversationRelay url="wss://<domain>/ws?ticket=...">`
- [ ] Verify unsigned/spoofed external `POST /twiml` returns `HTTP 403` and direct unauthenticated `wss://<domain>/ws` closes with `1008`
- [ ] Place an inbound test call and confirm welcome greeting plays clearly
- [ ] Test natural conversation (`"Hi"`, `"What is a layover?"`, `"What can you help me with?"`) — verify clear TTS word spacing and zero errors
- [ ] Verify live price & duration pronunciation over Twilio TTS (e.g. `₹5,700` spoken as `"five thousand seven hundred rupees"`, `2h 15m` spoken as `"2 hours and 15 minutes"`)
- [ ] Test barge-in / mid-sentence interruption and confirm graceful cancellation without `NameError` or stale `"these flights"` references
- [ ] Test DTMF `0` (before and after search) and DTMF `1`–`3` (selecting a live flight option)
- [ ] Test end-to-end live One-Way & Round-Trip flight searches over voice, including `Cancel` / `Reset` and post-reset follow-up (`"Which was cheapest?"` must NOT quote earlier fares)

### 2. Real SMS Delivery (Single Consented Test)
- [ ] Send **one** consented SMS handoff test (`POST /api/flights/send-sms` with `consent: true` and admin token) after explicit user approval
- [ ] Confirm SMS arrives containing verified `/book/{handoff_id}` link and `"NOT a confirmed reservation"` disclaimer
- [ ] Confirm `GET /api/sms-log` (with admin token) records delivery mode, masks recipient phone, and leaks no secrets

### 3. Complete End-to-End Booking Verification
- [ ] Walk a real One-Way booking handoff (`Search → Select → Booking Options → /book/{id}`)
- [ ] Walk a real Round-Trip booking handoff (`Search → Select Outbound → Select Return → Booking Options → /book/{id}`)
- [ ] Confirm fare revalidation warning displays if provider price changes
- [ ] Confirm handoff expires cleanly (`HTTP 410`) after TTL and never auto-purchases tickets

### 4. Manual Browser Visual Inspection (Chrome Desktop & Mobile)
- [ ] Open `http://127.0.0.1:8000/` in Chrome (automated browser check was blocked because Chrome remote debugging / `DevToolsActivePort` was disabled)
- [ ] Visually confirm `One Way` / `Round Trip` toggle, airport autocomplete dropdown, popular route chips, `Reset`, empty/loading/error states, live results table, booking drawer, `ADMIN_API_TOKEN` prompt on `401`, and SerpApi Account Monitor
- [ ] Confirm zero uncaught JS console errors and clean mobile-width layout

---

## Hold Rules Active Until January 5, 2027

- No paid Twilio calls or SMS without explicit user approval
- No unnecessary SerpApi flight searches
- No new features or architectural changes
- No model training runs; preserve V4/V5/V6 artifacts
- No merges into `main` until all real-world gates pass and user approves
- No exposure of `.env` or API credentials
