# Pending Real-World Twilio Verification (On or After January 5, 2027)

**Production Status:** **HOLD** — Do **not** merge into `main` or claim production readiness until every check below is executed on real Twilio infrastructure with explicit user approval.

## Scope NOT Verified Locally (Requires Real Telephony / External Services)
- Real PSTN inbound/outbound audio path & network jitter
- Twilio ConversationRelay native speech-to-text (STT) accuracy across accents & background noise
- Twilio native text-to-speech (TTS) voice quality & pronunciation (`₹5,700` → `"five thousand seven hundred rupees"`)
- Live PSTN barge-in latency & echo cancellation
- Real SMS carrier delivery, sender ID / A2P compliance, and opt-in receipt
- Live SerpApi Google Flights availability & fare revalidation during real voice calls
- Public HTTPS WSS deployment behind TLS + reverse proxy

## Pre-Flight Configuration Checklist
- [ ] Set strong `ADMIN_API_TOKEN` in `.env`
- [ ] Set `TWILIO_VALIDATE_SIGNATURE=true` in `.env`
- [ ] Configure public HTTPS domain/tunnel and set `PUBLIC_BASE_URL=https://<domain>`
- [ ] Set `TRUST_PROXY_HEADERS=true` **only** behind a trusted reverse proxy (`TRUSTED_PROXY_IPS` tightly scoped)
- [ ] Confirm `AI_PROVIDER_MODE=local`, `LOCAL_LLM_MODEL=qwen3:4b-instruct-2507-q4_K_M`, `gemini_active: false`
- [ ] Verify rate limits (`RATE_LIMIT_SEARCH_PER_MIN=20`, `RATE_LIMIT_SMS_PER_MIN=5`, `RATE_LIMIT_REFRESH_PER_MIN=10`, `WS_MAX_MSGS_PER_MIN=60`)
- [ ] Close heavy idle desktop apps if running on the 16 GB laptop host (>4 GB free RAM recommended alongside Ollama)

## Real-World Test Execution Plan
- [ ] Signed `POST /twiml` returns `HTTP 200` with `<ConversationRelay url="wss://<domain>/ws?ticket=...">`
- [ ] Unsigned `POST /twiml` returns `HTTP 403`; direct unauthenticated `wss://<domain>/ws` closes with code `1008`
- [ ] Inbound call greeting plays clearly with natural word spacing
- [ ] Flow 1 (Domestic): live `DEL → BOM` search, cheapest & nonstop preferences, live TTS currency pronunciation
- [ ] Flow 2 (International): `Delhi → Thailand` triggers country-to-city clarification, then `Bangkok` resolves `BKK/DMK`
- [ ] Flow 3 (Round-trip): live outbound + return selection + passenger count update preserving unchanged preferences
- [ ] Flow 4 (Barge-in & recovery): mid-sentence voice interruption cancels cleanly with zero `NameError`/stale frames, followed by valid DTMF `0`/`1–3` recovery
- [ ] `Cancel` / `Reset` followed by `"Which flight was cheapest?"` quotes **zero** stale prices
- [ ] Single **consented** SMS handoff test (`POST /api/flights/send-sms` with `consent: true`) arrives containing `/book/{handoff_id}` & `"NOT a confirmed reservation"` disclaimer; `GET /api/sms-log` masks phone number
- [ ] Verify `/book/{handoff_id}` expires cleanly (`HTTP 410`) after TTL and **never** purchases a ticket automatically
- [ ] Record actual end-to-end PSTN latencies and live SerpApi credit delta
