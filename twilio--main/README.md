# Local Flight Assistant v1.0

A local-first, conversational worldwide flight discovery assistant powered by **Qwen3 4B (`qwen3:4b-instruct-2507-q4_K_M`)** on Ollama and live **Google Flights via SerpApi**.

> **Current branch:** `fix/a-to-z-gap-closure` (**`579/579`** automated pytest tests passing — see Verification Summary below).
>
> **Previous Local Hardened Release — `PASS`** on `fix/conversation-runtime` with **`311/311`** automated tests passing, **`20/20` search, `20/20` clarification, `20/20` memory, round-trip `ok`, `16/16` extended conversation**, and a **60-minute soak test** with `1,077` turns and `0` errors. Local verification covered TTS currency and duration pronunciation, the desktop and mobile dashboard, and a clean GitHub clone. The sole local LLM was `qwen3:4b-instruct-2507-q4_K_M`.
>
> **Production Telephony Release — `HOLD`** pending real Twilio PSTN voice calls and live SMS delivery on or after **January 5, 2027**. See [CHANGELOG.md](CHANGELOG.md), [KNOWN_ISSUES.md](KNOWN_ISSUES.md), and [PENDING_VERIFICATION.md](PENDING_VERIFICATION.md).

## Architecture

```text
test_ws.py / WebSocket /ws
        │
        ▼
  app/main.py (FastAPI + security headers + /book/{id} SQLite handoff interstitial)
        │
        ▼
  app/llm.py (VoiceSession: deterministic guards, templates, fast-path, streaming) ◄── talk.py (direct terminal chat)
        │
        ├──► app/domain_policy.py   (domain classification, redirects, booking URL checks)
        ├──► app/memory.py          (structured trip memory and session storage)
        ├──► app/context_manager.py (dynamic conversation context)
        ├──► app/knowledge.py       (local knowledge base)
        ├──► app/reasoning.py       (deterministic flight and math reasoning)
        ├──► app/recovery.py        (response recovery and fallback handling)
        │
        ├──► app/llm_router.py (default: local Ollama qwen3:4b-instruct-2507-q4_K_M)
        │       └── Gemini code preserved inactive (AI_PROVIDER_MODE=local)
        │
        └──► app/flight_engine/
                ├── airports.py  (7,964 global IATA airports, local cache, timezones, autocomplete)
                ├── live_board.py (session-scoped LRU live results, Reset/generation guard, voice isolation)
                ├── serpapi_monitor.py (official /account.json monitor, 60s cache, 75/90/100% warnings)
                ├── models.py    (Pydantic v2 + explicit PriceBasis metadata)
                ├── ranking.py   (deterministic cheapest, fastest, 60/40 best overall)
                ├── guards.py    (missing-date block, compound updates, EN/HI/Hinglish)
                ├── booking.py   (official booking_options, GET/POST, fare revalidation)
                ├── handoff.py   (SQLite-persisted 10-min TTL HTML interstitial)
                ├── session.py   (isolated multi-user memory & smart cache reuse)
                ├── client.py    (sync/async pooled HTTP, LRU TTL cache, coalescing)
                └── security.py  (secret redaction, URL safety checks)
```

## Key Capabilities

- **Worldwide flight discovery** between any supported city, airport name, or IATA code (7,964 airports, multi-airport metros, country/city ambiguity clarification).
- **Deterministic reliability:** missing-date blocking (`0` wasted API calls), atomic compound preference updates across English/Hindi/Hinglish, explicit `PriceBasis` metadata (no fare multiplication), deterministic factual templates, and booking-token verification.
- **Live Dashboard & Quota Monitor (`http://127.0.0.1:8000/`):**
  - **SerpApi Account API Monitor** (`/api/serpapi/status`, `/usage`, `/analytics`, `/refresh`): live credits, renewal date, hourly limit, masked API key, 60s shared cache, and separate local analytics (`avg`/`P95` latency, cache hit %, credits saved).
  - **Zero-demo `Live Flight Search`:** separate `One Way` (default) and `Round Trip` workflows, zero-credit local airport autocomplete (`/api/airports/suggest`), popular route shortcuts, zero-credit sorting/filtering, complete `Reset` button (`/api/flights/reset`), ephemeral per-tab session IDs (no stale results on refresh), and optional opt-in voice search sync.
  - **Security & Hardening:** `ADMIN_API_TOKEN` enforcement (`Authorization: Bearer` / `X-Admin-Token`, constant-time compare, or loopback-only `403` when unset) across `/api/serpapi/*`, `/api/flights*`, `/api/bookings`, `/api/sms-log`, and `/api/engine/status`; per-IP sliding-window rate limiting (`429` + `Retry-After`) on search, SMS, and refresh; `TWILIO_VALIDATE_SIGNATURE` (`X-Twilio-Signature` validation via `RequestValidator` + stdlib `parse_qsl` form parsing on `/twiml`); PII phone masking & secret redaction on `/api/bookings` and `/api/sms-log`.
- **No silent mock fallbacks:** Demo flight seeding is disabled by default (`init_db(seed_demo=False)`), and `get_live_flight_status()` returns honest `unavailable` instead of fabricated gates/delays.
- **Performance:** `100% GPU` offloading on RTX 5050 Laptop GPU (`4096` context, `~3.13 GB` VRAM, `0%` idle GPU), sub-millisecond cached deterministic follow-ups, true token streaming, and honest slow-provider progress notices.

## Requirements

- Windows with Python 3.11+ virtual environment (avoid the `WindowsApps\python.exe` stub when creating a new venv; use the real Python executable)
- [Ollama](https://ollama.com/) running locally on `127.0.0.1:11434`
- Installed model: `qwen3:4b-instruct-2507-q4_K_M`
- `.env` configured with `SERPAPI_API_KEY` (copy from `.env.example`; never commit `.env`)

## Quick Start (Windows PowerShell)

```powershell
# From the repository root
cd .\twilio--main

# Terminal 1: Start local Qwen3 Flight Assistant
.\start_assistant.ps1

# Terminal 2: Launch the WebSocket chat client
.\start_chat.ps1 -SessionId alice

# For direct terminal chat with VoiceSession, run this from the same directory
..\.venv\Scripts\python.exe talk.py

# Run all automated tests (0 API credits)
.\run_tests.ps1
```

Manual commands:

```powershell
..\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000 --reload
..\.venv\Scripts\python.exe test_ws.py --session-id alice
..\.venv\Scripts\python.exe talk.py
..\.venv\Scripts\python.exe -m pytest -v tests/
..\.venv\Scripts\python.exe -m app.flight_engine --quota
```

## Configuration (`.env`)

Default local-only configuration (no cloud AI calls):

```dotenv
AI_PROVIDER_MODE=local
LOCAL_LLM_BASE_URL=http://127.0.0.1:11434/v1
LOCAL_LLM_MODEL=qwen3:4b-instruct-2507-q4_K_M
OLLAMA_NUM_CTX=4096
OLLAMA_KEEP_ALIVE=5m
FLIGHT_SEARCH_MODE=live
PUBLIC_BASE_URL=http://localhost:8000
# Security & rate limiting (copy placeholders from .env.example; enable before public exposure)
ADMIN_API_TOKEN=
TWILIO_VALIDATE_SIGNATURE=true
RATE_LIMIT_SEARCH_PER_MIN=20
RATE_LIMIT_SMS_PER_MIN=5
RATE_LIMIT_REFRESH_PER_MIN=10
WS_MAX_MSGS_PER_MIN=60
TRUST_PROXY_HEADERS=false
TRUSTED_PROXY_IPS=127.0.0.1,::1
ALLOWED_ORIGINS=
```

> **Note:** When `AI_PROVIDER_MODE=local`, `AUTO_PRIMARY_PROVIDER` is ignored and Gemini stays completely inactive (`gemini_active: false`).

## Verification Summary & Exact Case Reconciliation

- **Automated pytest suite** on `fix/a-to-z-gap-closure`: **`579 / 579 PASS`** (mocked transports, `0` live Twilio or SerpApi credits).
- **Previous release verification** on `fix/conversation-runtime` recorded **`311 / 311 PASS`**.
- **Natural Voice & Currency Pronunciation (`reports/FINAL_PREPROD_VOICE_AUDIT.json`):** Pure-Python `number_to_words`, `normalize_speech_text`, and `VoiceStreamBuffer` convert `₹5,700` / `INR 5,700` / `Rs. 5,700` → `"five thousand seven hundred rupees"`, decimals to paise/cents, `USD`/`EUR`/`GBP`/`AED`/`THB`/`SGD`/`JPY`, `2h 15m` → `"2 hours and 15 minutes"`, and route symbols across both deterministic replies and split streamed LLM tokens (`layover_warm` TTFT **`72.0 ms`**).
- **Real application-level behavioral suite (`scripts/eval_60_behavioral_and_extended.py`, live local Qwen3 + mocked SerpApi):**
  - `SEARCH_20`: **`20/20`** (exact IATA/date/stops/round-trip args verified)
  - `CLARIF_20`: **`20/20`** (`0` premature search calls, asks clarifying question, no fake fares)
  - `MEMORY_20`: **`20/20`** (compare, one-way/round-trip select, booking link, compound/pref updates, SMS consent, cancel, goodbye)
  - Round-trip transition (`DEL↔DXB`): **`ok=True`** (`departure_token` → return → `booking_token`)
  - Extended 16-turn natural conversation: **`16/16`** (median `722.9 ms`, P95 `1,446.6 ms`, zero stale fares after reset)
- **Conversational WS runtime harness (`scripts/run_final_e2e_runtime.py`):** **130 unique cases** (`60` live local Qwen3 WS E2E + `60` deterministic routing + `10` exception classifiers), plus separately `4/4` smoke turns, `5` multi-turn switching turns, `2` concurrent sessions, and `4` live SerpApi calls.
- **Dashboard visual & interactive verification:** Verified via isolated headless Chrome CDP on **desktop (`1440×900`)** and **mobile (`390×844`)** — `0` console errors, `0` network failures, `horizOverflow: false`, inline round-trip validation, London metro autocomplete, and `Reset` verified.

## Known Limitations

- **External booking checkout:** `/book/{id}` stops at an explicit user-clicked form/link; external Google/OTA checkout submission is intentionally not automated.
- **Upstream API variance:** Cold uncached SerpApi round-trip return-leg searches can take 4–13 seconds (handled with async execution, timeouts, cancellation, caching, and honest progress messages).
- **Public hosting prerequisites:** Set a strong `ADMIN_API_TOKEN`, keep `TWILIO_VALIDATE_SIGNATURE=true`, and configure an HTTPS `PUBLIC_BASE_URL` before exposing the server beyond `127.0.0.1`.
- **Telephony deferred:** Real Twilio ConversationRelay phone calls and live SMS delivery remain on hold until **January 5, 2027**.

## Future Telephony Integration Requirements

1. Public HTTPS domain assigned to `PUBLIC_BASE_URL` (for `/twiml` signature validation and SMS booking-handoff links).
2. Strong `ADMIN_API_TOKEN` and `TWILIO_VALIDATE_SIGNATURE=true` configured in `.env`.
3. Live verification on or after January 5, 2027 of `RESPONSE_FORMAT=voice`, barge-in, DTMF selection, and single consented SMS delivery (see [PENDING_VERIFICATION.md](PENDING_VERIFICATION.md)).
