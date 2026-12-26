# Local Flight Assistant v1.0

A local-first, conversational worldwide flight discovery assistant powered by **Qwen3 4B (`qwen3:4b-instruct-2507-q4_K_M`)** on Ollama and live **Google Flights via SerpApi**.

> **Release status:** Local Development Release **v1.0 — PASS** (`main` @ `0a2c244`). Active refinement branch: **`fix/conversation-runtime`** (`180/180` automated tests passing; live SerpApi Account API & One-Way live search verified). Live telephony (Twilio voice calls, real SMS, public HTTPS deployment) remains **on hold**. See [CHANGELOG.md](CHANGELOG.md) and [KNOWN_ISSUES.md](KNOWN_ISSUES.md).

## Architecture

```text
test_ws.py / WebSocket /ws
        │
        ▼
  app/main.py (FastAPI + security headers + /book/{id} SQLite handoff interstitial)
        │
        ▼
  app/llm.py (VoiceSession: deterministic guards, templates, fast-path, streaming)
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
  - **Security:** `ADMIN_API_TOKEN` enforcement (`Authorization: Bearer` / `X-Admin-Token`) or loopback-only restriction when unset; strict credential/PII redaction.
- **No silent mock fallbacks:** Demo flight seeding is disabled by default (`init_db(seed_demo=False)`), and `get_live_flight_status()` returns honest `unavailable` instead of fabricated gates/delays.
- **Performance:** `100% GPU` offloading on RTX 5050 Laptop GPU (`4096` context, `~3.13 GB` VRAM, `0%` idle GPU), sub-millisecond cached deterministic follow-ups, true token streaming, and honest slow-provider progress notices.

## Requirements

- Windows with Python virtual environment at `C:\Users\yajat\Downloads\twilio--main\.venv`
- [Ollama](https://ollama.com/) running locally on `127.0.0.1:11434`
- Installed model: `qwen3:4b-instruct-2507-q4_K_M`
- `.env` configured with `SERPAPI_API_KEY` (copy from `.env.example`; never commit `.env`)

## Quick Start (Windows PowerShell)

```powershell
cd "C:\Users\yajat\Downloads\twilio--main\twilio--main"

# Terminal 1: Start local Qwen3 Flight Assistant
.\start_assistant.ps1

# Terminal 2: Launch interactive chat client
.\start_chat.ps1 -SessionId alice

# Run all automated tests (0 API credits)
.\run_tests.ps1
```

Manual commands:

```powershell
..\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000 --reload
..\.venv\Scripts\python.exe test_ws.py --session-id alice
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
```

## Known Limitations

- **External booking checkout:** `/book/{id}` stops at an explicit user-clicked form/link; external Google/OTA checkout submission is intentionally not automated.
- **Upstream API variance:** Cold uncached SerpApi round-trip return-leg searches can take 4–13 seconds (handled with async execution, timeouts, cancellation, caching, and honest progress messages).
- **Dashboard exposure:** `GET /api/bookings` masks passenger phone numbers, and the server binds locally (`127.0.0.1`). Authentication is required before any public exposure.
- **Telephony deferred:** Real Twilio ConversationRelay phone calls, live SMS delivery, and public HTTPS `PUBLIC_BASE_URL` remain on hold.

## Future Telephony Integration Requirements

1. Authorized Twilio account & phone number supporting ConversationRelay.
2. Public HTTPS domain assigned to `PUBLIC_BASE_URL` (for SMS booking-handoff links).
3. Auth middleware protecting `/api/bookings`, `/api/sms-log`, and `/api/engine/status`.
4. Live verification of `RESPONSE_FORMAT=voice`, barge-in, DTMF selection, and SMS delivery.
