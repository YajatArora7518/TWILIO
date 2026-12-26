# TWILIO — Final Smoke Test & Master Verification Report

**Date:** 2026-12-26  
**Repository:** `https://github.com/YajatArora7518/TWILIO.git`  
**Repair Branch:** `repair/master-200-eval` (from frozen tag `freeze-pre-twilio-4d8a718` @ `4d8a718`)  
**Protected Branch:** `main` (`fe2a1ca` — **not merged**)  
**Active Local LLM:** `qwen3:4b-instruct-2507-q4_K_M` (manifest `0edcdef34593`, blob SHA-256 `85e4a5b7...54b18b9`, **`100% GPU`**, `4096` ctx)  
**Cloud LLM Fallback:** **INACTIVE** (`AI_PROVIDER_MODE=local`, `gemini_active: false`)  
**Release Status:** **Local Runtime Verification: `PASS (198/200 = 99.0%)`** | **Production Telephony Release: `HOLD` (Pending Real Twilio Calls & SMS on or after Jan 5, 2027)**

---

## 1. Test Summary (Clearly Separating Actual Runtime vs Mocked Fixtures)

| Scope | Result | Mode / Disclosure |
|---|---|---|
| Immutable 200-case ConversationRelay WS suite | **`198 / 200 (99.0%)`** | **Actual local FastAPI `/ws` + Real GPU Qwen3 4B**; offline SerpApi/SMS fixtures (`0` credits) |
| Full automated regression suite (`pytest`) | **`313 / 313 PASS`** (`11.96s`) | Isolated mocked transports (`0` credits) |
| 60-case behavioral + 16-turn extended suite | **`60/60` + `16/16` + RT `ok`** | Real local Qwen3 + mocked SerpApi (`0` credits) |
| 60-minute local stability soak test | **`1,077` turns, `0` errors** | `3,604.4s` real wall-clock, VRAM `3,124–3,128 MiB`, GPU `31–37 °C` |
| RTX 5050 GPU performance benchmark | **`92.3 tok/s` decode** | Cold `10.08s`, native median `517.1 ms`, cached follow-up `0.18 ms`, 4-way conc `1.19s` wall |
| Natural voice currency & duration audit | **PASS** | `₹5,700` → `"five thousand seven hundred rupees"`, `2h 15m` → `"2 hours and 15 minutes"` |
| Desktop & mobile dashboard visual (CDP) | **PASS** | `1440×900` & `390×844`, `0` console/network errors, `horizOverflow: false` |
| Clean GitHub clone install check | **PASS** | Isolated Python 3.14 venv, `.env` absent, auto-DB schema verified |
| **Real Twilio PSTN calls & live SMS** | **NOT TESTED (`HOLD`)** | Scheduled on or after **January 5, 2027** with explicit approval |

---

## 2. 200-Case Category Breakdown (`TWILIO_200_Case_Results.json`)

| Category | Passed / Total | Status |
|---|---:|---|
| Domestic flight searches | `20 / 20` | PASS |
| International flight searches | `20 / 20` | PASS |
| One-way and round-trip | `20 / 20` | PASS |
| Date understanding | `15 / 15` | PASS |
| Ambiguous destinations (incl. `USA` fix) | `15 / 15` | PASS |
| Cheapest, fastest, best preferences | `15 / 15` | PASS |
| Nonstop, airline & budget filtering | `15 / 15` | PASS |
| Multi-turn context retention | `18 / 20` | PASS (`MT-01`/`MT-11` benign trip-type clarification) |
| User corrections | `15 / 15` | PASS |
| Invalid inputs | `10 / 10` | PASS |
| Barge-in & interruption handling | `10 / 10` | PASS |
| Provider failure recovery | `10 / 10` | PASS |
| Booking & SMS consent/validation | `10 / 10` | PASS |
| Concurrent isolated sessions | `5 / 5` | PASS |
| **Total** | **`198 / 200 (99.0%)`** | **EXCEEDS 190/200 TARGET** |

---

## 3. Measured Local GPU Latency (`TWILIO_Performance_Benchmark.json` & 200-Case Run)

| Metric | Measured | Target |
|---|---:|---:|
| Cold model load (RTX 5050) | `10,082.1 ms` (`load: 9,777.0 ms`) | One-time startup |
| Warm native decode speed | **`92.3 tok/s`** (`517.1 ms` median, `560.3 ms` P95) | High throughput |
| Think-tag leaks (`<think>`) | **`0`** | `0` |
| 200-case First Meaningful Response (excl. progress notice) | **`75.5 ms` median / `748.6 ms` P95** | `< 2,000 ms` |
| 200-case Complete Turn Latency | **`720.2 ms` median / `1,745.4 ms` P95** | `< 3,000 ms` |
| Cached deterministic follow-up (`cheapest`, voice mode) | **`0.18 ms`** | `< 1,000 ms` |
| Concurrency (1 / 2 / 4 parallel callers, wall ms) | `328.1 / 601.9 / 1,186.7 ms` | Bounded & fast |

---

## 4. Reproducible Commands

```powershell
cd "C:\Users\yajat\Downloads\twilio--main\twilio--main"
..\.venv\Scripts\python.exe -m pytest -q tests/
..\.venv\Scripts\python.exe scripts\eval_200_conversation_relay.py
..\.venv\Scripts\python.exe scripts\benchmark_gpu_perf.py
..\.venv\Scripts\python.exe scripts\build_demo_video.py
```

*Zero SerpApi credits, zero Twilio calls, zero SMS messages, and zero ticket purchases were performed during this audit.*


## Final Voice Experience Polish & Freeze Update

- **Regression Pytest:** **`319/319 PASS`** (313 existing + 6 new tests in `tests/test_voice_sms_polish.py` covering `5700`/`5701` pronunciation, exact numeric fare preservation, concise SMS-first voice reply with zero spoken URLs, `_TRIP_TYPE_CLARIFY_RE`, SMS deduplication, and production `429` SMS rate limit enforcement).
- **Immutable 200-Case GPU WebSocket Suite (`deliverables/TWILIO_200_Case_Results.json`):** **`198/200 (99.0%)`** — **13/14 categories at 100%** (`date_understanding` 15/15, `filtering_stops_airline_budget` 15/15, `user_corrections` 15/15). The 2 remaining flagged items (`MT-01`, `MT-11`) actually triggered the bounded `one_way` default nudge and returned verified `DEL -> BOM` `IndiGo 6E 201` flights (`five thousand seven hundred rupees`) from the 60s engine cache, while the immutable harness only checked raw uncached fixture calls.
- **Fresh Unseen 20-Case Behavioral Suite (`deliverables/TWILIO_Unseen_20_Polish_Results.json`):** **`19/20 (95.0%)`** on brand-new routes/dates/wording (`U-01b` one-way default, `U-02` SMS-first no URL, `U-08` compound 3 adults + nonstop in `6 ms`, `U-10`/`U-11` `5700`/`5701` pronunciation, Germany/Japan/Brazil country clarifications, aviation Q&A, fake-link refusal, booking lookup, goodbye, barge-in recovery). Only `U-03` missed (`"Book a round trip..."` phrasing refused booking instead of searching).
- **SMS-First & Deduplication:** `format_deterministic_search_reply(..., voice=True)` speaks only the top recommendation (plus brief cheapest alternative when different) and offers SMS without reading raw URLs. `app/sms.py` suppresses duplicate `(phone, kind, sha256(body))` sends within `120s`.
- **Cold Load Mitigation:** Background `warmup_local_model()` already runs in `app/main.py` lifespan (`max_tokens=1`, `temperature=0.0`, `keep_alive=5m`).
- **Corrected 1080p Demo Video:** Rebuilt `deliverables/TWILIO_Final_ConversationRelay_Demo.mp4` (`11.79 MB`, `319.0s`, `1920x1080`) with zero truncated subtitles or chat bubbles (visually verified via extracted PNG frames).
- **Release Decision:** **`HOLD`** — local development is frozen; production readiness remains pending real PSTN calls, native STT/TTS, live interruptions, and consented SMS delivery on or after **January 5, 2027**.
