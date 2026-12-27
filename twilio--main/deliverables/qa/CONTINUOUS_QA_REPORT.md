# TWILIO — Continuous QA Report (Protocol V2)

- **Branch:** `fix/qa-autonomous-repair`
- **Model:** `qwen3:4b-instruct-2507-q4_K_M` (`100% GPU` on RTX 5050 Laptop GPU, `AI_PROVIDER_MODE=local`, Gemini inactive)
- **Paid Credits Spent:** **`0`** (all evaluations use controlled offline fixtures)
- **Frozen Blind Benchmarks:** Untouched (`model-training/v8_en_only/blind_holdout_PRIVATE/`)

## Complete Iteration History

| Iteration | Suite | Conversations / Turns | Score | Timeouts | FM Median | Full Median | P95 | P99 / Max | Pytest |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Iter 1 | 250q Baseline | `250 / ~290` | `212/250 (84.8%)` | `2` | `471.9 ms` | `1,071.4 ms` | `2,375.0 ms` | — | `340/340` |
| Iter 2 | 250q Repaired | `250 / ~290` | `248/250 (99.2%)` | `2` | `486.1 ms` | `1,099.4 ms` | `4,376.6 ms` | `19.97s / 26.1s` | `360/360` |
| Iter 3 | **V2 Adversarial 250** | **`250 / 323`** | **`241/250 (96.4%)`** | **`0`** | **`222.2 ms`** | **`842.1 ms`** | `5,096.3 ms` | **`9.33s / 15.8s`** | `360/360` |
| **Iter 4** | **V2 Fresh 150** | **`150 / 204`** | **`150/150 (100.0%)`** | **`0`** | **`206.4 ms`** | **`839.6 ms`** | `4,098.7 ms` | — | **`361/361`** |

## Key Quality Highlights (Iteration 3 & 4 Combined: `391 / 400 = 97.8%`, `527` Caller Turns, `0` Timeouts)
- **Zero unresolved P0 defects.**
- **Zero timeouts** after adding bounded `8.0s` `asyncio.wait_for()` around the `tool_choice="required"` nudge (`app/llm.py`).
- **First meaningful response median cut in half:** `486.1 ms` → **`206.4 ms`**.
- **Full-turn median under 1 second:** `1,099.4 ms` → **`839.6 ms`**.
- **English-only purity verified:** Spanish, French, German, Italian, Portuguese, Japanese, Korean, Russian, Arabic, Dutch, Turkish, Polish, Vietnamese, Indonesian, Swedish all redirected politely to English (`15/15` in Iter 4), while English sentences containing foreign city/airline names (`Air France Nice → Lyon`, `Lufthansa Munich → Frankfurt`, `Emirates Dubai → Sao Paulo`) searched normally without false redirects.
- **Persistent regression check:** **`361 / 361` pytest PASS** (`15.50s`).

## Separate Go / Hold Decisions
- **Application Readiness (Local Offline):** **`GO`** (`248/250`, `241/250`, `150/150` — 3 consecutive batches ≥ 95%, `0` timeouts in Iter 3–4, `361/361` pytest).
- **V8 Training Readiness (Colab Package):** **`GO (Ready — NOT Started)`** (sanitized ZIP `2,149,315` bytes, `sha256=5b6010e7c102942c`).
- **Production Readiness (Real Twilio PSTN/SMS):** **`HOLD`** pending real PSTN calls, native STT/TTS clarity, live barge-in, and consented SMS delivery on or after **January 5, 2027**.
