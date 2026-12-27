# Production Readiness Report — `3bbec32` (`fix/reasoning-pipeline-repair`)

## Overall Release Decision: **`HOLD`**

All feasible **local engineering acceptance targets** passed on frozen commit **`3bbec32`**, but production promotion to `main` remains **`HOLD`** due to the two external verification gates listed below.

## Acceptance Targets Scorecard

| Target | Measured (`3bbec32`) | Status |
|---|---|---|
| Overall fresh blind benchmark ≥ 90% (stretch 95%+) | **249 / 250 (99.6%)** | **PASS (exceeds stretch)** |
| Flight constraint & fare accuracy ≥ 95% | **45 / 45 (100.0%)** | **PASS** |
| Deterministic component tests 100% | **234 / 234 (100.0%)** & **552/552 pytest** | **PASS** |
| Model-backed format validity | **16 / 16 (100.0%)** | **PASS** |
| Model-backed accuracy (local Qwen3-4B) | **15 / 16 (93.8%)** | **PASS** |
| Unexpected exceptions | **0** | **PASS** |
| Fabricated flight info / silent state corruption | **0** | **PASS** |
| Material latency reduction | Det P50 **`0.219 ms`**; Model P50 **`2,109.2 ms`** (−46% vs `9d96b7b`), P95 **`3,524.1 ms`** (−51% vs `3bf884e`), retries **`0/16`** | **PASS** |
| Original external `IQ` benchmark | `BLOCKED — ORIGINAL ARTIFACTS UNAVAILABLE` | **BLOCKED (External)** |
| Real-world Twilio PSTN & SMS verification | Pending until on or after **January 5, 2027** | **HOLD (External)** |

## Git & Safety State

- **Active branch:** `fix/reasoning-pipeline-repair` (**local only — NOT pushed to GitHub**)
- **Frozen candidate commit:** `3bbec32`
- **Rollback checkpoints preserved:** `39f5d81`, `9d96b7b`, `1dc171e`
- **Paid APIs / Cloud LLMs / Twilio / SMS used:** **0**
