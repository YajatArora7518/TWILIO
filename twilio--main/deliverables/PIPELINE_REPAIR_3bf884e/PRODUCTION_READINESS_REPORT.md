# Production Readiness Report — `fix/reasoning-pipeline-repair`

## Final Status: **HOLD**

Do **not** promote to `main` or deploy for live telephony yet.

## Verified State

- **Active Branch:** `fix/reasoning-pipeline-repair` (local only — **not pushed to GitHub**)
- **Baseline Audited Commit:** `9d96b7b` (`origin/fix/weakness-stress-qa`)
- **Phase 1 Commit:** `3bf884e` (adaptive choice token budgets `512/768 → 1024`, `finish_reason` & repetition-loop detection, `25.0s` retry timeout, `asyncio.CancelledError` preservation)
- **Rollback Checkpoints Preserved:**
  - `fix/xh500-autonomous-repair` @ `39f5d81`
  - `fix/weakness-stress-qa` @ `9d96b7b`
  - `fix/qa-autonomous-repair` @ `1dc171e`
- **Active Model:** Local Ollama `qwen3:4b-instruct-2507-q4_K_M` (`digest=0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0`)
- **Cloud LLM / Paid API Usage:** Zero Gemini/cloud LLM calls, zero paid SerpApi requests, zero Twilio calls, zero SMS sent.

## Test & Benchmark Evidence

| Check | Result |
|---|---|
| Automated pytest suite (`9d96b7b` baseline) | **543/543 passed** |
| Automated pytest suite (`3bf884e` Phase 1) | **546/546 passed** |
| Automated pytest suite (`3bf884e` + ported `airports.py`) | **546/546 passed** |
| Phase 1 A/B (`180 → 160` vs `768 → 1024`, 16 hard cases) | Format validity **37.5% → 93.8%**, Semantic accuracy **37.5% → 87.5%**, Truncations **11 → 1**, Retries **11 → 1**, Median latency **3,907.9 ms → 3,117.3 ms** |

## Reasons Release Remains `HOLD`

1. **Missing external `IQ-*` audit bank:** The original 32 choice-format failures (`IQ-017`..`IQ-117`) and 250-case `IQ` frozen bank referenced for Phases 2–8 are not available locally or remotely.
2. **Two remaining hard-case failures:** `PC-14` (token exhaustion at `1,792` tokens / `20.8s`) and `PC-15` (inclusive budget boundary `<= 7000` semantic error).
3. **Pending real-world Twilio verification:** Live PSTN calls, SMS handoff delivery, and end-to-end booking verification remain pending until on or after **January 5, 2027**.
4. **GitHub sync withheld:** Changes remain local on `fix/reasoning-pipeline-repair` pending explicit user approval to push.
