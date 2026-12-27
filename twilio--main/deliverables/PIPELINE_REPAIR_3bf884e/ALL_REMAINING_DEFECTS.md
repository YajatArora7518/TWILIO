# All Remaining Defects & Blockers

- **Branch:** `fix/reasoning-pipeline-repair`
- **Base Commit:** `3bf884e` (+ ported `airports.py` from `39f5d81`)

## 1. External Audit Artifact Blocker (Critical for Phases 2–8 Parity)

- The original external audit artifacts referenced in the master prompt — specifically the **`IQ-017`..`IQ-117` choice-format failures**, the **original 250-case `IQ` frozen bank**, and associated raw/WS failure logs — are **not present** in `C:\Users\yajat\Downloads` or in any local/remote Git branch of this repository.
- Consequently, Phases 2–8 cannot yet be executed or claimed as passing against the exact external `IQ` suite. **No results were fabricated.**

## 2. Observed Model-Level Defects (`bench_phase1_budgets.py`)

| ID | Category | Observed Behavior (`768 → 1024`) | Recommended Fix |
|---|---|---|---|
| `PC-14` | Multi-traveler fee + stop filtering | Token exhaustion on both initial (`768`) and retry (`1,024`) passes (`1,792` tokens, `20,788.8 ms`, `picked=null`). | Route multi-constraint fare/fee filtering to deterministic Python evaluation instead of free-form LLM arithmetic, or add a structured fallback after bounded timeout. |
| `PC-15` | Strict vs inclusive budget boundary | Valid format (`505` tokens) but picked `A` (`6900 / 175m / 1-stop`) instead of `C` (`7000 / 160m / 2-stop`, fastest at `<= 7000`). | Enforce `<=` vs `<` boundary checks deterministically inside Python candidate filtering. |

## 3. Pending Phases 2–8 Items

1. Re-run Phase 1 effectiveness and full regression validation against the **original 32 `IQ` choice cases** and **250-case `IQ` bank** once supplied by the user.
2. Perform deterministic constraint audit across `app/reasoning.py` for:
   - strict (`<`) vs inclusive (`<=`) numerical boundaries,
   - multi-traveler fee + budget totals,
   - cheapest/fastest eligible selection after hard-filter pruning,
   - ordering/scheduling and calendar edge cases.
3. Measure full ConversationRelay WebSocket latency (first meaningful token, total turn, cancellation/barge-in) with `3bf884e` + `airports.py`.
4. Real-world Twilio PSTN voice call, SMS delivery, and end-to-end live booking verification remain **on hold until on or after January 5, 2027** (when Twilio credits are available and user approves live calls/SMS).

## 4. Confirmed Non-Regressions / Preserved Protections

- Local Ollama `qwen3:4b-instruct-2507-q4_K_M` only — Gemini/cloud LLM fallback remains inactive.
- Zero paid SerpApi calls, zero real Twilio calls, zero real SMS executed.
- `546/546` pytest passing after both `3bf884e` and the `airports.py` port.
