# ROOT CAUSE ANALYSIS — XH500 & W1–W5 CSV

## 1. W1–W5 CSV Analysis (500 rows)
- **W1 (`math`, `logic`, `voice`, `flight`, `cancel`):**
  - `W1-003, 004, 005, 013` (`content_pass=True`, `strict_pass=False`): `local` LLM got exact right answers (`49, -7, 512, 48`) because deterministic math did not handle `^` or `**` exponents; voice formatter also stripped `**` into double spaces (`4  3`).
  - `W1-016, 019, 020, 030, 032, 035, 040`: genuine `qwen3:4b` mental math/logic contradictions (e.g. `W1-035` claimed seats 3 and 5 are adjacent while 4 is unusable).
- **W2:**
  - `W2-028, 032, 034, 037, 038, 039, 040`: `qwen3:4b` choice/constraint failures and `"I couldn't verify one choice."` over-refusals.
  - `W2-043, 048, 049, 050` (`content_pass=False`): subtle factual flaws (connecting flight definition, unsupported assertion on invented flight `ZZ-413`, blanket refundable ticket claim).
- **W3:** `W3-036` wording mismatch (`molecules are closer` vs elastic stiffness).
- **W4 & W5:** 100% pass via deterministic reasoning & route handlers.

## 2. XH500 `FULL_FAILURE_ANALYSIS.csv` (584 non-PASS rows)
- **Tracks:** `raw`: `183`, `app`: `239`, `relay`: `162` (`429 FAIL`, `155 PARTIAL`).
- **Top root causes:** `logical_reasoning_failure` (`229`), `arithmetic_failure` (`182`), `timezone_failure` (`122`), `context_loss` (`91`), `tool_selection_failure` (`42`), `calendar_failure` (`21`), `hallucination` (`16`).
- **Key systemic causes identified:**
  1. **No deterministic math/FX/percentage/AST engine** → `qwen3:4b` fails compound tax/discount/FX arithmetic mentally (`0/25` raw math, `6/25` raw FX).
  2. **No deterministic fractional UTC-offset / calendar engine** → `qwen3:4b` skips `2028-02-29`, rolls years backward, confuses relative offset vs absolute UTC offset (`1/25` raw temporal).
  3. **No structured pre-search `TripMemory`** → `max_history_messages=12` drops Turn 1 by Turn 7 on non-search conversations (`0/25` `Cat 19` App).
  4. **Over-restrictive `SYSTEM_PROMPT` refusal wording** → legitimate aviation concepts (`ACMI`, `MCT`, `codeshare`, `jet stream`, `skiplagging`) and logic puzzles refused (`100% → 56%` aviation, `48% → 4%` logic).
  5. **Hinglish short-token false positive** (`se/ko/ke/ki/ka/ya`) misfiring on English math/FX prompts (`XH500-C02-08`).
