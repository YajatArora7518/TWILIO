# Remaining Failures and Unresolved Blockers

## 1. Blind Final Evaluation Failure (1 / 250)

| ID | Category | Mode | Expected | Actual | Notes |
|---|---|---|---|---|---|
| `BL-MB-07` | `model_backed_choice` | Local Ollama `qwen3:4b-instruct-2507-q4_K_M` | `B` (3 hours) | `A` (2 hours) | Prompt: `"Pipe A fills a tank in 4 hours, Pipe B in 12 hours. Together, how long? A 2, B 3, C 4, D 8 hours."` Valid format (`Final answer: A`), single-pass 4B model arithmetic error. Not patched post-freeze to preserve blind evaluation integrity. |

## 2. External Blockers

- **`BLOCKED — ORIGINAL ARTIFACTS UNAVAILABLE`:** The original external `IQ` audit bank (`IQ-017`..`IQ-117` and the 250-case frozen `IQ` bank) are not present locally or in any Git branch. No results were fabricated or reconstructed.
- **Real-world Twilio telephony/SMS:** Pending Twilio credits and user approval on or after **January 5, 2027**.

## 3. Known Architectural Notes

- `app/flight_engine/reasoning.py` on `39f5d81` contains `TripMemory`, which was intentionally NOT duplicated inside `app/reasoning.py`; the rollback branch `39f5d81` remains preserved intact.
- `model_backed_choice` P99/MAX reached `11,906.2 ms` on one long reasoning trace while staying below the `12.0s` default `CHOICE_RETRY_DEADLINE_S`.
