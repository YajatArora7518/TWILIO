# Hardcoding and Regex Density Audit

Measured directly across core production modules (zero edits to working intent logic during audit):

| File | Total Lines | `re.compile` | `re.search` | `re.fullmatch` | Assessment |
|---|---:|---:|---:|---:|---|
| `twilio--main/app/reasoning.py` | 1,579 | 19 | 51 | 41 | Mix of **generalized** math/constraint/date/JSON parsers (keep!) and narrow `_try_known_aviation_definition` / `_try_hypothetical_flight_choice` regexes (progressively migrate definitions to `LocalKnowledgeBase`). |
| `twilio--main/app/llm_router.py` | 950 | 48 | 2 | 0 | Deterministic English-only intent guard regexes; no benchmark Q&A pairs, though long-term migration toward schema-constrained LLM intent extraction is recommended. |
| `twilio--main/app/llm.py` | 2,365 | 12 | 4 | 2 | Clean; regexes serve URL stripping, `Final answer: X` extraction, and tool-promise detection. |

## Compliance With Non-Negotiable Rules

- **Zero hardcoded benchmark Q&A answers** or question-specific fixes added.
- **Zero fabricated fares, PNRs, or airport combinations.**
- **General-purpose logic preserved:** `Decimal` arithmetic, `airports.py` 7,964-record lookup, ISO/UTC validation, `evaluate_hypothetical_flights()`, and typed `ItineraryCandidate` ranking.
- **Recommended next migration (non-breaking):** Gradually replace narrow static prose matches in `_try_known_aviation_definition` with `LocalKnowledgeBase.retrieve()` + grounded LLM synthesis once a fine-tuned model passes ≥95% strict unseen eval.
