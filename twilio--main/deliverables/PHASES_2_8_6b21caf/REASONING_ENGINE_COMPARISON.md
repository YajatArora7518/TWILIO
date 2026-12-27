# Reasoning Engine Function-Level Comparison

- **Current Branch Engine:** `twilio--main/app/reasoning.py` (baseline `6b21caf`: 871 lines; post-repair `3bbec32`)
- **Comparison Branch Engine:** `39f5d81:twilio--main/app/flight_engine/reasoning.py` (894 lines, preserved untouched)

| Capability | `6b21caf` `app/reasoning.py` | `39f5d81` `flight_engine/reasoning.py` | Decision at `3bbec32` |
|---|---|---|---|
| Pure arithmetic (`Decimal`, no `eval`) | `_Parser` recursive descent (supports `% of`, word ops, percent chains, bounded exponents) | `ast` + `Decimal` (`try_solve_math`) | Kept `_Parser` and added `⋅`, `–`, `—` normalization + `(-1)^0.5` negative fractional power domain error |
| Signed decimal formatting in `(-1, 0)` | `_display` via `Decimal` | `_fmt_dec` | Verified `-1/2 → -0.5`, `-3/4 → -0.75`, `-5/8 → -0.625` |
| Hypothetical flight constraint & fare engine | Rigid regexes requiring explicit "letter only" phrasing (failed `PC-14`, `PC-15`) | Absent | **Added** `HypotheticalOption`, `FlightConstraintSpec`, `evaluate_hypothetical_flights`, `_try_general_flight_choice` (per-pax & per-booking fees, strict `<` vs inclusive `<=`, stop/duration caps, fastest/cheapest, ties, no-eligible, mixed-currency refusal) |
| Departure deadline & multi-turn updates | `DepartureDeadline`, `ReasoningState`, `_try_deadline` | Absent | Retained |
| Connection feasibility | `_try_connection` | Absent | Retained |
| Affordability & base+tax+untaxed fee | `_try_affordability`, `_try_fare_total` | Partial (`try_solve_math` FX/group patterns) | Retained |
| Cyclic calendar & propositional truth table | `_try_cyclic_calendar`, `_try_propositional_choice` | Absent | Retained |
| Safe ISO calendar / leap-year / weekday / overflow | Absent | `_parse_iso_date_safe`, `try_solve_temporal` | **Ported** as `_parse_iso_date_safe` + `_try_temporal_query` |
| Safe UTC offset (`UTC-14:00..+14:00`) | Absent | `_parse_utc_tz_safe` | **Ported** |
| Typed JSON itinerary optimizer (Rule 1/2, mixed-currency refusal, no favorable defaults) | Absent | `ItineraryCandidate`, `_extract_json_array`, `try_solve_itinerary_json` | **Ported** as `ItineraryCandidate` + `_try_itinerary_json` |
| Aviation definitions & format validators | `_try_known_aviation_definition`, `requested_choice_labels`, `requested_word_limit`, `normalize_choice_answer` | Absent | Retained + fixed `"Explain what a nonstop flight is."` regex gap |
| Transactional `TripMemory` | Separate `app/flight_engine/` session state | `TripMemory` | Kept separate to avoid duplicate state authorities; rollback checkpoint `39f5d81` preserved |

## Why We Did Not Blindly Merge `39f5d81:app/flight_engine/reasoning.py`

Merging both modules wholesale would have introduced duplicate arithmetic evaluators, incompatible return formatting, and dropped existing `_try_deadline`, `_try_connection`, `_try_affordability`, `_try_cyclic_calendar`, and `_try_propositional_choice` capabilities tested by the 546-test regression suite. Selective porting preserved **100%** of existing tests and added **6** new regression tests (**552/552 passed**).
