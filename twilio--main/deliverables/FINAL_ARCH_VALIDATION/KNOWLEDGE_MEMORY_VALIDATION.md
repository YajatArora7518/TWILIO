# Knowledge and Memory Validation Report

## 1. Local Knowledge Layer (`app/knowledge.py`)

- **Total records:** `15` static, verified English-only aviation, travel-policy, and assistant-capability records.
- **Provenance & Safety:** Every record includes `source`, `verified_date` (`2026-12-27`), `is_static=True`, and `executable=False`. Prompt output explicitly marks retrieved facts as non-executable reference data.
- **Zero live fares:** Changing fares, seat counts, gates, and live flight statuses are never stored.
- **Exact airport delegation:** `lookup_airports()` delegates directly to `app.flight_engine.airports.get_airport_index().resolve()` (7,964 verified records).
- **Verified behavior:** Irrelevant queries (`"quantum banana bicycle zebra"`) return `[]`; aviation queries retrieve the matching policy/definition (`av_nonstop`, lithium power-bank policy).

## 2. Structured Session Memory (`app/memory.py`)

- Cleanly separates **confirmed** facts from **unconfirmed/tentative** facts (`uncertain: dict`).
- Transactional copy-validate-commit rejects invalid dates, `return_date < departure_date`, `origin == destination`, negative budgets, and `adults < 1` or `> 9` without mutating existing confirmed state.
- Utterance guards block `informational_question`, `negated_statement`, and `hypothetical` utterances from mutating trip state.
- `SessionMemoryStore` isolates state strictly per `session_id`; verified reset isolation in `test_architecture_upgrade.py`.
- Reliable deterministic reasoning engines (`app/reasoning.py`) remain preserved intact.
