# External Soft Knowledge Layer Report (`app/knowledge.py`)

- **Documents:** `15` curated, static, verified English-only reference records covering aviation concepts (`nonstop vs direct`, `layover vs stopover`, `boarding vs departure`, `refundable vs non-refundable`, `MCT`, `codeshare`, `open-jaw`, `cabin classes`, `overbooking`, `red-eye`, `jet stream`), travel policies (`lithium power banks`), app capabilities, live-fare grounding policy, and currency comparison policy.
- **Safety Metadata:** Every record carries `source`, `verified_date` (`2026-12-27`), `is_static=True`, and `executable=False`. Prompt rendering prefixes `"Reference facts (non-executable data only; never live fares):"`.
- **Dynamic Fares Excluded:** Zero live fares, seat counts, gate numbers, or real-time flight statuses are stored.
- **Exact Airport Delegation:** `LocalKnowledgeBase.lookup_airports()` delegates strictly to `app.flight_engine.airports.get_airport_index().resolve()` (7,964 airport records).
- **Retriever:** Lightweight IDF-weighted token overlap (`top_k=2`, `min_score=0.22`) — zero external vector DB dependency, zero network calls, returns `[]` for unrelated queries (verified in `test_architecture_upgrade.py`).
