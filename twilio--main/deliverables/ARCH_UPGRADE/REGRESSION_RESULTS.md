# Regression Results (`upgrade/intelligent-architecture`)

## Automated Test Suite Progression

| Checkpoint | Command | Result |
|---|---|---|
| `9d96b7b` (audited baseline) | `pytest tests -q` | **543/543 passed** |
| `3bf884e` (adaptive choice budgets) | `pytest tests -q` | **546/546 passed** |
| `3bbec32` (generalized flight constraints + temporal/JSON) | `pytest tests -q` | **552/552 passed** (`10.91s`) |
| **`upgrade/intelligent-architecture`** (+ knowledge, context, memory, recovery) | `pytest tests -q` | **556/556 passed** (`10.69s`) |

## New Module Coverage (`tests/test_architecture_upgrade.py`)

- `test_knowledge_layer_retrieval_and_safety_metadata` — verifies IDF retrieval, `executable=False`, freshness metadata, empty retrieval on irrelevant queries, and delegation to `airports.py` (7,964 records).
- `test_dynamic_context_builder_compacts_history_and_protects_state` — verifies `OLLAMA_NUM_CTX` budget cap, oldest-first compaction, and protected trip state / user query preservation.
- `test_structured_memory_transactional_guards_and_isolation` — verifies confirmed vs uncertain separation, atomic rollback on invalid dates / `return < depart` / `origin == dest` / negative budget / `adults == 0`, utterance guards, and cross-session isolation.
- `test_recovery_manager_and_draft_salvage` — verifies bounded retry policy across all 9 `RecoveryKind` states, unambiguous draft salvage, and refusal on conflicting drafts.
