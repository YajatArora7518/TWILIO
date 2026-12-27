# Architecture Audit (`upgrade/intelligent-architecture`)

- **Checkpoint Before Upgrade:** `checkpoint/pre-arch-upgrade` (`a93efb4`)
- **Previous Frozen Candidate:** `3bbec32` (`fix/reasoning-pipeline-repair`)
- **Rollback Checkpoints Preserved:** `39f5d81` (`fix/xh500-autonomous-repair`), `9d96b7b` (`fix/weakness-stress-qa`), `1dc171e` (`fix/qa-autonomous-repair`), `main` untouched
- **Active Local Model:** `qwen3:4b-instruct-2507-q4_K_M` (`digest=0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0`, `2.33 GiB`)
- **Configured Runtime Context:** `OLLAMA_NUM_CTX=4096` (RTX 5050 Laptop GPU `8,151 MiB` VRAM, ~`3,120 MiB` baseline used)
- **Active Provider Mode:** Local Ollama only (English-only; zero Gemini/cloud LLM fallback; zero paid APIs/Twilio/SMS)

## Module Map (Before → After Upgrade)

| Layer | Existing Module(s) | New Architectural Module | Role |
|---|---|---|---|
| Routing & Intent | `app/llm_router.py` (950 lines) | Retained | English-only intent classification, tool gating |
| Deterministic Math/Constraints | `app/reasoning.py` (1,579 lines) | Retained | Exact `Decimal` arithmetic, flight constraints, temporal/UTC, JSON optimizer |
| Airport & Flight Engine | `app/flight_engine/*` (7,964-record `airports.py`) | Retained | Exact IATA/ICAO resolution, SerpApi client, ranking, booking handoff |
| **External Soft Knowledge** | Absent | **`app/knowledge.py`** | Static verified aviation/policy docs (`executable=False`, freshness metadata), IDF retrieval |
| **Dynamic Context Builder** | Inline string concat in `app/llm.py` | **`app/context_manager.py`** | `OLLAMA_NUM_CTX` budget manager, protected state/user sections, oldest-first compaction |
| **Structured Session Memory** | `ReasoningState` + ad-hoc dict | **`app/memory.py`** | Confirmed vs uncertain facts, atomic copy-validate-commit, negation/info guards, isolated store |
| **Intelligent Recovery** | Inline retry blocks in `app/llm.py` | **`app/recovery.py`** | Typed `RecoveryKind` policy, bounded retries, unambiguous draft salvage hook |
| Conversation Orchestrator | `app/llm.py` (2,365 lines) | Surgical draft-salvage hook added | Streaming, adaptive choice budgets, early rep-abort, retry deadline |
