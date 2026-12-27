# Dynamic Context Management and Structured Session Memory Report

## 1. Dynamic Context Builder (`app/context_manager.py`)

- Reads runtime `OLLAMA_NUM_CTX` (default `4096`), reserving `768` output tokens (`3,328` input budget by default).
- **Protected sections (never silently dropped):** compact system prompt, validated confirmed trip state, and current user request.
- **Capped optional sections:** retrieved reference knowledge (`max_knowledge_tokens=220`), tool result summary (`max_tool_tokens=600`).
- **Compaction:** Drops oldest history turns first when over budget while returning an auditable `ContextBuildReport` (`compacted_turns`, `over_budget`, per-section token counts, warnings).
- Verified under tight `num_ctx=1024` with 16 verbose history turns in `test_dynamic_context_builder_compacts_history_and_protects_state`.

## 2. Structured Session Memory (`app/memory.py`)

- **`StructuredTripMemory`** explicitly separates **confirmed facts** from **unconfirmed/tentative facts** (`uncertain: dict`).
- **Atomic copy-validate-commit** transitions reject invalid dates, `return_date < departure_date`, `origin == destination`, negative budgets, `adults < 1` or `> 9`, invalid cabins, and negative/fractional stops without mutating existing confirmed state.
- **Utterance Guards:** `should_ignore_text_mutation()` blocks `informational_question`, `negated_statement`, and `hypothetical` utterances from mutating confirmed trip state.
- **Isolation:** `SessionMemoryStore` isolates state strictly per `session_id`; verified cross-session isolation and reset in `test_structured_memory_transactional_guards_and_isolation`.
