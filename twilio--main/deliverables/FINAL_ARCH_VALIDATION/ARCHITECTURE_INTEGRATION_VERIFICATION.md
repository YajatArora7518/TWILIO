# Architecture Integration Verification

- **Branch:** `upgrade/intelligent-architecture` (from `974c879`, checkpoint `checkpoint/pre-arch-upgrade` at `a93efb4`)
- **Regression Suite:** **556/556 passed (`11.60s`)**

## Before vs After Runtime Call Graph

| Module | At `974c879` | After Integration | Verified Runtime Evidence |
|---|---|---|---|
| `app/knowledge.py` (`LocalKnowledgeBase`) | Standalone (0 production call sites) | Instantiated in `VoiceSession.__init__`; invoked in `achat_stream` for `GENERAL_CONVERSATION` / `FLIGHT_KNOWLEDGE` turns (non-choice) | Live call logged `knowledge_injected: True` |
| `app/context_manager.py` (`DynamicContextBuilder`) | Standalone (0 production call sites) | Instantiated in `VoiceSession.__init__`; enforces shared `OLLAMA_NUM_CTX=4096` budget with dynamic `reserve_output_tokens` (`1024` on choice, `512` default) + `64` template overhead | Live call logged `context_num_ctx: 4096, context_reserved_output: 512, context_template_overhead: 64, context_total_input: 760, context_over_budget: False` |
| `app/memory.py` (`StructuredTripMemory`) | Standalone (0 production call sites) | Instantiated in `VoiceSession.__init__`; injected into prompt summary on non-reasoning turns; reset cleanly on `CANCEL` | Live call logged `memory_revision: 0` |
| `app/recovery.py` (`RecoveryManager` + `salvage_unambiguous_choice_draft`) | Draft salvage only in `app/llm.py` | Instantiated in `VoiceSession.__init__`; tightened draft salvage wired into retry failure/timeout paths | Covered by `test_architecture_upgrade.py` + Stage B re-run |

## Confirmed Live Output
- Query: `"What is the difference between a nonstop flight and a direct flight?"`
- Reply: `"A nonstop flight goes from origin to destination with no scheduled stops. A direct flight keeps one flight number but may include an interme..."`
