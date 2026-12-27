# Context Budget Audit (`app/context_manager.py`)

## Defect Found at `974c879`

- Default `DynamicContextBuilder.reserve_output_tokens` was `768`, while choice retries request `1,024` tokens, and chat-template framing overhead was not explicitly accounted for.

## Fix Implemented

- Raised default `reserve_output_tokens` to **`1,024`** and added explicit **`template_overhead_tokens=64`**.
- Added per-turn `reserve_output_tokens` override in `DynamicContextBuilder.build()`:
  - Choice reasoning turns reserve **`1,024`** tokens (`4096 - 1024 - 64 = 3,008` max input tokens).
  - Word-limit turns reserve `max(256, word_limit * 5)` tokens.
  - Standard turns reserve `512` tokens (`4096 - 512 - 64 = 3,520` max input tokens).
- Protected sections (compact system prompt, validated trip state, current user query) are **never silently truncated**; over-budget conditions emit explicit `warnings` (`protected_sections_exceed_input_budget`, `compacted_N_older_history_turns`).
- Measured on live `VoiceSession` aviation turn: `total_input=760`, `template_overhead=64`, `reserved_output=512`, `over_budget=False`, leaving `2,760` tokens of headroom inside `4,096`.
