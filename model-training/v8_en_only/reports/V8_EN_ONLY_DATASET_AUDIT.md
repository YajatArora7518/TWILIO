# V8 English-Only Dataset Quality & Diversity Audit

- **Scope:** English-only (zero Hindi/Hinglish training rows)
- **Training Rows (`v8_en_train.jsonl`):** **`15000`** (`SHA-256: f06da871324c2822...`)
- **Development Rows (`v8_en_dev.jsonl`):** **`395`** (`SHA-256: 9ae1f4da60482be9...`)
- **Assistant Turns:** `11968` tool-call / `14799` non-tool
- **Rejections:** `{"blind_overlap": 12, "exact_duplicate": 2405}`
- **Blind Benchmarks (PRIVATE, outside ZIP):** `1,000` English questions (`307acf85f79b32ef...`) + `200` multi-turn English calls (`ee8d93245ce5f9a8...`)

## Category Breakdown
- `multi_turn_corrections`: `3500`
- `flight_searches_constraints`: `3000`
- `aviation_knowledge`: `2000`
- `ambiguity_clarification`: `1500`
- `natural_conversational_en`: `1500`
- `capability_honesty`: `1000`
- `safety_privacy_refusals`: `1000`
- `booking_sms_consent`: `1000`
- `provider_failures_interruptions`: `500`

## Honest Diversity Note
Dataset uses 9 category generators with multi-turn skeletons, 49 disjoint train cities, ASR noise, multi-constraint combinations, and explicit unsupported-language English redirects. Exact duplicates, privacy leaks, Devanagari/Hinglish tokens, and blind-overlap prompts are all 0.
