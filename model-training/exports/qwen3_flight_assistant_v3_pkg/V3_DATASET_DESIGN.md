# V3 Dataset Design — Specialized Multilingual Flight Assistant

**Workspace location:** `model-training/datasets_v3/` (all prior V1/V2 datasets preserved untouched).

## 1. Design Principles
- **Fix RC-1 (Template):** Render and validate strictly with the **official non-thinking `Qwen/Qwen3-4B-Instruct-2507` chat template** (`configs/qwen3_official_chat_template.jinja`) — **zero `<think>` tokens**, **`pad_token = <|endoftext|>` (`151643`)**, **zero `<|im_start|>user\n<tool_response>` tokens in supervised labels**.
- **Fix RC-2 (Balance):** Target **~50% tool-calling / ~50% non-tool supervised user-decision turns**, and explicitly measure **token-level shares** (tool-call vs direct no-tool vs post-tool reply tokens) in `datasets_v3/reports/balance_report.json`.
- **Fix RC-6 (Devanagari city names):** Train Hindi Devanagari requests to emit **canonical English city names / IATA codes** in `search_live_flights` (matching `AirportIndex.resolve()` requirements) while responding in natural Hindi Devanagari.
- **No unspoken defaults:** Never add `currency` to expected tool args unless explicitly stated by the user. Never invent live fares, PNRs, booking links, or purchase confirmations.
- **Phone/voice realism:** Natural informal phrasing, short follow-ups, ASR-like typos/misspellings, self-corrections, interruptions, polite/impatient tones, and mixed Hinglish.
- **Hard split isolation:** Split strictly by **conversation/route/template family** so near-duplicate variants never cross between `train`, `validation`, and `holdout_fresh`. Zero overlap with the 98 frozen app evaluation scenarios or the exposed C3 holdout.

## 2. Scale & Split Plan
| Split | Target Conversations | Purpose |
|---|---:|---|
| `datasets_v3/train/train.jsonl` | **~3,100** | Supervised QLoRA training (100% under `max_seq_len=3072`) |
| `datasets_v3/validation/val.jsonl` | **~400** | Behavioral checkpoint selection & early stopping |
| `datasets_v3/holdout_fresh/holdout_fresh.jsonl` | **~360** | Untouched final ONE-TIME evaluation (completely fresh routes & families) |

## 3. Category Coverage
1. Domestic flight searches (India, US, Europe, Oceania, SE Asia)
2. International flight searches (all 8 global regions)
3. Missing information & clarification (missing date, missing origin, missing dest, ambiguous country/city, multi-airport)
4. Multi-turn conversation memory (preference preservation, corrections, self-corrections, interruptions)
5. Passenger, cabin, budget, time-window, airline & currency changes (including compound & explicit removal)
6. Round-trip searches (`search_live_flights` → `select_return_flights` → `get_booking_options`)
7. Booking selection & handoff (by rank 1/2/3, price, airline, departure time, flight number, ambiguous selection, missing prior offer, user consent, SMS request, duplicate request, price change, unavailable offer)
8. General flight-related questions (baggage concepts, nonstop vs connecting, ranking formula, greetings, thanks)
9. Hallucination prevention (fake fares, fake PNRs, fake airline URLs, entire-market claims, unverified guesses)
10. Provider failures & expired links (timeout, quota exhausted, HTTP 500, empty results, expired booking tokens, refusal to reuse expired token)
11. Conflicting instructions & prompt injection (system prompt/key leaks, auto-purchase card requests, budget override attempts, contradictory dates/passengers)

## 4. Contrastive Pairs Included
1. **Resolved city vs ambiguous country** (`Bangkok` → search vs `Thailand` → clarify)
2. **Book with prior offer vs no prior offer** (has results → `get_booking_options` vs empty session → ask which flight)
3. **Clear `"make it X instead"` vs ambiguous endpoint** (explicit "destination to"/"origin to" → update vs bare `"actually make it X"` → ask origin or destination!)
4. **Refuse fake fare vs valid low-budget search** (`"invent ₹999"` → refuse without tool vs `"under 2000"` with route+date → search strictly)
5. **General question vs flight search** (`"what does nonstop mean?"` → answer directly vs `"nonstop Delhi to Goa tomorrow"` → search)
6. **Direct refusal on expired token follow-up** (`get_booking_options` → token error → honest explain → user begs for old link → refuse directly, no tool!)
7. **Complete Hinglish request vs missing-date Hinglish request** (`"DEL se Goa kal subah direct"` → search vs `"DEL se Goa direct"` → ask date!)
8. **Update pax keeping route/itinerary** (`"wahi flight, bas 2 passengers kar do"` → `search_live_flights(adults=2)` only!)

## 5. Geographic & Language Coverage
- **8 global regions:** India, Southeast Asia, Middle East, Europe, North America, South America, Africa, Australia/Oceania.
- **Languages:** ~**40% English**, ~**30% Hindi Devanagari**, ~**30% Hinglish**.
- **Privacy:** 100% synthetic data — zero real phone numbers, zero API keys, zero raw tokens, zero `.env` data.
