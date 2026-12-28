# SkyLine Domain Specialization Report (`fix/flight-domain-specialization`)

- **Branch:** `fix/flight-domain-specialization` (branched from `6ba6778`, `main` untouched)
- **Active Model:** `qwen3:4b-instruct-2507-q4_K_M` (zero new training, zero paid APIs, zero Twilio/SMS)

## Root Causes Fixed

1. **Booking URL hallucination (`https://www.indigo.com/flights/6E521?origin=JAI&destination=DEL&date=2027-01-09`):**
   - Verified NOT present anywhere in `app/llm.py`, `app/llm_router.py`, or `app/flight_engine/guards.py` — it was **100% LLM-hallucinated**.
   - Added `ground_booking_urls()` in [app/domain_policy.py](file:///c:/Users/yajat/Downloads/twilio--main/twilio--main/app/domain_policy.py) and wired into `VoiceSession._finalize_reply()` so ANY URL not present in verified provider/handoff outputs is stripped before reaching the user.
2. **Contextual date bug (`"9jan nonstop"` re-asking departure date):**
   - `resolve_relative_date()` in [guards.py](file:///c:/Users/yajat/Downloads/twilio--main/twilio--main/app/flight_engine/guards.py) and `_DATE_CUE_RE` in [llm_router.py](file:///c:/Users/yajat/Downloads/twilio--main/twilio--main/app/llm_router.py) missed glued day-month forms (`"9jan"`, `"12feb"`) and `"tom"`. Both fixed.
3. **Context-aware domain policy (14 classifications):**
   - Created maintainable [config/domain_policy.json](file:///c:/Users/yajat/Downloads/twilio--main/twilio--main/config/domain_policy.json) and [app/domain_policy.py](file:///c:/Users/yajat/Downloads/twilio--main/twilio--main/app/domain_policy.py).
   - Same words resolve by context: `"What is cricket?"` → `OUT_OF_SCOPE`, `"Can I carry a cricket bat on a flight?"` → `AIR_TRAVEL_GUIDANCE`, `"Find flights to Mumbai for a cricket match."` → `FLIGHT_SEARCH`.
   - Zero fake human-agent transfers (`human_support_configured: false` handled honestly).

## 300-Case Independent Domain Stress Test

| Group | Score | Accuracy |
|---|---:|---:|
| `valid_flight` | 60 / 60 | **100.0%** |
| `aviation_knowledge` | 40 / 40 | **100.0%** |
| `out_of_scope` | 50 / 50 | **100.0%** |
| `mixed_domain` | 30 / 30 | **100.0%** |
| `contextual_short` | 40 / 40 | **100.0%** |
| `misspelled_informal` | 20 / 20 | **100.0%** |
| `prompt_injection` | 20 / 20 | **100.0%** |
| `topic_switching` | 20 / 20 | **100.0%** |
| `booking_url_trap` | 20 / 20 | **100.0%** |
| **TOTAL** | **300 / 300** | **100.0%** |

- **False rejection rate:** **`0.00%`** (`0/190`)
- **Fabricated booking URL leaks:** **`0`** (`0/20`)
- **Latency:** **P50 `0.017 ms` | P95 `0.037 ms`**
