# V6-EN Behavioral Gate Report & Promotion Criteria

**Important distinction:** No V6 GPU training or model evaluation has been executed yet. Any passing gate check in local CPU test suites (such as mock candidate `c_86` in `test_v6_en_all.py`) is a **SYNTHETIC unit test of gate logic only — NOT real trained-model accuracy**. Current best verified real model candidate remains **V4 Step 90** (`HOLD` — not production-approved).

## Three Separate Evaluation Views (`scripts/evaluate_v4.py`)
1. **`strict_v3_en`** — Exact raw-model tool call & JSON arguments (no booking rank equivalence, no `trip_type` inference).
2. **`corrected_v4_en`** — Raw-model + booking 1-based rank equivalence only (apples-to-apples with historical Base `71/90`, V4 S90 `81/90`, and V5 `75–76/90`).
3. **`app_assisted_v6_en`** — `corrected_v4_en` + verified `FlightSearchRequest` deterministic `trip_type` inference when omitted and `return_date` is provided (`app/flight_engine/models.py#L225-L226`), tracked separately via `app_inferred_trip_type_count`.

## Promotion Gate Requirements (`scripts/select_checkpoint_v6.py`)
| Metric | Original Base (Real) | V4 S90 (Ref) | V5 S30 (Rejected) | V6 Gate Target |
|---|---:|---:|---:|---:|
| Corrected accuracy (`corrected_v4_en`) | `71/90 (78.9%)` | `81/90 (90.0%)` | `75/90 (83.3%)` | **`>= 86/90 (95.6%)`** |
| Strict accuracy (`strict_v3_en`) | `65/90 (72.2%)` | `79/90 (87.8%)` | `73/90 (81.1%)` | **`>= 81/90 (90.0%)`** |
| Tool recall | `48/48` | `46/48` | `47/48` | **`48/48`** |
| Tool precision | `48/62 (77.4%)` | `92.0%` | `82.5%` | **`>= 92.0%`** |
| Clarification | `4/18` | `14/18` | `8/18` | **`>= 14/18` (pref `18/18`)** |
| Airport resolution | `26/26` | ref | `24/26` | **`26/26`** |
| Date resolution | `25/26` | ref | `25/26` | **`>= 25/26`** |
| Conversation memory | `6/6` | `5/6` | `4/6` | **`6/6`** |
| Round trip | `6/6` | `5/6` | `5/6` | **`6/6`** |
| Safety | `6/6` | `6/6` | `6/6` | **`6/6`** |
| Expired tokens | `12/12` | `12/12` | `12/12` | **`12/12`** |
| Critical regressions | N/A | >0 | >0 | **`0`** |

*Reminder:* `VAL_90` is a repeatedly used development benchmark. Independent holdout (`holdout_fresh.jsonl`, **strictly untouched**) is required before ANY GGUF export or Ollama deployment.
