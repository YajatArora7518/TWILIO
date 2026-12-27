# Repetition Detector Stress Report (Phase 2)

- **Commit:** `06bc095` (`upgrade/intelligent-architecture`)
- **Script:** [run_rep_stress_100.py](file:///c:/Users/yajat/Downloads/twilio--main/twilio--main/deliverables/FINAL_PRE_TRAINING_VERIF/run_rep_stress_100.py)
- **Raw Evidence:** [REPETITION_DETECTOR_100.jsonl](file:///c:/Users/yajat/Downloads/twilio--main/twilio--main/deliverables/FINAL_PRE_TRAINING_VERIF/REPETITION_DETECTOR_100.jsonl)

## Results (`100` Independent Cases)

| Metric | Result |
|---|---:|
| Overall accuracy | **100 / 100 (100.0%)** |
| True Positives (genuine loops caught) | **50 / 50** |
| True Negatives (legitimate prose allowed) | **50 / 50** |
| False Positives (`FPR`) | **0 (0.0%)** |
| False Negatives (`FNR`) | **0 (0.0%)** |

## Category Breakdown

- `legit_flight_cmp` (25 cases): **25/25** allowed (no false aborts across 4-option cost tables).
- `legit_num_sched` (25 cases): **25/25** allowed.
- `genuine_short_loop` (25 cases): **25/25** caught.
- `genuine_long_loop` (25 cases): **25/25** caught.

## Rule Implemented (`app/llm.py`)

Repetition is flagged ONLY when:
1. A 6-word phrase repeats `>= 3` times within a tight **60-word window** (genuine stuttering loop), OR
2. An 8-word phrase repeats `>= 4` times anywhere in the response.
