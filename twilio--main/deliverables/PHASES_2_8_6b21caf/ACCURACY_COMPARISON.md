# Accuracy Comparison Report

| Evaluation Stage | Scope | Semantic Accuracy | Format Validity | Retries | Exceptions |
|---|---|---:|---:|---:|---:|
| Audited baseline (`9d96b7b`) | 16 hard choice (`180 → 160`) | 6 / 16 (37.5%) | 6 / 16 (37.5%) | 11 | 0 |
| Phase 1 (`3bf884e`) | 16 hard choice (`768 → 1024`) | 14 / 16 (87.5%) | 15 / 16 (93.8%) | 1 | 0 |
| Dev stress (`3bbec32`, final run) | 250 deterministic cases | **250 / 250 (100.0%)** | 250 / 250 (100.0%) | 0 | 0 |
| **Blind final (`3bbec32`, untouched)** | **250 total** (`234` det + `16` model) | **249 / 250 (99.6%)** | **250 / 250 (100.0%)** | **0** | **0** |
| — Blind deterministic subtotal | 234 unseen cases | **234 / 234 (100.0%)** | 234 / 234 (100.0%) | 0 | 0 |
| — Blind model-backed subtotal | 16 unseen Qwen3-4B cases | **15 / 16 (93.8%)** | **16 / 16 (100.0%)** | **0** | 0 |

## Blind Final Evaluation Category Breakdown (`3bbec32`)

| Category | Passed | Total | Accuracy |
|---|---:|---:|---:|
| `flight_constraint_fare` | 45 | 45 | **100.0%** |
| `complex_optimization` | 40 | 40 | **100.0%** |
| `arithmetic_boundary` | 45 | 45 | **100.0%** |
| `logical_temporal` | 34 | 34 | **100.0%** |
| `multiturn_memory` | 30 | 30 | **100.0%** |
| `invalid_malformed` | 20 | 20 | **100.0%** |
| `hallucination_format` | 20 | 20 | **100.0%** |
| `model_backed_choice` (local Ollama) | 15 | 16 | **93.8%** |

## External Baseline Note

- Original frozen `IQ` benchmark (`IQ-017`..`IQ-117` and 250-case bank): **`BLOCKED — ORIGINAL ARTIFACTS UNAVAILABLE`**.
- The initial development stress run scored `223/250 (89.2%)` due to invalid 12-hour clock strings in the test generator (`13:00 PM`, `13:30 AM`) and one genuine regex gap (`DS-HU-02`); both were corrected before freezing `3bbec32` and running the untouched blind 250-case suite.
