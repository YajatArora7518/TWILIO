# Final Independent Evaluation Status

## Explicit External Dependency

- **Untouched Private Holdout Ready:** `model-training/v8_en_only/blind_holdout_PRIVATE/` (`blind_1000_en_questions.jsonl` + `blind_200_en_calls.jsonl`).
- **Status:** **PENDING** — held untouched until after the external GPU pilot (`EXTERNAL_GPU_PILOT_PACKAGE.zip`) is trained, evaluated on `v8_en_dev.jsonl`, and frozen.
- **No tuning against the holdout** has been performed.
- **No fabricated scores** are reported for the `1,000 + 200` suite.

## Verified Independent Results Currently on Disk

- **700-Execution Audit (`3bbec32`):** **`640/700 (91.4%)`** | Stage A Raw **`171/200 (85.5%)`** | Stage B **`169/200 (84.5%)`** | Stage C **`100/100 (100.0%)`** | Stage D **`200/200 (100.0%)`** | `0` exceptions.
- **Upgraded Architecture Stage B Re-run (`upgrade/intelligent-architecture`):** **`180/200 (90.0%)`**, fmt `188/200`, retries `32`, `exc=0`, `med=1,093.9 ms` (`old_fail→new_ok=13`, `old_ok→new_fail=2`; `RC→PC=156`, `RC→PI=15`, `RI→PC=24`, `RI→PI=5`).
