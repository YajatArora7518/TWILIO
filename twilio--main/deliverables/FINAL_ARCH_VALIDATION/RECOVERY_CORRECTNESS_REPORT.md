# Recovery Correctness Report (`app/recovery.py`)

## Defect Found in `salvage_unambiguous_choice_draft()` at `974c879`

- Previously fell back to `_EXPLICIT_OPT_RE` (`\b(?:option|answer)\s+(?:is\s+)?([A-F])\b`), which could mistakenly salvage **negated options** (`"I think option B is wrong"`) or **intermediate guesses** (`"Let me check option C first"`).

## Fix Implemented

- **Removed** loose `_EXPLICIT_OPT_RE` fallback completely.
- Added `_NEGATED_NEAR_FINAL_RE` guard blocking negated/tentative phrases (`not`, `never`, `wrong`, `incorrect`, `wait`, `maybe`, `might`, `guess`, `suppose`, `if`) near `Final answer: X`.
- Only salvages when there is a **single, non-conflicting, explicit `Final answer: X`** matching `valid_labels`.
- Conflicting markers (`Final answer: A. Wait Final answer: B.`), negated statements, and loose intermediate mentions all return `None`, preferring honest clarification over guessing.

## Regression Cases Added (`tests/test_architecture_upgrade.py`)

- `"Check math: 3*4=12. Final answer: C"` → `"C"`
- `"Final answer: A. Wait Final answer: B."` → `None`
- `"It is not Final answer: B"` → `None`
- `"Maybe Final answer: A"` → `None`
- `"Let me check option C first."` → `None`
- `"I think option B is wrong, checking A."` → `None`
