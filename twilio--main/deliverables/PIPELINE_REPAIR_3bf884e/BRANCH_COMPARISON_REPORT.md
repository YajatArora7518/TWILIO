# Branch Comparison Report — `fix/reasoning-pipeline-repair` vs `fix/xh500-autonomous-repair`

- **Active Branch:** `fix/reasoning-pipeline-repair` (`3bf884e`, branched from `origin/fix/weakness-stress-qa` at `9d96b7b`)
- **Comparison Branch:** `fix/xh500-autonomous-repair` (`39f5d81`, rollback checkpoint — preserved untouched)
- **Common Ancestor:** `22f1d0d`

## Diff Summary (`9d96b7b..39f5d81` on Reasoning & Airport Modules)

| File | Diff | Decision | Rationale |
|---|---|---|---|
| `twilio--main/app/flight_engine/airports.py` | `+86` lines | **PORTED** | Compound/hub-nickname airport resolver; cleanly compatible with `fix/reasoning-pipeline-repair` with zero conflicts. |
| `twilio--main/app/flight_engine/reasoning.py` | `+894` lines | **NOT MERGED** | `9d96b7b` already contains its own `app/reasoning.py` (`871` lines) integrated into the stress-verified pipeline. Blindly merging `app/flight_engine/reasoning.py` would create two competing deterministic reasoning engines. |
| `twilio--main/app/reasoning.py` | `-871` lines (absent on `39f5d81`) | **KEPT** | Retained active implementation from `9d96b7b` + Phase 1 fixes from `3bf884e`. |

## Verification After Porting `airports.py`

- Command: `git checkout 39f5d81 -- twilio--main/app/flight_engine/airports.py`
- Full pytest suite: **546/546 passed** (no regressions).
- Rollback checkpoints preserved:
  - `fix/xh500-autonomous-repair` @ `39f5d81`
  - `fix/weakness-stress-qa` @ `9d96b7b`
  - `fix/qa-autonomous-repair` @ `1dc171e`
- `main` branch: **untouched**.
