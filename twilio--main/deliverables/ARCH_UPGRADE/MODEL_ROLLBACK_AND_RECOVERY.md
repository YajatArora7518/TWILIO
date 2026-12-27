# Model Rollback and Recovery Procedure

## Preserved Git Checkpoints

| Branch / Tag | Commit | Purpose |
|---|---|---|
| `checkpoint/pre-arch-upgrade` | `a93efb4` | State immediately before `upgrade/intelligent-architecture` |
| `fix/reasoning-pipeline-repair` | `a93efb4` / `3bbec32` | Frozen candidate `3bbec32` + 700-audit baseline |
| `fix/xh500-autonomous-repair` | `39f5d81` | Typed transactional reasoning rollback checkpoint |
| `fix/weakness-stress-qa` | `9d96b7b` | Audited stress-QA baseline |
| `fix/qa-autonomous-repair` | `1dc171e` | Pre-XH500 baseline |

## Instant Code Rollback

```powershell
# Roll back working branch to pre-architecture-upgrade state:
git checkout checkpoint/pre-arch-upgrade
# Or roll back to the frozen 700-audit candidate:
git checkout 3bbec32
```

## Model Identity & Recovery

- **Active Ollama model:** `qwen3:4b-instruct-2507-q4_K_M` (`digest=0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0`)
- All fine-tuning experiments and checkpoints in `model-training/` remain isolated and untouched.
- Never overwrite the base Ollama tag; any promoted fine-tuned model must use a separate tag (e.g. `flight-assistant:v8-en`) so rollback is a single `.env` change (`LOCAL_LLM_MODEL=qwen3:4b-instruct-2507-q4_K_M`).

## Conversation Recovery vs Model Recovery

- **Conversation recovery:** handled at runtime by `app/recovery.py` (`RecoveryManager` — bounded retry, draft salvage, history compaction, honest clarification).
- **Model/checkpoint recovery:** handled separately via Git checkpoints and immutable Ollama model digests/tags.
