# Repository Map & Agent Guidelines (`twilio--main`)

This root file documents exact folder placement so code, configs, skills, models, and reports stay cleanly organized.

## Top-Level Structure

| Path | Purpose | Tracked in Git |
|---|---|---|
| `.agents/` | Antigravity workspace customizations (`rules/`, curated `skills/`) | Yes |
| `AGENTS.md` | This repository map & agent entry guide | Yes |
| `twilio--main/app/` | Production FastAPI backend, `VoiceSession`, routing, memory, knowledge, recovery, domain policy, flight engine | Yes |
| `twilio--main/config/` | Single-source-of-truth runtime policies (`domain_policy.json`) | Yes |
| `twilio--main/static/` | Web dashboard UI | Yes |
| `twilio--main/tests/` | Automated `pytest` regression suite (`559+` tests) | Yes |
| `twilio--main/scripts/` | Evaluation, smoke-test, and benchmark scripts | Yes |
| `twilio--main/deliverables/` | Organized milestone reports, notebooks, and pilot builders | Selectively (`*.jsonl`/`*.zip` gitignored) |
| `twilio--main/talk.py` | Direct interactive terminal chat using `VoiceSession` | Yes |
| `model-training/` | Versioned datasets, configs, and external-GPU training scripts (`blind_holdout_PRIVATE/` isolated) | Scripts/configs only |
| `SKILLS/` | External bulk skill library & `multi_model_orchestrator.py` (query on demand via `skill_lookup.py`) | No (gitignored) |
| `.venv/` | Shared Python virtual environment | No (gitignored) |

## Quick Commands (PowerShell)

```powershell
# Run full test suite
cd twilio--main; ..\.venv\Scripts\python.exe -m pytest tests -q

# Start FastAPI server (http://127.0.0.1:8000)
cd twilio--main; .\start_assistant.ps1

# Interactive terminal chat (requires Ollama running qwen3:4b-instruct-2507-q4_K_M)
cd twilio--main; ..\.venv\Scripts\python.exe talk.py

# On-demand lookup in bulk SKILLS library
python SKILLS\skill_lookup.py search "flight"
```
