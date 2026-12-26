# Development Freeze & Model Rollback Procedure

**Freeze Date:** 2026-12-26  
**Status:** **Development Frozen — `PASS` (Local Hardened) | Production Telephony — `HOLD` (Pending Jan 5, 2027 Twilio Verification)**  
**Frozen Code Commit:** `4d8a7184737b25035b4b7d8ef760fec226dfdbcd` (`4d8a718`)  
**Recoverable Git Tag:** `freeze-pre-twilio-4d8a718` (pinned strictly to `4d8a718`)  
**Development Branch:** `fix/conversation-runtime`  
**Protected Branch:** `main` (`fe2a1ca` — **do not merge until real Twilio call & SMS verification passes**)

---

## Verified Baseline at Freeze (`4d8a718`)

- **Automated pytest suite:** `311 / 311 PASS` (`21.63s`, mocked transports, `0` API credits)
- **Active local LLM:** `qwen3:4b-instruct-2507-q4_K_M` (`0edcdef34593`, `2.5 GB`, Ollama local only)
- **Cloud LLM fallback:** **Inactive** (`AI_PROVIDER_MODE=local`, `gemini_active: false`)
- **60-minute local stability soak (`reports/STABILITY_60MIN_REPORT.json`):** `3,604.4s`, `1,077` turns, `0` errors, `0` leaks, `0` isolation violations, median `656.4 ms`, P95 `1,929.8 ms`, VRAM `3,124–3,128 MiB`, GPU temp `31–37 °C`
- **60-case behavioral & 16-turn extended suite (`reports/BEHAVIORAL_60_AND_EXTENDED_REPORT.json`):** `SEARCH 20/20`, `CLARIF 20/20`, `MEMORY 20/20`, round-trip `ok=True`, `EXTENDED_16 16/16`
- **Voice pronunciation & streaming audit (`reports/FINAL_PREPROD_VOICE_AUDIT.json`):** `₹5,700` → `"five thousand seven hundred rupees"`, `2h 15m` → `"2 hours and 15 minutes"`, `layover_warm` TTFT `72.0 ms`, `cheapest_voice_fastpath` `0.4 ms`, barge-in cancel `True`, session isolation `True`
- **Dashboard visual/interactive (headless Chrome CDP):** Desktop (`1440×900`) & Mobile (`390×844`) — `0` console/network errors, `horizOverflow: false`
- **Clean GitHub clone install:** Verified (`.env` absent, auto-creates empty SQLite schema with zero demo data)
- **Training artifacts:** All 13 archives preserved untouched under `model-training/exports/` (V3/C3/V4/V5/V6)

> **Not production-ready yet:** Real Twilio PSTN ConversationRelay calls and live SMS delivery remain pending until on or after **January 5, 2027**. See [PENDING_VERIFICATION.md](PENDING_VERIFICATION.md).

---

## Isolated Future Fine-Tuned Model Replacement Procedure

**Never overwrite or delete `qwen3:4b-instruct-2507-q4_K_M`.** Keep all model experiments isolated from this frozen branch and tag:

1. **Branch & worktree isolation:**
   ```powershell
   git checkout -b exp/custom-model-eval freeze-pre-twilio-4d8a718
   ```
2. **Import candidate under a distinct Ollama tag:**
   ```powershell
   # Example only — do NOT overwrite qwen3:4b-instruct-2507-q4_K_M
   ollama create flight-assistant:candidate -f path\to\Modelfile
   ollama list
   ```
3. **Run isolated validation gates (0 Twilio / 0 SerpApi credits):**
   - Switch `LOCAL_LLM_MODEL=flight-assistant:candidate` in a test shell only (do **not** edit `.env` until approved):
     ```powershell
     $env:AI_PROVIDER_MODE = "local"
     $env:LOCAL_LLM_MODEL = "flight-assistant:candidate"
     ..\.venv\Scripts\python.exe -m pytest -q tests/
     ..\.venv\Scripts\python.exe scripts\eval_60_behavioral_and_extended.py
     ..\.venv\Scripts\python.exe scripts\verify_voice_relay_live.py
     ```
   - Compare every metric against `4d8a718` (`311/311` pytest, `60/60` behavioral, `16/16` extended, `0` critical regressions, untouched holdout accuracy beating base).
4. **Promote only with explicit approval:**
   - Update `LOCAL_LLM_MODEL` in `.env` and `start_assistant.ps1`.
   - Record before/after evidence in `CHANGELOG.md` and run a new freeze tag before any live call test.

---

## Rollback Commands (Fast Recovery to Frozen Baseline)

### A. Roll back a candidate model (no Git changes needed)
```powershell
# 1. Restore baseline model env variable in .env and active shell
$env:AI_PROVIDER_MODE = "local"
$env:LOCAL_LLM_MODEL = "qwen3:4b-instruct-2507-q4_K_M"

# 2. Confirm baseline model is still present in Ollama
ollama list

# 3. Restart local server cleanly (Ctrl+C in old window first)
.\start_assistant.ps1
```

### B. Roll back code to the exact frozen commit (`4d8a718`)
```powershell
# Non-destructive inspection / recovery on a new branch (never force-push main!)
git fetch origin --tags
git checkout -b rollback/pre-twilio-4d8a718 freeze-pre-twilio-4d8a718

# Verify exact baseline tests pass (0 credits)
cd twilio--main
..\.venv\Scripts\python.exe -m pytest -q tests/
```

### C. Remove an unwanted candidate Ollama tag (optional cleanup)
```powershell
# Only remove candidate tags — NEVER remove qwen3:4b-instruct-2507-q4_K_M
ollama rm flight-assistant:candidate
```

---

## Pending Verification (Resume On or After January 5, 2027)

Refer to [PENDING_VERIFICATION.md](PENDING_VERIFICATION.md) for the full real-world checklist:
1. Production `.env` security config (`ADMIN_API_TOKEN`, `TWILIO_VALIDATE_SIGNATURE=true`, HTTPS `PUBLIC_BASE_URL`).
2. Real inbound Twilio ConversationRelay PSTN call, voice spacing, live TTS pronunciation (`₹5,700` → `"five thousand seven hundred rupees"`), barge-in, DTMF, one-way & round-trip voice search, post-reset stale check.
3. Single consented live SMS handoff delivery test.
4. Booking handoff expiry (`HTTP 410`) and no auto-purchase confirmation.
5. Manual Chrome desktop/mobile sanity check against live host.
