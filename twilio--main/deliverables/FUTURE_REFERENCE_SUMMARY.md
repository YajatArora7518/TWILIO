**Repository reference — 29 December 2026**

Paths below are relative to the inner `twilio--main/` application directory. This was a read-only inspection; `.env` was not read, and no tests or services were run.

### 1. Architecture & core modules

| Module | Responsibility |
|---|---|
| `app/main.py` | FastAPI dashboard/API, `/health`, Twilio `/twiml`, ConversationRelay `/ws`, booking handoffs, authentication and rate limits. |
| `app/llm.py` | `VoiceSession`: per-conversation orchestration, tool execution, streaming, deterministic replies, memory, recovery and output formatting. |
| `app/llm_router.py` | Provider configuration, contextual intent routing, tool eligibility, provider health/fallback and speech formatting. |
| `app/flight_engine/` | SerpApi Google Flights integration: airport resolution, validated models, search, ranking, session/cache management, booking options and secure handoffs. |
| `app/memory.py`, `context_manager.py` | Structured trip state and token-budgeted prompts that prioritize instructions, current state and the current request. |
| `app/knowledge.py`, `reasoning.py`, `recovery.py` | Local reference knowledge, deterministic calculations/flight comparisons, bounded recovery. |
| `app/domain_policy.py` | Context-aware scope classification and URL grounding. |
| `app/flights.py`, `seed.py`, `sms.py` | SQLite/mock flight operations, database initialization and SMS handling. Mock functionality is separate from live search. |

### 2. Active local model & domain policy

- **Configured local model:** Ollama `qwen3:4b-instruct-2507-q4_K_M`, OpenAI-compatible endpoint `http://127.0.0.1:11434/v1`; default context **4096**, keep-alive **5m**.
- Runtime code defaults to `AI_PROVIDER_MODE=local`; Gemini and automatic fallback remain supported. Actual running configuration was not inspected.
- `config/domain_policy.json` defines **SkyLine**, language `en`, policy version `1.0.0`.
- Scope covers flight discovery, comparisons, selections, booking handoffs, baggage, airports, travel documents and brief social exchanges. Unrelated requests are redirected; incidental travel wording does not authorize an unrelated task.
- Contextual trip replies remain in scope. Human support is **not configured**; the assistant must not claim a transfer, ticket confirmation, PNR or invented booking link.

### 3. Key safety guards

- **URL grounding:** `ground_booking_urls()` replaces detected URLs absent from an exact verified-URL allowlist with `[unverified link removed]`. `VoiceSession._finalize_reply()` applies this guard; voice formatting also removes spoken URLs. The session allowlist starts empty—do not assume every valid booking URL is automatically retained.
- **Contextual dates:** routing preserves tool access for replies such as “Tomorrow” after a date question. `flight_engine/guards.py` resolves relative dates against a reference date/configured local date, including month/year/leap transitions; the local-date default is **Asia/Kolkata**. Missing-date guards prevent silently assumed search dates.
- **Multi-turn training loss:** V2’s trainer uses character offsets in the complete Qwen chat serialization to supervise **every assistant response**, intermediate tool-call names/arguments and assistant EOS. System, user, tool-result and padding tokens use label **`-100`**. This is training behavior, not an inference guard.
- Additional protections include validated tool arguments, deterministic fare/constraint handling, bounded retries, repetition detection, URL safety checks and secret redaction.

### 4. Git checkpoint & V8 corrective pilot status

- **Branch:** `fix/flight-domain-specialization`
- **HEAD:** `97947282d1bd2c5c69fb2902397a4cea541ce1fc` (`9794728`), dated **28 December 2026**.
- Latest commit fixes native BF16 detection—**FP16 on T4**—and multi-turn assistant-only masking; its commit message records **673/673 tool-call rows**.
- **Working tree is dirty:** modified verification reports/scripts and several untracked audit/training artifacts exist. HEAD alone does not describe all local material.

The original **3,000-row V8 Corrective Pilot** received a **NO-GO** diversity audit for template inflation and tool-call concerns. Its replacement, **V8 Corrective V2**, reports **1,539 distinct rows** (**1,385 train / 154 dev**), 39 scenario families, zero exact duplicates, invalid tool calls or measured blind-set overlap.

V2’s reported approval is **external-GPU, 50-step, rank-8 pilot only**. The package includes a seven-cell Colab notebook, executable dev evaluation, an isolated GPU diagnostic and checkpoint archival. Require the forward/backward diagnostic and behavioral evaluation before scaling or promotion. The reviewed evidence does **not establish completed V2 training or deployment**.

Historical results must stay tied to their checkpoints: Stage B at `06bc095` reported **190/200 semantic**, **198/200 format**, with deterministic shortcuts bypassed. The older XH500 audit at `1dc171e` reported substantially weaker integrated performance. Neither is a fresh evaluation of HEAD. Real Twilio/PSTN and SMS production verification remains documented as **HOLD**.

### 5. Run locally

From the inner application directory, with the parent `.venv` installed and Ollama serving the model:

```powershell
# Server: http://127.0.0.1:8000
.\start_assistant.ps1

# Direct terminal conversation; uses VoiceSession without the FastAPI server
..\.venv\Scripts\python.exe talk.py

# Optional WebSocket client; requires the server
.\start_chat.ps1

# Automated tests
..\.venv\Scripts\python.exe -m pytest -v tests/
# Equivalent wrapper:
.\run_tests.ps1
```

`talk.py` supports `/reset` and `exit`. Live searches require SerpApi configuration; telephony/SMS require their respective service configuration. These commands were verified from source, not executed.