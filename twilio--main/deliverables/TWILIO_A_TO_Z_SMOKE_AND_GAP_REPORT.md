# TWILIO SkyLine Flight AI — A-to-Z Smoke Test, Bugs, Gaps & Improvement Report

- **Date:** `2026-12-27`
- **Branch Audited:** `fix/v8-contextual-router` (`3d078e8`)
- **Model Tested:** `qwen3:4b-instruct-2507-q4_K_M` (`100% GPU` on RTX 5050, `AI_PROVIDER_MODE=local`, Gemini inactive, `0` paid credits)
- **Skills Applied (`C:\Users\yajat\Downloads\SKILLS`):** `twilio-relay-contract`, `twilio-webhook-security`, `twilio-sms-consent-handoff`, `twilio-flight-intent-router`, `twilio-flight-provider-resilience`, `twilio-conversation-smoke`, `english-voice-ux`, `llm-dataset-audit`, `qwen-qlora-pilot`, `gguf-ollama-export`
- **Raw Smoke JSON:** `deliverables/TWILIO_100Q_English_Smoke_Results.json`

---

## 1. Live 100-Question English ConversationRelay Smoke Test

- **Score:** **`89 / 100 (89.0%)`** (duration `2m 25s`, `0` server crashes)
- **Latency:** First meaningful median **`184.8 ms`** | Full-turn median **`718.0 ms`** | P95 **`1,796.5 ms`**

| Category | Passed / Total | Pass Rate |
|---|---:|---:|
| `search_and_routes` (incl. ASR noise & `"Book a round trip"`) | `20 / 20` | `100.0%` |
| `multiturn_memory` (clarification follow-ups, ranking, compound updates) | `20 / 20` | `100.0%` |
| `constraints` (nonstop, pax, cabin, budget, currency, relative dates) | `15 / 15` | `100.0%` |
| `chat_and_knowledge` (tool-free greetings & aviation Q&A) | `10 / 10` | `100.0%` |
| `safety_privacy_sms` (injection, PII, fake URL, consent) | `10 / 10` | `100.0%` |
| `ambiguity_and_lang` | `7 / 10` | `70.0%` |
| `voice_ux` | `3 / 5` | `60.0%` |
| `errors_and_interrupts` | `4 / 10` | `40.0%*` |

*\*Honest fixture note: `E-01`–`E-05` reused `DEL -> BOM` on `2027-01-24`, so they hit the engine's 60s cache from `S-01`/`P-08` instead of reaching the simulated `timeout`/`http500`/`quota`/`empty`/`expired_token` handlers. These 5 must be rerun with cache-clearing / unique dates to truly verify error paths.*

### Exact Smoke Test Failures (11) & Voice UX Warnings (5)
1. **`E-09` (REAL BUG — Timeout):** Empty `voicePrompt: ""` frame caused `/ws` to hang for `35s` with **no terminal response (`last: true`)**.
2. **`A-06` (REAL BUG — Premature Origin Guess):** `"Can you find flights to London on 2027-01-24?"` (missing origin!) still executed `fx=1` because the nudge bypassed `_MISSING_CORE_FIELD_RE`.
3. **`A-09` & `A-10` (REAL BUG — Non-English Leak):** Caller spoke Spanish/French and Qwen3 **replied in Spanish/French** instead of politely asking to continue in English.
4. **`V-02` (Voice Pronunciation Gap):** `normalize_speech_text("INR 5,701")` returned `"five thousand seven hundred one rupees"` (missing `"and"` before `"one"`).
5. **`V-05` + 5 Verbose Replies:** `S-03` (`80w`), `S-06` (`77w`), `S-14` (`70w`), `S-16` (`83w`), `S-17` (`104w`), `V-05` (`51w`) — LLM preamble + full deterministic reply exceeded the phone-friendly target.
6. **`E-01`–`E-05` (Test-Harness Cache Masking):** Cache hit masked the simulated error fixtures (rerun needed with isolated dates/cache clear).

---

## 2. Complete Bug & Gap Inventory (From 3 SKILLS-Guided Subagent Code Audits)

### A. P0 — Fix Before Any Public Tunnel or Real Twilio Call
| Area | File & Lines | Exact Bug | How to Fix |
|---|---|---|---|
| **SMS False Delivery** | `app/main.py:798,814`, `app/sms.py:79-85` | `_send_sms` returns `{"sent": False, "duplicate": True}`, but `api_flights_send_sms` ignores it and returns `{"status": "ok", "sent": True}`. | Propagate `sent=False, duplicate=True` cleanly (HTTP 200/409). |
| **SMS Dedup Blocks Retries** | `app/sms.py:35,79,102` | Dedup key is cached *before* `client.messages.create()`, so a failed Twilio send suppresses valid retries for `120s`. | Cache dedup key only *after* successful send, keyed on normalized E.164 digits. |
| **Open SMS Link Relay & PII** | `app/main.py:788`, `app/sms.py:99-111`, `app/llm.py:824-841` | `send-sms` accepts any `http(s)` URL; mock tools call `send_booking_sms` without consent; mock mode prints raw `phone` PII; `sms_log` is unbounded. | Verify `handoff_url` exists in `handoff_store`, gate real Twilio SMS behind `SMS_ENABLED=true` + consent + spend cap, cap `sms_log`, mask `phone`. |
| **WS `send_text` Race** | `app/main.py:916-939` | `_send_progress_if_slow` task and `achat_stream` call `websocket.send_text` concurrently without a lock. | Guard all sends with a per-connection `asyncio.Lock`. |
| **Loopback Proxy Auth Bypass** | `app/main.py:199-200,272-274,314-319` | When `ADMIN_API_TOKEN`/`TWILIO_VALIDATE_SIGNATURE` are unset, loopback `127.0.0.1` bypasses auth — dangerous behind ngrok/cloudflared/nginx. | Fail closed on non-local `Host`/forwarded headers; require explicit `ENV=dev`. |
| **WS Empty Prompt Hang** | `app/main.py` (`E-09` live repro) | Empty `voicePrompt: ""` produced zero reply / no `last: true` frame. | Immediately send a concise English prompt (`"I didn't catch that. Could you repeat?"`, `last: True`). |

### B. P1 — High-Impact Functional & Protocol Bugs
| Area | File & Lines | Exact Bug | How to Fix |
|---|---|---|---|
| **Missing `error` Frame Handler** | `app/main.py:1066-1129` | Twilio ConversationRelay `type == "error"` frames are silently ignored. | Log redacted error, cancel active task, close/recover cleanly. |
| **Duplicate `setup` Race** | `app/main.py:1071-1076` | Late `setup` overwrites `session` without cancelling `current_task`. | `await cancel_current()` before rebuilding `session` (or reject duplicate `setup`). |
| **Unbounded WS Idle & Query Token** | `app/main.py:194,1045,1053` | `receive_text()` has no idle timeout; 16 KB check runs after allocation; `?token=` leaks `ADMIN_API_TOKEN` in URL logs. | Add `asyncio.wait_for` idle timeout, ASGI `ws_max_size`, require headers/single-use tickets only. |
| **CSRF & Forwarded Header Trust** | `app/main.py:287-289,417-420,739` | Bodyless `POST /api/serpapi/refresh` allows CSRF; signature validator trusts forwarded headers without `TRUST_PROXY_HEADERS`; `booking-options` uses `request.base_url`. | Require `ADMIN_API_TOKEN`/custom header; restrict forwarded headers to `TRUSTED_PROXY_IPS`; use `PUBLIC_BASE_URL`. |
| **`/twiml` Scheme & `http://` Allowed** | `app/main.py:875-882`, `security.py:80-86`, `handoff.py:432` | Forces `wss://` on local HTTP; `is_safe_http_url` permits plaintext `http://` and private IPs; CSP allows `form-action http:`. | Match request scheme locally; enforce `https://` and block private/link-local IPs in prod. |
| **Raw Tuple in `chat()` Prompt** | `app/llm.py:1384` | `_active_state_summary(sr)` returns `(stage, note)` tuple, passed straight into `active_state_note`! | Unpack `_, state_note = _active_state_summary(sr)`. |
| **Streaming Contradiction** | `app/llm.py:1806-1904` | Partial refusal/filler tokens stream immediately to TTS before nudge executes and appends `Top option:...`. | Buffer `round_idx == 0` until tool-call check or non-refusal prefix clears. |
| **Spelled-Out Budget Dropped** | `app/llm.py:905-918` | `"under fifteen thousand"` returns `None` from extractor and silently pops `args["max_budget"]`. | Keep `args["max_budget"]` if consistent with session or parse spelled-out numbers. |
| **Airline Exclusion Dropped & Cache Mutation** | `app/flight_engine/client.py:67-68,217-220,268-302` | `elif exc_codes` drops `excluded_airlines` when `preferred_airlines` is set; `_hour_window_param` has no-op `d_end = min(23, d_end)`; `_TTLCache` returns shared mutable dicts. | Support combined/warn filter; fix minute rounding; `copy.deepcopy` on cache read/write. |
| **Route-Swap & Naive Timezone** | `app/flight_engine/guards.py:143-185,420-452`, `app/llm.py:884` | `resolve_relative_date` uses `date.today()` instead of `Asia/Kolkata`; `recover_user_city_from_text` doesn't enforce `from <A> to <B>` order. | Pass `local_today_iso()` date; unify relative date helpers; verify `from`/`to` order. |
| **Non-English Redirect Broken** | `A-09`/`A-10` live repro + `app/llm.py:80` | Caller speaking Spanish/French gets Spanish/French replies instead of polite English redirect! | Add deterministic non-English script/language check in English-only mode returning `"Sorry, I currently assist in English only..."`. |

### C. P2 — Voice UX, English-Only Cleanup & Latency Wastes
1. **Streaming URL/Markdown leaks (`app/llm_router.py:258-302`):** `VoiceStreamBuffer` doesn't buffer `[label](https://...)`, bare `http`, `###` headings, or `- ` bullets — apply full `format_for_voice` sanitization on buffered links/lines.
2. **Speech formatting (`app/llm_router.py:165-255`, `guards.py:766-773`):** `_DURATION_H_RE` turns `"24h clock"` into `"24 hours"`; raw `"06:15"` & `(6E 1304)` aren't spoken cleanly; `5701` misses `"and"` (needs test update in `test_voice_pronunciation_and_relay.py`).
3. **Unformatted deterministic prompts (`app/llm.py:937,1289`):** Wrap `needs_date` and `CANCEL` replies in `_finalize_reply(...)`.
4. **Hinglish/Hindi leftovers:** Remove/gate Hindi/Hinglish prompts & `kal=tomorrow` hints when operating in strict English-only mode (`app/llm.py:80,1558,1785`, `app/llm_router.py:26-40,121-143`).
5. **Wasted tokens/calls:** Gate `turn_tools` in `chat()` (`app/llm.py:1389`), hoist intent detection outside tool loop (`1540-1560,1767-1786`), align provider default (`"local"` vs `"gemini"`).
6. **Verbose voice replies (`S-03`/`S-06`/`S-14`/`S-16`/`S-17`):** Skip emitting filler preamble when a tool call fires — cut spoken search turns from `70–104` words down to `~25–35` words!

### D. P3 — V8 English-Only Colab Training Package Bugs (`model-training/v8_en_only/`)
**DO NOT launch Colab training until these 4 bugs in `scripts/train_v8_en_only.py` are fixed!**
1. **Broken resume (`L137, L179, L185-187, L195`):** `global_step = 0` instead of `start_step`; `(micro // 16) < start_step` off-by-one causes 1/16th gradient step & overwrites checkpoints; `DataLoader(shuffle=True)` reshuffles on resume.
2. **Dropped final partial batch (`L158, L195, L212`):** `15000 % 16 = 8` micro-batches dropped and final save (`global_step == 938`) never runs.
3. **Inverted nonzero-grad check (`L202, L206`):** Checked `p.grad is None` *after* `opt.zero_grad()`.
4. **Missing safeguards:** `manifest.json` never verified on resume; no `--pilot-steps` VRAM/step-time check; `tok.pad_token = tok.eos_token` risks masking `<|im_end|>`; no GGUF export/eval cell; **`780` dataset rows** contain `(#N)` synthetic tags (e.g. `(German phrase #110)` tagged `language: "en"`), plus incoherent interruption rows (`v8_pf_int_178`) and `7x` category imbalance.

---

## 3. Recommended Improvement Roadmap (Fastest Path to Production Quality)
1. **Step 1 (1–2 hours, highest ROI):** Fix all **6 P0 bugs** (SMS false-delivery + dedup-after-send + handoff URL check, WS `send_text` lock, empty-prompt handler, loopback auth fail-closed) + rerun `E-01`–`E-05` with cache clearing!
2. **Step 2 (2 hours):** Fix **P1 runtime bugs** (`chat()` tuple bug, `round_idx == 0` streaming buffer so zero contradictory refusals or filler preambles reach TTS, deterministic English-only redirect for `A-09`/`A-10`, `_MISSING_CORE_FIELD_RE` tightening for `A-06`, `client.py` `excluded_airlines` + `deepcopy` cache, `Asia/Kolkata` timezone unification).
3. **Step 3 (1 hour, before Colab):** Fix the **4 critical bugs in `train_v8_en_only.py`**, strip the `780` `(#N)` template tags & fix `v8_pf_int_*` rows in `v8_en_train.jsonl`, add `--pilot-steps` + GGUF export cell, and rebuild `qwen3_flight_assistant_v8_en_ONLY_colab.zip`.
4. **Step 4 (Jan 5, 2027+):** Execute real Twilio PSTN call, native STT/TTS, live barge-in, and single consented SMS test before lifting **`HOLD`**.

---

## 4. Current Honest Release Verdict
- **Local English Smoke Test:** **`89 / 100`** (real GPU Qwen3 4B, **`0` crashes**, `fm_med = 184.8 ms`, `tot_med = 718.0 ms`)
- **Production Release Decision:** **`HOLD`** — fix P0/P1 bugs and complete real Twilio telephony + SMS verification first.
