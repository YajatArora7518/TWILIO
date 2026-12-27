# V8 English-Only — Qwen3-4B-Instruct-2507 QLoRA Training Package

## Scope
- **100% English-only** training & dev datasets (zero Hindi/Hinglish rows).
- Includes informal English, ASR errors, incomplete sentences, multi-turn corrections (2–10 turns), and polite English redirects for unsupported languages.
- **No laptop GPU training** — designed exclusively for Google Colab (T4 / L4 / A100).
- **Blind Isolation:** `blind_holdout_PRIVATE/` (`1,000` unseen English questions + `200` unseen multi-turn English calls) is strictly excluded from this ZIP and from Git.

## Quick Start (Colab)
1. Open `train_qwen3_flight_assistant_v8_en_only.ipynb` in Google Colab with a GPU runtime (L4 or A100 recommended; T4 works with BF16->FP16 auto-fallback).
2. Upload `qwen3_flight_assistant_v8_en_ONLY_colab.zip` to `/content/`.
3. Run all cells. Checkpoints (adapter + optimizer + scheduler + RNG + SHA-256 manifest) persist to Google Drive every 50 steps and auto-resume after runtime disconnects.

## Rollback & Production Status
- Local production baseline (`fix/v8-contextual-router` @ `3d078e8`, **`340/340` pytest**, **`105/105` English on 120-call dev rerun**) remains completely untouched.
- Production release remains **`HOLD`** until real Twilio PSTN calls, native STT/TTS, live interruptions, and consented SMS delivery are verified on or after January 5, 2027.
