---
description: Core SkyLine Flight AI Assistant engineering, model, safety, and domain standards.
trigger: always_on
---

# SkyLine Project Standards

- **Active Local Model:** `qwen3:4b-instruct-2507-q4_K_M` (`http://127.0.0.1:11434/v1`, `OLLAMA_NUM_CTX=4096`). Never switch to cloud LLMs or overwrite the base Ollama tag.
- **English-Only Scope:** Keep responses, prompts, and training datasets strictly English-only.
- **Strict Flight Domain:** Use `twilio--main/config/domain_policy.json` as the single source of truth via `twilio--main/app/domain_policy.py`. Never hardcode benchmark Q&A pairs or topic-specific blacklists.
- **Safety & Grounding:** Never fabricate booking URLs, PNRs, ticket confirmations, or human-agent transfers (`ground_booking_urls()` enforces verified URLs). Never read or expose `.env`.
- **Hardware Protection:** Never run QLoRA/fine-tuning on the local RTX 5050 Laptop GPU (thermal safety cutoffs). Use Colab/Kaggle with native BF16 detection (`torch.cuda.is_bf16_supported(including_emulation=False)`, forcing FP16 on Tesla T4).
- **Private Holdout:** Keep `model-training/v8_en_only/blind_holdout_PRIVATE/` strictly isolated from training and prompt engineering.
- **Verification:** Run `..\.venv\Scripts\python.exe -m pytest tests -q` from `twilio--main/` before committing code changes, and scan staged diffs for secrets.
