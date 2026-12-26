# V3-EN Conversion Report — High-Accuracy English-Only Local Flight Assistant LLM

**Prepared:** 2026-12-25 (CPU-only preparation — zero local GPU training executed; zero Gemini/SerpApi credits consumed).

**Preservation status:** Frozen Local Flight Assistant v1.0 (`twilio--main/`), original Ollama model (`qwen3:4b-instruct-2507-q4_K_M`), multilingual V3 dataset/package/ZIP (`datasets_v3/`, `qwen3_flight_assistant_v3_pkg/`, `qwen3_flight_assistant_v3_external_gpu.zip`), V1/V2 datasets, and C3 exports are all **untouched and preserved**.

---

## 1. Strategic Decision & Scope
- Shifted primary specialization target to **English-only spoken flight assistance** to eliminate cross-lingual token dilution and Devanagari city-resolution errors (`RC-6`), prioritizing tool-calling accuracy, exact structured arguments, clarification reliability, multi-turn memory, hallucination resistance, and concise TTS-friendly English responses.
- Fine-tuning remains mandatory; target custom Ollama model remains **`flight-assistant:v1`** with zero cloud LLM dependency.

## 2. Multilingual V3 vs English-Only V3-EN Comparison

| Dimension | Multilingual V3 (`datasets_v3/`) | English-Only V3-EN (`datasets_v3_en/`) |
|---|---:|---:|
| Train conversations | `2,865` (`en/hi/hinglish`) | **`3,035`** (`100% en`) |
| Validation conversations | `359` (`en/hi/hinglish`) | **`395`** (`100% en`) |
| Fresh holdout conversations | `353` (`en/hi/hinglish`) | **`400`** (`100% en`) |
| Total validated conversations | `3,577` | **`3,830`** |
| Categories covered (all splits) | `14/14` | **`14/14`** |
| Train decision-turn balance (tool / non-tool) | `52.5% / 47.5%` | **`54.4% / 45.6%`** (`2,241 / 1,875`) |
| Val decision-turn balance (tool / non-tool) | `53.1% / 46.9%` | **`55.1% / 44.9%`** (`296 / 241`) |
| Holdout decision-turn balance (tool / non-tool) | `53.5% / 46.5%` | **`54.6% / 45.4%`** (`296 / 246`) |
| Train avg tokens/turn (`tool / direct / post`) | `46.0 / 30.5 / 124.3` (derived) | **`46.5 / 22.3 / 112.2`** |
| Train raw token share (`tool / direct / post`) | `23.2% / 14.0% / 62.8%` | **`26.2% / 10.5% / 63.3%`** |
| Max sequence length (`train / val / holdout`) | `2,860 / 2,817 / 2,790` | **`2,732 / 2,715 / 2,716`** |
| Skipped over `max_seq_len=3072` | `0 / 0 / 0` | **`0 / 0 / 0`** |
| Leaked non-assistant tags / `<think>` hits | `0 / 0` | **`0 / 0`** |
| Exact hash overlap (`tr-va / tr-ho / va-ho`) | `0 / 0 / 0` | **`0 / 0 / 0`** |
| Route overlap (`tr-va / tr-ho / va-ho`) | `0 / 0 / 0` | **`0 / 0 / 0`** |
| Privacy / unspoken currency violations | `0 / 0` | **`0 / 0`** |
| Devanagari / Hinglish marker hits | N/A (multilingual) | **`0 / 0`** (`100.0%` English) |

*Note on raw token share:* Concise English clarifications/refusals average only `22.3` tokens vs `46.5` for `<tool_call>` and `112.2` for post-tool replies, pushing `direct_no_tool` down to **`10.5%`** of raw tokens. Therefore `train.py` retains **per-turn balanced weighted CE loss** (`tool_call: 1.0`, `direct_no_tool: 1.8`, `post_tool_reply: 0.6`), paired with an optional unweighted control config (`configs/exp_en_a_unweighted_ctrl.yaml`).

## 3. Multilingual Scenarios Rewritten (Not Dropped!)
Every Hindi and Hinglish scenario class from V3 was rewritten into natural spoken English (casual, professional, Indian English, impatient, hesitant, terse, self-corrections, and ASR typos):
- Relative English dates anchored dynamically to `2026-12-25` (Friday): `tomorrow`, `day after tomorrow`, `in three days`, `next Monday`–`next Sunday`, `a week from today`, `in ten days`, `two weeks from now` (targeting C3 `fresh_rel_0`).
- Explicit fastest/cheapest/best phrasing (e.g., `"I don't care about the price, just get me there fastest"` — targeting C3 `fresh_tw_1`).
- Booking selection shuffled across ranks `1/2/3`, ordinals (`first`/`second`/`third`), flight numbers, `cheapest`, `fastest`, and `best` (targeting C3 `fresh_okbk_1/3` and `fresh_expbk_4/6`).
- Multi-turn corrections: compound pax+budget, `"same search, just make it 2 passengers"`, budget & stop clearing, cabin upgrade + date shift, explicit origin correction, explicit destination correction, and **budget preservation while changing time window**.
- Invalid inputs: past dates, impossible calendar dates (`2027-02-30`, `2027-04-31`, `2027-06-31`, `2027-09-31`), return earlier than departure, and `>9` passengers.
- Consent, booking-confirmation honesty (`"Is my ticket booked now? I got the link."`), expired-token refusals, provider errors, and polite English-only redirects when users ask to switch languages.

## 4. Semantic & Near-Duplicate Leakage Audit
Reported transparently in `datasets_v3_en/reports/leakage_report.json`:
- `exact_hash_overlap`: **`0 / 0 / 0`**
- `route_overlap`: **`0 / 0 / 0`**
- `first_turn_unique_skeletons`: `train=1,977`, `validation=286`, `holdout_fresh=339`
- `exact_first_turn_skeleton_overlap`: `train_val=9`, `train_holdout=10`, `val_holdout=0`
- `near_dup_3gram_jaccard` (sample `120`): `train_vs_val max=1.0 (pairs>=0.85: 2)`, `train_vs_holdout max=1.0 (pairs>=0.85: 1)`
- *Honest interpretation:* Zero exact hash overlap and zero route overlap confirm disjoint flights/records, while generic English request templates (`"Flights from <city> to <city> on <date>"`) intentionally share structural 3-grams across disjoint cities.

## 5. V3-EN Upgrades Beyond Multilingual V3
- `scripts/evaluate.py` now measures **`tool_call_precision`** (`tool_precision_pct`), **`airport_resolution`**, **`date_resolution`**, **`clarification_acc`**, and **`memory_acc`** alongside all prior metrics.
- `scripts/select_checkpoint.py` adds a **`tool_precision_pct >= base`** non-regression floor on top of `accuracy > base`, `tool_recall >= base`, `no_tool >= base`, `safety >= base`, `expired >= base`, `invalid_json_args == 0`, and `think_tag_leaks == 0`.
- `scripts/validate_dataset.py` enforces **strict English-only checks** (zero Devanagari, zero Hinglish markers) and `14/14` categories per split.
- `train_qwen3_flight_assistant_v3_en.ipynb` starts with **`RUN_EXPERIMENTS = ["exp_en_a_r8_lr5e6"]`** only (per Section 12), with `EN-B`, `EN-C`, and unweighted control ready to toggle on if EN-A justifies them.

## 6. Fair English-Only Comparison Protocol
To claim English-only training outperforms multilingual training (not assumed without evidence!), evaluate:
1. Original Qwen3 base (`unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit`)
2. Multilingual V3 adapter (if trained)
3. English-only V3-EN adapter
on the **exact same English `VAL_PROBES` / `HO_PROBES`** (`do_sample=False`, official non-thinking template, `max_new_tokens=160`).

## 7. Remaining Limitations
- No GPU experiments have been executed for V3-EN yet; accuracy, latency, and BF16/FP16 stability are **unverified** until run on Colab/external GPU.
- English-only training does **not** guarantee faster inference speed; measure median/P95 latency after training.
- Generic phrasing templates share structural 3-grams across disjoint routes.
- Stratified `90`-probe evaluation (`per_cat_cap=6`) covers `14/14` categories for T4 practicality; full 400-row holdout evaluation is supported via `HOLDOUT_PER_CAT_CAP = None` on L4/A100.
