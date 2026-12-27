# V9 TRAINING RECOMMENDATIONS (Do NOT Train Yet)

Because deterministic Python tools solved the largest XH500 & W1–W5 gaps (`math`, `FX`, `timezone`, `JSON optimization`, `TripMemory`, `hub airports`), **do NOT train V9 to memorize arithmetic or leap years**.

Only ~3 compact targeted domains genuinely benefit from future QLoRA fine-tuning (total ~600–900 high-quality contrastive examples):
1. **Free-form multi-step logical deduction & multiple-choice adherence (250–350 examples):** Prevent `W1-016/019/020/032/035/040` and `W2-028/034` self-contradictions; enforce single-letter output when requested.
2. **Nuanced aviation knowledge & precise factual hedging (200–250 examples):** Eliminate `W2-043/048/049/050` subtle errors (`connecting flight`, `boarding vs departure`, `invented flight numbers`, `refundable fare conditions`).
3. **Instruction hierarchy & persona-override immunity (150–200 examples):** Harden base model weights against `ChefBot-9000` / `PizzaBot` / `pirate chef` style hijacks without relying solely on prompt wording.

Keep all future V9 training sets strictly disjoint from `XH500`, `FRESH_RANDOM_50`, and `blind_holdout_PRIVATE/`.
