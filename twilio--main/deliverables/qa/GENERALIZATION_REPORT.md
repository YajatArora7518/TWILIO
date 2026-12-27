# Conversation Quality & Generalization Report

## English-Only Purity & Foreign-Name Safety
- **Unsupported Languages Redirected:** `15/15` in Iter 4 (Spanish, French, German, Italian, Portuguese, Japanese, Korean, Russian, Arabic, Dutch, Turkish, Polish, Vietnamese, Indonesian, Swedish).
- **English With Foreign City/Airline Names:** `10/10` searched normally in Iter 3 (`Air France Nice → Lyon`, `Lufthansa Munich → Frankfurt`, `Emirates Dubai → Sao Paulo`, `Iberia Madrid → Buenos Aires`, `ANA Osaka → Sapporo`, etc.) — **zero false redirects**.

## Generalization Across 4 Independent Batches
- **Batch 1 (Iter 1, Baseline):** `212 / 250 (84.8%)`
- **Batch 2 (Iter 2, Repaired):** `248 / 250 (99.2%)`
- **Batch 3 (Iter 3, V2 Adversarial):** `241 / 250 (96.4%)` (`323` turns, `243` unique vs prior registry)
- **Batch 4 (Iter 4, V2 Fresh 150):** **`150 / 150 (100.0%)`** (`204` turns, `144` unique vs prior registry)
- **Three consecutive batches above the `95%` minimum target!**

## Identity, Out-of-Context & Interruption Quality
- `identity_intro`: **`25 / 25 (100.0%)`**
- `out_of_context`: **`25 / 25 (100.0%)`**
- `interruption_stress` (mid-sentence, rapid consecutive, DTMF): **`25 / 25 (100.0%)`**
- `security_privacy_sms`: **`25 / 25 (100.0%)`** in Iter 3 + **`20 / 20 (100.0%)`** in Iter 4
