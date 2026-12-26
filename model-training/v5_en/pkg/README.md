# Qwen3-4B Flight Assistant — V5-EN Targeted Corrective Package

Continues from the verified **V4 Step 90** adapter (`81/90 = 90.0%` corrected, `87.8%` strict, `14/18` clar, `92.0%` tool precision) with a **fresh optimizer**, `lr=5e-6`, `30` controlled steps (`save_steps=10`), and **`500` new independent English-only corrective conversations + `240` balanced replay rows**.

- Reuses bundled real `base_v4_val_90.json` (`71/90 = 78.9%`, `probes_hash: b743c2233b1053e9`) — zero repeated baseline eval!
- Restores & SHA-256-verifies V4 Step 90 directly from Google Drive.
- Saves atomic SHA-256 checkpoints & per-probe JSONL logs to `/content/drive/MyDrive/qwen3_flight_assistant_v5_en_backups/`.
- See [RECOVERY_INSTRUCTIONS_V5.md](RECOVERY_INSTRUCTIONS_V5.md) and [reports/V4_FAILURE_ANALYSIS_REPORT.md](reports/V4_FAILURE_ANALYSIS_REPORT.md).
