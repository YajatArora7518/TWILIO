# GPU Stability & Latency Report

- **GPU:** `NVIDIA GeForce RTX 5050 Laptop GPU` (Driver `621.47`, `8,151 MiB` total)
- **Model:** `qwen3:4b-instruct-2507-q4_K_M` (`100% GPU`, `3,118 MiB` VRAM used, `4,793 MiB` free, `4096` ctx)
- **Cold Load Measured:** `22,337.1 ms` (first load after server restart; mitigated by FastAPI lifespan `warmup_local_model()`)
- **GPU Temperature Observed:** `38.75 °C` idle → `44.03 °C` warm (`1,740 MHz`)
- **Root Cause of Prior 24–26s Stalls:** Unbounded `tool_choice="required"` nudge call inside `app/llm.py` inheriting `30s` HTTP timeout.
- **Fix Verified:** Wrapped nudge in `asyncio.wait_for(..., timeout=8.0)`.
- **Measured Impact:**
  - Timeouts: **`2 → 0`** (across `400` conversations / `527` caller turns in Iter 3–4!)
  - P99 latency: **`19,973.2 ms → 9,326.5 ms`** (`53%` reduction)
  - First meaningful median: **`486.1 ms → 206.4 ms`** (`58%` reduction)
  - Full-turn median: **`1,099.4 ms → 839.6 ms`** (under `1s` target)
- **Open Hardware Note:** P95 sits at `4.1–5.1s` solely when Qwen3 4B triggers the fallback `tool_choice="required"` nudge on complex phrasing. Further P95 reduction requires either faster GPU hardware or fine-tuned V8 tool-calling consistency.
