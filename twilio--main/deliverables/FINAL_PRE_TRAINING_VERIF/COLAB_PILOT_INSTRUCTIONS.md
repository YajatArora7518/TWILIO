# Colab / Kaggle 1,000-Example Pilot Instructions

1. **Upload** `EXTERNAL_GPU_PILOT_PACKAGE_V2.zip` to Google Colab (Runtime → Change runtime type → **T4/L4/A100 GPU**) or Kaggle Notebooks (**GPU T4 x2 / P100**).
2. **Unzip** in the working directory:
   ```bash
   unzip -q EXTERNAL_GPU_PILOT_PACKAGE_V2.zip
   pip install -q -r requirements.txt
   ```
3. **Run the 1,000-example pilot** (starts from `Qwen/Qwen3-4B-Instruct-2507`, `r=8`, `alpha=16`, `lr=1e-5`, assistant-only loss, fixed seed `20261227`, early stopping):
   ```bash
   python train_kaggle.py \
     --config pilot_config.json \
     --train_file datasets/v8_train_1000.jsonl \
     --dev_file datasets/v8_en_dev.jsonl \
     --output_dir ./runs/pilot_1k
   ```
   To resume after a runtime disconnect, pass `--resume`.
4. **Compare** base vs V4 Step 90 vs `./runs/pilot_1k/best` on `datasets/v8_en_dev.jsonl` under identical inference settings:
   ```bash
   python evaluate_dev.py --base_model Qwen/Qwen3-4B-Instruct-2507 --adapter_dir ./runs/pilot_1k/best --dev_file datasets/v8_en_dev.jsonl
   ```
5. **Scale only if pilot improves dev accuracy** without critical regressions (`3,000 → 7,500 → 14,999`).
6. **GGUF Export & Separate Ollama Tag** (never overwrite `qwen3:4b-instruct-2507-q4_K_M`):
   - Merge LoRA adapter with `peft.merge_and_unload()`, convert with `llama.cpp/convert_hf_to_gguf.py`, quantize to `Q4_K_M`.
   - Import locally as `ollama create flight-assistant:v8-pilot -f Modelfile`.
   - Promote ONLY after passing the untouched `blind_holdout_PRIVATE/` (`1,000` questions + `200` calls).
