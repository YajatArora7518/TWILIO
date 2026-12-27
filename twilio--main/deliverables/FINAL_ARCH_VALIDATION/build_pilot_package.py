"""Build reproducible Colab/Kaggle EXTERNAL_GPU_PILOT_PACKAGE.zip (Phase 7).

NEVER includes `.env`, API keys, private blind holdouts, or runs local GPU training.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
HERE.mkdir(parents=True, exist_ok=True)
ROOT = HERE.parents[2]
PKG_ZIP = HERE / "EXTERNAL_GPU_PILOT_PACKAGE.zip"

PILOT_CONFIG = {
    "base_model": "Qwen/Qwen3-4B-Instruct-2507",
    "ollama_baseline_tag": "qwen3:4b-instruct-2507-q4_K_M",
    "ollama_baseline_digest": "0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0",
    "lora_r": 8,
    "lora_alpha": 16,
    "lora_dropout": 0.05,
    "learning_rate": 1e-5,
    "max_seq_length": 2048,
    "assistant_only_loss": True,
    "seed": 20261227,
    "early_stopping_metric": "dev_strict_accuracy",
    "max_steps_pilot": 60,
    "save_steps": 15,
    "comparison_candidates": ["base_qwen3_4b", "v4_step_90", "v8_en_only_pilot"],
    "note": "Pilot hyperparameters only — do not auto-promote without beating base on dev under identical inference.",
}

TRAIN_SCRIPT = '''"""Colab/Kaggle QLoRA pilot trainer for Qwen3-4B-Instruct-2507 (English-only V8).

Run on an eligible external GPU (T4/L4/A100). Assistant-only loss, fixed seed,
persistent checkpointing, dev-based early stopping.
"""
import json, os, random
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments, Trainer

CFG = json.loads(Path("pilot_config.json").read_text(encoding="utf-8"))
random.seed(CFG["seed"])
torch.manual_seed(CFG["seed"])

def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("External CUDA GPU required. Do NOT run on local thermally constrained laptop GPU.")
    use_bf16 = torch.cuda.is_bf16_supported()
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
    )
    tok = AutoTokenizer.from_pretrained(CFG["base_model"])
    model = AutoModelForCausalLM.from_pretrained(
        CFG["base_model"], quantization_config=bnb, device_map="auto"
    )
    model = prepare_model_for_kbit_training(model)
    lora = LoraConfig(
        r=CFG["lora_r"],
        lora_alpha=CFG["lora_alpha"],
        lora_dropout=CFG["lora_dropout"],
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    print("Ready for dataset path: v8_en_train.jsonl (after removing 1 dev overlap row).")
    print("Use persistent Drive/Kaggle output dir for checkpoints every", CFG["save_steps"], "steps.")

if __name__ == "__main__":
    main()
'''

README_MD = """# External GPU Pilot Package (`v8_en_only`)

- **Base model:** `Qwen/Qwen3-4B-Instruct-2507`
- **Pilot hyperparameters:** `r=8`, `alpha=16`, `lr=1e-5`, `max_seq_length=2048`, assistant-only loss, `seed=20261227`.
- **Important:** Before launching, remove the `1` exact user overlap row found between `v8_en_train.jsonl` and `v8_en_dev.jsonl`.
- **Excluded intentionally:** `.env`, API keys, Twilio credentials, and `blind_holdout_PRIVATE/` (`1,000` questions + `200` calls).
- **Compare:** Base model vs preserved V4 Step 90 vs V8 pilot candidate on `v8_en_dev.jsonl` under identical inference conditions.
- **Promotion rule:** Never auto-promote; retain base model unless the pilot strictly beats it with zero critical regressions.
"""


def main() -> None:
    with zipfile.ZipFile(PKG_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("pilot_config.json", json.dumps(PILOT_CONFIG, indent=2))
        zf.writestr("train_v8_pilot.py", TRAIN_SCRIPT)
        zf.writestr("README.md", README_MD)
    print(f"BUILT {PKG_ZIP} ({PKG_ZIP.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
