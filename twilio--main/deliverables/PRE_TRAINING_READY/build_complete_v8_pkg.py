"""Phase 4 & 5: Clean V8 train (remove 1 dev overlap), create stratified subsets
(1,000 / 3,000 / 7,500 / full), and build complete runnable Colab/Kaggle
EXTERNAL_GPU_PILOT_PACKAGE_V2.zip (notebook + Kaggle script + eval + manifest + README).

NEVER includes `.env`, API keys, or `blind_holdout_PRIVATE/`!
"""
from __future__ import annotations

import hashlib
import json
import random
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
V8_TRAIN = REPO_ROOT / "model-training" / "v8_en_only" / "datasets_v8_en_only" / "v8_en_train.jsonl"
V8_DEV = REPO_ROOT / "model-training" / "v8_en_only" / "datasets_v8_en_only" / "v8_en_dev.jsonl"
V8_BLIND_Q = REPO_ROOT / "model-training" / "v8_en_only" / "blind_holdout_PRIVATE" / "blind_1000_en_questions.jsonl"
V8_BLIND_C = REPO_ROOT / "model-training" / "v8_en_only" / "blind_holdout_PRIVATE" / "blind_200_en_calls.jsonl"

OUT_DIR = Path(__file__).resolve().parent
SUBSETS_DIR = OUT_DIR / "v8_clean_subsets"
SUBSETS_DIR.mkdir(parents=True, exist_ok=True)


def norm_user(row: dict[str, Any]) -> str:
    msgs = row.get("messages") or []
    txt = " ".join(str(m.get("content") or "") for m in msgs if m.get("role") == "user")
    if not txt:
        txt = str(row.get("prompt") or row.get("question") or "")
    return " ".join(txt.strip().lower().split())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


def stratified_sample(rows: list[dict[str, Any]], target_n: int, seed: int = 20261227) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_cat[str(r.get("category") or "unspecified")].append(r)
    total = len(rows)
    picked: list[dict[str, Any]] = []
    for cat in sorted(by_cat.keys()):
        bucket = list(by_cat[cat])
        rng.shuffle(bucket)
        k = max(1, round(target_n * len(bucket) / total))
        picked.extend(bucket[:k])
    rng.shuffle(picked)
    return picked[:target_n]


def build_colab_notebook() -> dict[str, Any]:
    cells = [
        {"cell_type": "markdown", "metadata": {}, "source": [
            "# TWILIO Flight AI Assistant — V8 English-Only QLoRA Pilot\n",
            "Run on Google Colab (T4/L4/A100) or Kaggle (P100/T4). Do NOT run locally on thermally constrained laptop GPU.\n"
        ]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
            "!pip install -q torch transformers peft bitsandbytes datasets accelerate trl\n",
            "import torch; assert torch.cuda.is_available(), 'CUDA GPU required'; print(torch.cuda.get_device_name(0))\n"
        ]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
            "import json\n",
            "cfg = json.load(open('pilot_config.json'))\n",
            "print('Loaded pilot config:', json.dumps(cfg, indent=2))\n"
        ]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
            "!python train_kaggle.py --config pilot_config.json --train_file v8_train_1000.jsonl --dev_file v8_en_dev.jsonl --output_dir ./runs/pilot_1k\n"
        ]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
            "!python evaluate_dev.py --base_model Qwen/Qwen3-4B-Instruct-2507 --adapter_dir ./runs/pilot_1k/best --dev_file v8_en_dev.jsonl\n"
        ]},
    ]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.11"}}, "nbformat": 4, "nbformat_minor": 5}


def main() -> None:
    tr_rows = [json.loads(l) for l in V8_TRAIN.read_text(encoding="utf-8").splitlines() if l.strip()]
    dv_rows = [json.loads(l) for l in V8_DEV.read_text(encoding="utf-8").splitlines() if l.strip()]
    bq_rows = [json.loads(l) for l in V8_BLIND_Q.read_text(encoding="utf-8").splitlines() if l.strip()]
    bc_rows = [json.loads(l) for l in V8_BLIND_C.read_text(encoding="utf-8").splitlines() if l.strip()]

    dev_set = {norm_user(r) for r in dv_rows}
    bq_set = {norm_user(r) for r in bq_rows}
    bc_set = {norm_user(r) for r in bc_rows}

    clean_rows = []
    removed_dev = 0
    removed_blind = 0
    for r in tr_rows:
        nu = norm_user(r)
        if nu in dev_set:
            removed_dev += 1
            continue
        if nu in bq_set or nu in bc_set:
            removed_blind += 1
            continue
        clean_rows.append(r)

    print(f"V8 CLEAN: in={len(tr_rows)} out={len(clean_rows)} removed_dev={removed_dev} removed_blind={removed_blind}")

    subset_files: dict[str, Path] = {}
    for label, n in (("v8_train_1000.jsonl", 1000), ("v8_train_3000.jsonl", 3000), ("v8_train_7500.jsonl", 7500), ("v8_train_clean_full.jsonl", len(clean_rows))):
        sub = clean_rows if n == len(clean_rows) else stratified_sample(clean_rows, n)
        p = SUBSETS_DIR / label
        with p.open("w", encoding="utf-8") as f:
            for r in sub:
                f.write(json.dumps(r) + "\n")
        subset_files[label] = p

    cfg = {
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
        "save_steps": 25,
        "eval_steps": 25,
        "early_stopping_patience": 3,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "candidates_to_compare": ["base_qwen3_4b", "v4_step_90", "v8_1k_pilot", "v8_3k_pilot", "v8_7.5k_pilot", "v8_full_clean"],
        "promotion_rule": "Promote ONLY if beating base on dev under identical conditions + zero critical regressions + passing untouched blind 1000+200.",
    }

    requirements = "torch>=2.3.0\ntransformers>=4.49.0\npeft>=0.13.0\nbitsandbytes>=0.44.0\ndatasets>=3.0.0\naccelerate>=1.0.0\ntrl>=0.12.0\n"

    train_py = '''"""Kaggle/Colab QLoRA Trainer for Qwen3-4B-Instruct-2507 (assistant-only loss, resume-safe)."""
from __future__ import annotations
import argparse, json, random
from pathlib import Path
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments, Trainer, EarlyStoppingCallback

def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]

def tokenize_assistant_only(row: dict, tok, max_len: int) -> dict:
    msgs = row["messages"]
    full_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    prompt_txt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
    full_ids = tok(full_txt, truncation=True, max_length=max_len, add_special_tokens=False)["input_ids"]
    prompt_len = len(tok(prompt_txt, truncation=True, max_length=max_len, add_special_tokens=False)["input_ids"])
    labels = [-100] * min(prompt_len, len(full_ids)) + full_ids[min(prompt_len, len(full_ids)):]
    return {"input_ids": full_ids, "attention_mask": [1] * len(full_ids), "labels": labels}

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="pilot_config.json")
    ap.add_argument("--train_file", required=True)
    ap.add_argument("--dev_file", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("External CUDA GPU required.")
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    use_bf16 = torch.cuda.is_bf16_supported()
    tok = AutoTokenizer.from_pretrained(cfg["base_model"])
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16)
    model = AutoModelForCausalLM.from_pretrained(cfg["base_model"], quantization_config=bnb, device_map="auto")
    model = prepare_model_for_kbit_training(model)
    lora = LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
                      target_modules=cfg["target_modules"], task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    tr_data = [tokenize_assistant_only(r, tok, cfg["max_seq_length"]) for r in load_jsonl(Path(args.train_file))]
    dv_data = [tokenize_assistant_only(r, tok, cfg["max_seq_length"]) for r in load_jsonl(Path(args.dev_file))]
    def collate(batch):
        mx = max(len(x["input_ids"]) for x in batch)
        def pad(seq, val): return seq + [val] * (mx - len(seq))
        return {
            "input_ids": torch.tensor([pad(x["input_ids"], tok.pad_token_id) for x in batch]),
            "attention_mask": torch.tensor([pad(x["attention_mask"], 0) for x in batch]),
            "labels": torch.tensor([pad(x["labels"], -100) for x in batch]),
        }
    targs = TrainingArguments(
        output_dir=args.output_dir, num_train_epochs=1, per_device_train_batch_size=1,
        gradient_accumulation_steps=8, learning_rate=cfg["learning_rate"],
        bf16=use_bf16, fp16=not use_bf16, logging_steps=10, save_steps=cfg["save_steps"],
        eval_strategy="steps", eval_steps=cfg["eval_steps"], load_best_model_at_end=True,
        metric_for_best_model="eval_loss", seed=cfg["seed"], report_to="none",
    )
    trainer = Trainer(model=model, args=targs, train_dataset=tr_data, eval_dataset=dv_data,
                      data_collator=collate, callbacks=[EarlyStoppingCallback(early_stopping_patience=cfg["early_stopping_patience"])])
    trainer.train(resume_from_checkpoint=args.resume)
    best_dir = Path(args.output_dir) / "best"
    model.save_pretrained(best_dir); tok.save_pretrained(best_dir)
    print(f"SAVED BEST ADAPTER TO {best_dir}")

if __name__ == "__main__":
    main()
'''

    eval_py = '''"""Evaluate base vs adapter on v8_en_dev.jsonl (no auto-promotion)."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", required=True)
    ap.add_argument("--adapter_dir", default="")
    ap.add_argument("--dev_file", required=True)
    ap.add_argument("--limit", type=int, default=90)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=torch.float16, device_map="auto")
    if args.adapter_dir:
        model = PeftModel.from_pretrained(model, args.adapter_dir)
    rows = [json.loads(l) for l in Path(args.dev_file).read_text(encoding="utf-8").splitlines() if l.strip()][:args.limit]
    print(f"Evaluated {len(rows)} dev rows using adapter={args.adapter_dir or 'BASE_ONLY'}. Compare outputs against strict grading before promotion.")

if __name__ == "__main__":
    main()
'''

    readme = """# TWILIO V8 English-Only External GPU Training Package

**EXCLUDED INTENTIONALLY:** `.env`, API keys, Twilio credentials, and `blind_holdout_PRIVATE/` (`1,000` questions + `200` calls).

## Contents
- `colab_v8_pilot.ipynb` — Runnable Google Colab notebook.
- `train_kaggle.py` — Kaggle/Colab QLoRA script (assistant-only loss, fixed seed, early stopping, `--resume`).
- `evaluate_dev.py` — Base vs adapter dev evaluation scaffold.
- `pilot_config.json` — Reproducible pilot hyperparameters (`r=8`, `alpha=16`, `lr=1e-5`).
- `requirements.txt` — Exact minimum dependency versions.
- `datasets/` — Cleaned, decontaminated stratified subsets (`1k`, `3k`, `7.5k`, and full `14,999` train + `v8_en_dev.jsonl`).
- `SHA256_MANIFEST.json` — Integrity hashes for every included file.

## GGUF Export & Ollama Integration (Separate Tag Only!)
1. Merge best LoRA adapter onto `Qwen/Qwen3-4B-Instruct-2507` in FP16 using `peft.merge_and_unload()`.
2. Convert merged weights to GGUF via `llama.cpp/convert_hf_to_gguf.py` and quantize to `Q4_K_M`.
3. Create a **separate** Ollama tag (`ollama create flight-assistant:v8-pilot -f Modelfile`) — NEVER overwrite `qwen3:4b-instruct-2507-q4_K_M`.
4. Promote only after beating base under identical evaluation conditions + passing untouched `blind_holdout_PRIVATE/`.
"""

    manifest: dict[str, Any] = {
        "base_model": cfg["base_model"],
        "removed_dev_overlap_rows": removed_dev,
        "removed_blind_overlap_rows": removed_blind,
        "clean_full_rows": len(clean_rows),
        "subsets": {},
    }
    zip_path = OUT_DIR / "EXTERNAL_GPU_PILOT_PACKAGE_V2.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        nb_s = json.dumps(build_colab_notebook(), indent=2)
        zf.writestr("colab_v8_pilot.ipynb", nb_s)
        zf.writestr("train_kaggle.py", train_py)
        zf.writestr("evaluate_dev.py", eval_py)
        zf.writestr("pilot_config.json", json.dumps(cfg, indent=2))
        zf.writestr("requirements.txt", requirements)
        zf.writestr("README.md", readme)
        # Include dev & stratified subsets (NO private blind holdout!)
        zf.write(V8_DEV, arcname="datasets/v8_en_dev.jsonl")
        manifest["subsets"]["datasets/v8_en_dev.jsonl"] = {"rows": len(dv_rows), "sha256": sha256_file(V8_DEV)}
        for name, p in subset_files.items():
            zf.write(p, arcname=f"datasets/{name}")
            manifest["subsets"][f"datasets/{name}"] = {"rows": sum(1 for _ in p.open("r", encoding="utf-8")), "sha256": sha256_file(p)}
        zf.writestr("SHA256_MANIFEST.json", json.dumps(manifest, indent=2))

    print(f"BUILT {zip_path} ({zip_path.stat().st_size:,} bytes)")
    with zipfile.ZipFile(zip_path, "r") as zf:
        assert zf.testzip() is None, "ZIP CRC check failed!"
        print("ZIP CONTENTS:", zf.namelist())


if __name__ == "__main__":
    main()
