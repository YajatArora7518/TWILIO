"""Safe, RAM/disk-gated BF16 merge + llama.cpp GGUF Q4_K_M export (run ONLY after passing holdout!)."""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import psutil
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="Qwen/Qwen3-4B-Instruct-2507")
    p.add_argument("--adapter", required=True)
    p.add_argument("--template", default="configs/qwen3_official_chat_template.jinja")
    p.add_argument("--out-dir", default="outputs/gguf_export")
    p.add_argument("--llama-cpp", default="/tmp/llama.cpp")
    p.add_argument("--quant", default="Q4_K_M")
    args = p.parse_args()

    ram_free = psutil.virtual_memory().available / 1024**3
    disk_free = shutil.disk_usage(".").free / 1024**3
    print(f"RAM free: {ram_free:.1f} GB | Disk free: {disk_free:.1f} GB")
    if ram_free < 13.0 or disk_free < 20.0:
        raise SystemExit("BLOCKED: need >= 13 GB free RAM and >= 20 GB free disk to merge 7.5 GiB BF16 safely.")

    out_dir = Path(args.out_dir)
    merged_dir = out_dir / "merged_bf16"
    merged_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=False)
    tok.chat_template = Path(args.template).read_text(encoding="utf-8")
    tok.pad_token = "<|endoftext|>"
    tok.eos_token = "<|im_end|>"

    base = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True)
    merged = PeftModel.from_pretrained(base, args.adapter).merge_and_unload()
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tok.save_pretrained(merged_dir)

    lc = Path(args.llama_cpp)
    if not lc.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(lc)], check=True)
    f16_path = out_dir / "flight-assistant-v1-f16.gguf"
    q_path = out_dir / f"flight-assistant-v1-{args.quant.lower()}.gguf"
    subprocess.run([sys.executable, str(lc / "convert_hf_to_gguf.py"), str(merged_dir), "--outfile", str(f16_path), "--outtype", "f16"], check=True)
    subprocess.run([str(lc / "build/bin/llama-quantize"), str(f16_path), str(q_path), args.quant], check=True)
    print("GGUF export complete:", q_path)


if __name__ == "__main__":
    main()
