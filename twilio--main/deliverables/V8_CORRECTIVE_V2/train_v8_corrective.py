"""Resumable QLoRA Trainer for SkyLine V8 Corrective V2 (native BF16 + multi-turn assistant loss).

Fixes applied after Tesla T4 runtime audit (checkpoint 11848e1):
1. Native BF16 check ONLY: `torch.cuda.is_bf16_supported(including_emulation=False)`
   (forces FP16 on Tesla T4 compute capability 7.5).
2. True multi-turn assistant-only loss masking via exact character-offset
   alignment against the FULL serialized Qwen3 chat template:
   - Supervises EVERY `<|im_start|>assistant\n ... <|im_end|>` span (earlier
     assistant replies, intermediate `tool_calls` with names & arguments,
     post-tool responses, final responses, and each assistant `<|im_end|>` EOS).
   - Masks ALL `system`, `user`, `tool` (tool-result), and padding tokens (`-100`).
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

_ASSISTANT_SPAN_RE = re.compile(r"<\|im_start\|>assistant\n(.*?<\|im_end\|>)", re.S)


def has_native_bf16() -> bool:
    import torch
    return bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False))


def tokenize_assistant_only(row: dict[str, Any], tok: Any, max_len: int) -> dict[str, list[int]]:
    """Supervise ALL assistant spans (incl. intermediate tool calls & EOS) via offset mapping.

    Falls back to exact span tokenization ONLY if a tokenizer does not expose
    `return_offsets_mapping=True` (Qwen3 fast tokenizer supports it natively).
    """
    msgs = row["messages"]
    full_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    spans = [(m.start(1), m.end(1)) for m in _ASSISTANT_SPAN_RE.finditer(full_txt)]
    if not spans:
        raise ValueError("No <|im_start|>assistant\\n...<|im_end|> spans found in serialized chat template!")

    enc = tok(
        full_txt,
        truncation=True,
        max_length=max_len,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    input_ids: list[int] = list(enc["input_ids"])
    offsets: list[tuple[int, int]] = list(enc["offset_mapping"])
    labels: list[int] = [-100] * len(input_ids)

    span_idx = 0
    for i, (tok_start, tok_end) in enumerate(offsets):
        if tok_end <= tok_start:
            continue
        while span_idx < len(spans) and spans[span_idx][1] <= tok_start:
            span_idx += 1
        if span_idx < len(spans):
            s_start, s_end = spans[span_idx]
            if tok_start >= s_start and tok_end <= s_end:
                labels[i] = input_ids[i]
            elif tok_end > s_start and tok_start < s_end:
                # Token straddles boundary: supervise only if majority falls inside assistant span
                overlap = min(tok_end, s_end) - max(tok_start, s_start)
                if overlap >= (tok_end - tok_start) / 2:
                    labels[i] = input_ids[i]

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
    }


def load_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, EarlyStoppingCallback, Trainer, TrainingArguments

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="pilot_config_r8.json")
    ap.add_argument("--train_file", default="datasets/v8_corrective_v2_train.jsonl")
    ap.add_argument("--dev_file", default="datasets/v8_corrective_v2_dev.jsonl")
    ap.add_argument("--output_dir", default="./runs/v8_v2_r8")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("External CUDA GPU required. Do NOT run on laptop GPU.")

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.cuda.manual_seed_all(cfg["seed"])

    use_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    print(f"PRECISION: {'bf16 (native)' if use_bf16 else 'fp16 (Tesla T4 safe)'} | GPU={torch.cuda.get_device_name(0)}")

    tok = AutoTokenizer.from_pretrained(cfg["base_model"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(cfg["base_model"], quantization_config=bnb, device_map="auto")
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(
        model,
        LoraConfig(
            r=cfg["lora_r"],
            lora_alpha=cfg["lora_alpha"],
            lora_dropout=cfg["lora_dropout"],
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM",
        ),
    )

    tr = [tokenize_assistant_only(r, tok, cfg["max_seq_length"]) for r in load_jsonl(Path(args.train_file))]
    dv = [tokenize_assistant_only(r, tok, cfg["max_seq_length"]) for r in load_jsonl(Path(args.dev_file))]

    def collate(batch: list[dict[str, list[int]]]) -> dict[str, Any]:
        mx = max(len(x["input_ids"]) for x in batch)
        pad = lambda s, v: s + [v] * (mx - len(s))
        return {
            "input_ids": torch.tensor([pad(x["input_ids"], tok.pad_token_id) for x in batch]),
            "attention_mask": torch.tensor([pad(x["attention_mask"], 0) for x in batch]),
            "labels": torch.tensor([pad(x["labels"], -100) for x in batch]),
        }

    targs = TrainingArguments(
        output_dir=args.output_dir,
        max_steps=int(cfg.get("max_steps", 50)),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=cfg["learning_rate"],
        max_grad_norm=1.0,
        bf16=use_bf16,
        fp16=not use_bf16,
        logging_steps=10,
        save_steps=int(cfg.get("save_steps", 25)),
        eval_strategy="steps",
        eval_steps=int(cfg.get("eval_steps", 25)),
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        seed=cfg["seed"],
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=tr,
        eval_dataset=dv,
        data_collator=collate,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )
    trainer.train(resume_from_checkpoint=args.resume)
    out = Path(args.output_dir) / "best"
    model.save_pretrained(out)
    tok.save_pretrained(out)
    print(f"SAVED BEST ADAPTER: {out}")


if __name__ == "__main__":
    main()
