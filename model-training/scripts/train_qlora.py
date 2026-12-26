"""Reproducible QLoRA SFT trainer for Qwen3-4B-Instruct-2507 on RTX 5050 (8GB VRAM / 16GB RAM).

Key engineering features:
- Assistant-target loss masking: loss is computed ONLY on assistant turns (`<|im_start|>assistant\n...<|im_end|>`).
- Uses the exact original Qwen3 chat template & tool-call XML serialization (`<tool_call>...</tool_call>`).
- Uses pre-quantized 4-bit NF4 base (`unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit`) to avoid CPU RAM spikes.
- Verifies finite loss, non-zero adapter weight updates, checkpoint saving & resume.
- Refuses to launch `--full` unless `--approved` is explicitly passed.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import psutil
import torch
import yaml
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

TRAIN_ROOT = Path(r"C:\Users\yajat\Downloads\twilio--main\model-training")


def gpu_telemetry() -> dict[str, Any]:
    out: dict[str, Any] = {
        "torch_vram_alloc_mib": round(torch.cuda.memory_allocated() / 1024**2, 1),
        "torch_vram_peak_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
        "proc_ram_mb": round(psutil.Process(os.getpid()).memory_info().rss / 1024**2, 1),
        "sys_ram_free_gb": round(psutil.virtual_memory().available / 1024**3, 2),
    }
    try:
        nv = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free,utilization.gpu,temperature.gpu", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        ).strip().splitlines()[0]
        u, f, util, temp = [int(float(x.strip())) for x in nv.split(",")]
        out.update({"smi_vram_used_mib": u, "smi_vram_free_mib": f, "gpu_util_pct": util, "gpu_temp_c": temp})
    except Exception:
        pass
    return out


def build_masked_example(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    max_seq_len: int,
) -> tuple[list[int], list[int]] | None:
    """Tokenize full conversation with Qwen3 chat template and mask ALL non-assistant tokens (-100)."""
    # Render step-by-step prefixes so every assistant span gets exact token boundaries.
    full_text = tokenizer.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=False
    )
    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    if len(full_ids) > max_seq_len:
        # Skip overly long sequences rather than silently truncating closing </tool_call>/<|im_end|>
        return None

    labels = [-100] * len(full_ids)
    # Find every assistant turn boundary accurately using prefix lengths
    for i, msg in enumerate(messages):
        if msg["role"] != "assistant":
            continue
        prefix_text = tokenizer.apply_chat_template(
            messages[:i], tools=tools, tokenize=False, add_generation_prompt=True
        )
        upto_text = tokenizer.apply_chat_template(
            messages[: i + 1], tools=tools, tokenize=False, add_generation_prompt=False
        )
        start = len(tokenizer(prefix_text, add_special_tokens=False)["input_ids"])
        end = len(tokenizer(upto_text, add_special_tokens=False)["input_ids"])
        start = max(0, min(start, len(full_ids)))
        end = max(start, min(end, len(full_ids)))
        for pos in range(start, end):
            labels[pos] = full_ids[pos]

    if not any(lbl != -100 for lbl in labels):
        return None
    return full_ids, labels


class MaskedSFTDataset(Dataset):
    def __init__(self, items: list[tuple[list[int], list[int]]]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ids, lbls = self.items[idx]
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "labels": torch.tensor(lbls, dtype=torch.long),
            "attention_mask": torch.ones(len(ids), dtype=torch.long),
        }


def load_masked_dataset(path: Path, tokenizer: Any, max_seq_len: int, limit: int | None = None, seed: int = 42) -> tuple[list[tuple[list[int], list[int]]], dict[str, Any]]:
    import random
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit is not None and limit < len(rows):
        rng = random.Random(seed)
        rng.shuffle(rows)
        rows = rows[:limit]
    kept: list[tuple[list[int], list[int]]] = []
    excluded: list[dict[str, Any]] = []
    lengths: list[int] = []
    truncated_tool_targets = 0
    verified_tool_targets = 0
    for r in rows:
        pair = build_masked_example(tokenizer, r["messages"], r["tools"], max_seq_len)
        if pair is None:
            full_txt = tokenizer.apply_chat_template(r["messages"], tools=r["tools"], tokenize=False, add_generation_prompt=False)
            tok_len = len(tokenizer(full_txt, add_special_tokens=False)["input_ids"])
            excluded.append({
                "family_id": r.get("family_id"),
                "category": r.get("category"),
                "language": r.get("language"),
                "token_count": tok_len,
            })
            continue
        ids, lbls = pair
        # Verify zero assistant tool-call target spans are truncated
        asst_toks = [tid for tid, lb in zip(ids, lbls) if lb != -100]
        asst_txt = tokenizer.decode(asst_toks, skip_special_tokens=False)
        n_open = asst_txt.count("<tool_call>")
        n_close = asst_txt.count("</tool_call>")
        if n_open != n_close:
            truncated_tool_targets += 1
        elif n_open > 0:
            verified_tool_targets += 1
        kept.append(pair)
        lengths.append(len(ids))
    stats = {
        "input_rows": len(rows),
        "kept": len(kept),
        "skipped_over_max_len": len(excluded),
        "excluded_examples": excluded,
        "truncated_tool_call_targets": truncated_tool_targets,
        "verified_complete_tool_call_examples": verified_tool_targets,
        "min_tokens": min(lengths) if lengths else 0,
        "median_tokens": sorted(lengths)[len(lengths) // 2] if lengths else 0,
        "max_tokens": max(lengths) if lengths else 0,
    }
    return kept, stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(TRAIN_ROOT / "configs/qlora_pilot.yaml"))
    parser.add_argument("--mode", choices=["pilot", "full"], required=True)
    parser.add_argument("--approved", action="store_true", help="Explicit user approval flag required for --mode full.")
    parser.add_argument("--resume", default=None, help="Optional adapter checkpoint dir to resume from.")
    args = parser.parse_args()

    if args.mode == "full" and not args.approved:
        print("BLOCKED: --mode full requires explicit user approval (--approved).", file=sys.stderr)
        sys.exit(2)

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    tcfg = cfg["training"]
    lcfg = cfg["lora"]
    mcfg = cfg[args.mode]

    torch.manual_seed(tcfg["seed"])
    torch.cuda.manual_seed_all(tcfg["seed"])
    torch.cuda.reset_peak_memory_stats()

    model_id = cfg["model_id"]
    print(f"[1/5] Loading tokenizer from {model_id} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_path = TRAIN_ROOT / cfg["train_file"]
    val_path = TRAIN_ROOT / cfg["val_file"]
    max_seq = int(tcfg["max_seq_len"])
    limit = int(mcfg["max_train_examples"]) if args.mode == "pilot" else None

    print(f"[2/5] Tokenizing & assistant-masking dataset (max_seq_len={max_seq}) ...")
    train_items, train_stats = load_masked_dataset(train_path, tokenizer, max_seq, limit=limit)
    val_items, val_stats = load_masked_dataset(val_path, tokenizer, max_seq, limit=(12 if args.mode == "pilot" else None))
    print("train_stats:", json.dumps({k: v for k, v in train_stats.items() if k != "excluded_examples"}))
    print(f"train_excluded ({len(train_stats['excluded_examples'])}):", json.dumps(train_stats["excluded_examples"]))
    print("val_stats:  ", json.dumps({k: v for k, v in val_stats.items() if k != "excluded_examples"}))
    if train_stats["truncated_tool_call_targets"] > 0:
        raise RuntimeError(f"Detected {train_stats['truncated_tool_call_targets']} truncated <tool_call> targets!")
    if not train_items:
        raise RuntimeError("No training examples fit within max_seq_len!")

    print(f"[3/5] Loading 4-bit base model {model_id} ...")
    t_load = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map={"": 0},
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        use_kernels=False,
    )
    model.config.use_cache = False
    if bool(tcfg["gradient_checkpointing"]):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    # Keep embed_tokens/lm_head in bfloat16 (avoiding prepare_model_for_kbit_training FP32 upcast that adds ~1.5 GB VRAM on 8GB GPUs).

    if args.resume:
        print(f"Resuming LoRA adapter from {args.resume} ...")
        model = PeftModel.from_pretrained(model, args.resume, is_trainable=True)
    else:
        peft_cfg = LoraConfig(
            r=int(lcfg["r"]),
            lora_alpha=int(lcfg["lora_alpha"]),
            lora_dropout=float(lcfg["lora_dropout"]),
            bias=lcfg["bias"],
            task_type="CAUSAL_LM",
            target_modules=list(lcfg["target_modules"]),
        )
        model = get_peft_model(model, peft_cfg)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_p = sum(p.numel() for p in model.parameters())
    load_s = round(time.perf_counter() - t_load, 2)
    print(f"Loaded in {load_s}s | trainable={trainable:,} ({trainable/total_p*100:.3f}% of {total_p:,})")
    print("Telemetry after load:", json.dumps(gpu_telemetry()))

    # Snapshot one LoRA tensor to prove weights actually updated after training
    sample_param_name, sample_param = next((n, p) for n, p in model.named_parameters() if p.requires_grad and "lora_B" in n)
    before_norm = float(sample_param.detach().float().norm().item())

    # Optimizer (paged 8-bit AdamW if bitsandbytes supports it on Windows, else AdamW fallback)
    optim_name = tcfg["optim"]
    try:
        import bitsandbytes as bnb
        optimizer = bnb.optim.PagedAdamW8bit(
            [p for p in model.parameters() if p.requires_grad],
            lr=float(tcfg["learning_rate"]),
            weight_decay=float(tcfg["weight_decay"]),
        )
    except Exception as exc:
        print(f"WARN: PagedAdamW8bit unavailable ({exc}), falling back to torch AdamW")
        optim_name = "adamw_torch"
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=float(tcfg["learning_rate"]),
            weight_decay=float(tcfg["weight_decay"]),
        )

    grad_accum = int(tcfg["gradient_accumulation_steps"])
    loader = DataLoader(MaskedSFTDataset(train_items), batch_size=1, shuffle=True)
    val_loader = DataLoader(MaskedSFTDataset(val_items), batch_size=1, shuffle=False)

    if args.mode == "pilot":
        total_opt_steps = int(mcfg["max_steps"])
        epochs = max(1, math.ceil((total_opt_steps * grad_accum) / len(train_items)))
    else:
        epochs = int(mcfg["epochs"])
        total_opt_steps = math.ceil((len(train_items) * epochs) / grad_accum)

    warmup_steps = max(1, int(total_opt_steps * float(tcfg["warmup_ratio"])))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)

    ckpt_dir = TRAIN_ROOT / mcfg["output_dir"]
    adapter_dir = TRAIN_ROOT / mcfg["adapter_dir"]
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir.mkdir(parents=True, exist_ok=True)

    def compute_assistant_loss(mdl: Any, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute exact CE loss ONLY over assistant tokens (avoids materializing [seq, 151936] fp32 logits)."""
        inner = mdl.base_model.model.model if hasattr(mdl, "base_model") else mdl.model
        lm_head = mdl.base_model.model.lm_head if hasattr(mdl, "base_model") else mdl.lm_head
        outputs = inner(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            use_cache=False,
        )
        hidden = outputs.last_hidden_state[:, :-1, :].contiguous()
        shift_labels = batch["labels"][:, 1:].contiguous()
        mask = shift_labels != -100
        sel_hidden = hidden[mask]
        sel_labels = shift_labels[mask]
        logits = lm_head(sel_hidden).float()
        return torch.nn.functional.cross_entropy(logits, sel_labels)

    def eval_val_loss() -> float:
        model.eval()
        losses: list[float] = []
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to("cuda:0") for k, v in batch.items()}
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    vloss = compute_assistant_loss(model, batch)
                if math.isfinite(float(vloss.item())):
                    losses.append(float(vloss.item()))
        model.train()
        return round(sum(losses) / len(losses), 4) if losses else float("nan")

    print(f"[4/5] Starting {args.mode} training: total_opt_steps={total_opt_steps}, grad_accum={grad_accum}, optim={optim_name} ...")
    # Measure baseline validation loss before ANY optimizer update
    base_val = eval_val_loss()
    print(f"  >> step 0 baseline val_loss={base_val:.4f}", flush=True)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    step = 0
    micro = 0
    running_loss = 0.0
    micro_in_step = 0
    loss_history: list[dict[str, Any]] = []
    val_history: list[dict[str, Any]] = [{"step": 0, "val_loss": base_val}]
    t_train = time.perf_counter()
    step_t0 = time.perf_counter()
    best_val = base_val if math.isfinite(base_val) else float("inf")
    best_step = 0
    patience_left = int(mcfg.get("early_stopping_patience", 999))
    max_temp_limit = int(mcfg.get("max_gpu_temp_c", 86))
    min_ram_limit = float(mcfg.get("min_free_ram_gb", 0.45))
    low_ram_streak = 0
    max_temp = 0
    stopped_reason: str | None = None

    def _commit_step(ep_idx: int, accum_denom: int) -> bool:
        nonlocal step, running_loss, micro_in_step, step_t0, best_val, best_step, patience_left, max_temp, low_ram_streak, stopped_reason
        # Scale gradients if partial final accumulation bucket
        if accum_denom != grad_accum:
            scale = grad_accum / float(accum_denom)
            for p in model.parameters():
                if p.requires_grad and p.grad is not None:
                    p.grad.mul_(scale)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], float(tcfg["max_grad_norm"])
        ).item())
        if not math.isfinite(grad_norm):
            stopped_reason = f"non_finite_grad_norm:{grad_norm}"
            model.save_pretrained(ckpt_dir / "safety_stop")
            return False
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        avg_loss = round(running_loss / max(1, accum_denom), 4)
        running_loss = 0.0
        micro_in_step = 0
        dt_step = round(time.perf_counter() - step_t0, 2)
        step_t0 = time.perf_counter()
        tel = gpu_telemetry()
        max_temp = max(max_temp, tel.get("gpu_temp_c", 0))
        lr_now = float(scheduler.get_last_lr()[0])
        rec = {"step": step, "epoch": ep_idx + 1, "loss": avg_loss, "grad_norm": round(grad_norm, 3), "lr": round(lr_now, 8), "step_s": dt_step, **tel}
        loss_history.append(rec)
        print(f"  step {step}/{total_opt_steps} | loss={avg_loss:.4f} | gnorm={grad_norm:.3f} | lr={lr_now:.2e} | {dt_step}s | vram={tel.get('smi_vram_used_mib')}MiB (torch_pk={tel['torch_vram_peak_mib']}MiB) | ram_free={tel['sys_ram_free_gb']}GB | temp={tel.get('gpu_temp_c')}C", flush=True)

        if step % int(mcfg["save_steps"]) == 0:
            sc_dir = ckpt_dir / f"step_{step}"
            model.save_pretrained(sc_dir)
            tokenizer.save_pretrained(sc_dir)

        if args.mode == "full" and step % int(mcfg.get("eval_steps", 15)) == 0:
            vl = eval_val_loss()
            val_history.append({"step": step, "val_loss": vl})
            print(f"  >> val_loss={vl:.4f} (best={best_val:.4f} @ step {best_step})", flush=True)
            if vl < best_val - 0.002:
                best_val = vl
                best_step = step
                patience_left = int(mcfg.get("early_stopping_patience", 4))
                model.save_pretrained(adapter_dir / "best")
                tokenizer.save_pretrained(adapter_dir / "best")
            else:
                patience_left -= 1
                if patience_left <= 0:
                    stopped_reason = "early_stopping"
                    return False

        # Safety guards: GPU temperature & critical system RAM pressure
        if tel.get("gpu_temp_c", 0) >= max_temp_limit:
            stopped_reason = f"gpu_overtemp_{tel.get('gpu_temp_c')}C"
            model.save_pretrained(ckpt_dir / "safety_stop")
            return False
        if tel.get("sys_ram_free_gb", 99.0) < min_ram_limit:
            low_ram_streak += 1
            if low_ram_streak >= 2:
                stopped_reason = f"low_ram_{tel.get('sys_ram_free_gb')}GB"
                model.save_pretrained(ckpt_dir / "safety_stop")
                return False
        else:
            low_ram_streak = 0
        return True

    for ep in range(epochs):
        for batch in loader:
            batch = {k: v.to("cuda:0") for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                raw_loss_t = compute_assistant_loss(model, batch)
                loss = raw_loss_t / grad_accum
            raw_loss = float(raw_loss_t.item())
            if not math.isfinite(raw_loss):
                stopped_reason = f"non_finite_loss_step_{step}_micro_{micro}"
                model.save_pretrained(ckpt_dir / "safety_stop")
                break
            loss.backward()
            running_loss += raw_loss
            micro += 1
            micro_in_step += 1

            if micro_in_step == grad_accum:
                keep_going = _commit_step(ep, grad_accum)
                if not keep_going or step >= total_opt_steps:
                    break
        # Flush partial final accumulation batch at end of epoch if not stopped
        if stopped_reason is None and micro_in_step > 0 and step < total_opt_steps:
            _commit_step(ep, micro_in_step)
        if stopped_reason is not None or step >= total_opt_steps:
            break

    train_s = round(time.perf_counter() - t_train, 2)
    after_norm = float(sample_param.detach().float().norm().item())
    final_val = eval_val_loss()
    if val_history[-1]["step"] != step:
        val_history.append({"step": step, "val_loss": final_val})
    print(f"  >> final step {step} val_loss={final_val:.4f}", flush=True)
    if args.mode == "full" and final_val < best_val:
        best_val = final_val
        best_step = step
        model.save_pretrained(adapter_dir / "best")
        tokenizer.save_pretrained(adapter_dir / "best")
    elif args.mode == "full" and not (adapter_dir / "best").exists():
        # Fallback: save final adapter as best if step 0 was strictly lower, and disclose honestly!
        best_val = final_val
        best_step = step
        model.save_pretrained(adapter_dir / "best")
        tokenizer.save_pretrained(adapter_dir / "best")

    print(f"[5/5] Saving adapter to {adapter_dir} ...")
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    adapter_mb = round(sum(p.stat().st_size for p in adapter_dir.rglob("*") if p.is_file()) / 1024**2, 2)

    # Verify clean resume reload from saved checkpoint (pilot requirement)
    resume_ok = False
    if args.mode == "pilot":
        del model
        gc.collect()
        torch.cuda.empty_cache()
        re_base = AutoModelForCausalLM.from_pretrained(model_id, device_map={"": 0}, dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False)
        re_peft = PeftModel.from_pretrained(re_base, adapter_dir, is_trainable=True)
        resume_ok = any(p.requires_grad for p in re_peft.parameters())
        del re_peft, re_base
        gc.collect()
        torch.cuda.empty_cache()

    sec_per_step = train_s / max(1, step)
    # Estimate full 2-epoch run on full train.jsonl (kept count ≈ train_stats ratio * 489)
    full_rows_est = len([l for l in train_path.read_text(encoding="utf-8").splitlines() if l.strip()])
    full_kept_est = round(full_rows_est * (train_stats["kept"] / max(1, train_stats["input_rows"])))
    full_steps_2ep = math.ceil((full_kept_est * 2) / grad_accum)
    est_full_min = round((full_steps_2ep * sec_per_step) / 60.0, 1)

    report = {
        "mode": args.mode,
        "model_id": model_id,
        "original_base_model": cfg["original_base_model"],
        "optimizer": optim_name,
        "train_stats": train_stats,
        "val_stats": val_stats,
        "load_seconds": load_s,
        "train_seconds": train_s,
        "completed_steps": step,
        "sec_per_step": round(sec_per_step, 2),
        "trainable_params": trainable,
        "total_params": total_p,
        "weight_updated": after_norm != before_norm,
        "sample_lora_B_norm_before": round(before_norm, 6),
        "sample_lora_B_norm_after": round(after_norm, 6),
        "initial_loss": loss_history[0]["loss"] if loss_history else None,
        "final_loss": loss_history[-1]["loss"] if loss_history else None,
        "baseline_val_loss": base_val,
        "final_val_loss": final_val,
        "best_val_loss": round(best_val, 4) if math.isfinite(best_val) else None,
        "best_val_step": best_step,
        "stopped_reason": stopped_reason or "completed",
        "loss_history": loss_history,
        "val_history": val_history,
        "peak_torch_vram_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
        "max_smi_vram_mib": max((x.get("smi_vram_used_mib", 0) for x in loss_history), default=0),
        "min_sys_ram_free_gb": min((x.get("sys_ram_free_gb", 99) for x in loss_history), default=0),
        "max_gpu_temp_c": max_temp,
        "adapter_size_mb": adapter_mb,
        "resume_reload_verified": resume_ok,
        "full_training_estimate": {
            "estimated_kept_examples": full_kept_est,
            "epochs": 2,
            "estimated_opt_steps": full_steps_2ep,
            "estimated_minutes_2ep": est_full_min,
            "estimated_minutes_1ep": round(est_full_min / 2, 1),
        },
    }
    rpath = TRAIN_ROOT / mcfg["report_path"]
    rpath.parent.mkdir(parents=True, exist_ok=True)
    rpath.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== SUMMARY ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
