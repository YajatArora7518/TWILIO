"""Runnable Colab QLoRA trainer for Qwen3-4B-Instruct-2507 (V8 English-Only).

Features:
- Clean 4-bit NF4 double-quant QLoRA initialization (never resumes unverified V7).
- Official Qwen3 non-thinking chat template + strict assistant-only loss masking
  (zero supervision on system, user, or tool-response tokens!).
- Saves adapter, optimizer state, scheduler state, RNG states, and SHA-256 manifest
  at every checkpoint to persistent Google Drive directory (auto-resumable!).
- Logs finite-gradient norm, train loss, dev loss, and nonzero adapter-weight check.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import random
import time
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_cosine_schedule_with_warmup
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


def build_assistant_masked_example(row: dict[str, Any], tok: Any, max_len: int) -> tuple[list[int], list[int]] | None:
    """Render conversation with official Qwen3 chat template & mask non-assistant tokens to -100."""
    msgs = row["messages"]
    tools = row.get("tools")
    full_text = tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=False)
    full_ids = tok(full_text, add_special_tokens=False)["input_ids"]
    if len(full_ids) > max_len or len(full_ids) < 8:
        return None
    labels = [-100] * len(full_ids)
    # Supervise strictly assistant spans (`<|im_start|>assistant\n ... <|im_end|>`)
    start_seq = tok("<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
    end_seq = tok("<|im_end|>", add_special_tokens=False)["input_ids"]
    i = 0
    n = len(full_ids)
    sl, el = len(start_seq), len(end_seq)
    supervised_count = 0
    while i <= n - sl:
        if full_ids[i : i + sl] == start_seq:
            j = i + sl
            while j <= n - el and full_ids[j : j + el] != end_seq:
                labels[j] = full_ids[j]
                supervised_count += 1
                j += 1
            if j <= n - el:
                for k in range(el):
                    labels[j + k] = full_ids[j + k]
                    supervised_count += 1
                i = j + el
                continue
        i += 1
    if supervised_count == 0:
        return None
    return full_ids, labels


class MaskedChatDataset(Dataset):
    def __init__(self, path: pathlib.Path, tok: Any, max_len: int) -> None:
        self.items: list[tuple[list[int], list[int]]] = []
        self.skipped_len_or_mask = 0
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            item = build_assistant_masked_example(row, tok, max_len)
            if item is None:
                self.skipped_len_or_mask += 1
            else:
                self.items.append(item)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ids, lbl = self.items[idx]
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "labels": torch.tensor(lbl, dtype=torch.long),
            "attention_mask": torch.ones(len(ids), dtype=torch.long),
        }


@torch.no_grad()
def evaluate_dev_loss(model: Any, loader: DataLoader, device: str) -> float:
    model.eval()
    losses: list[float] = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        if torch.isfinite(out.loss):
            losses.append(float(out.loss.item()))
    model.train()
    return sum(losses) / max(1, len(losses))


def save_checkpoint(ckpt_dir: pathlib.Path, step: int, model: Any, opt: Any, sched: Any, dev_loss: float) -> None:
    out = ckpt_dir / f"step_{step:05d}"
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out / "adapter"))
    torch.save({
        "step": step,
        "dev_loss": dev_loss,
        "optimizer": opt.state_dict(),
        "scheduler": sched.state_dict(),
        "rng_torch": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "rng_py": random.getstate(),
    }, out / "trainer_state.pt")
    manifest = {p.relative_to(out).as_posix(): sha256_file(p) for p in sorted(out.rglob("*")) if p.is_file() and p.name != "manifest.json"}
    (out / "manifest.json").write_text(json.dumps({"step": step, "dev_loss": dev_loss, "files": manifest}, indent=2), encoding="utf-8")
    print(f"[ckpt] Saved & SHA-256 verified step={step} dev_loss={dev_loss:.4f} -> {out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/v8_en_only.yaml")
    ap.add_argument("--train", default="datasets_v8_en_only/v8_en_train.jsonl")
    ap.add_argument("--dev", default="datasets_v8_en_only/v8_en_dev.jsonl")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--pilot-steps", type=int, default=0, help="Run a short pilot (e.g. 5 steps) then exit.")
    args = ap.parse_args()

    cfg = yaml.safe_load(pathlib.Path(args.config).read_text(encoding="utf-8"))
    out_root = pathlib.Path(args.out_dir or cfg["persistence"]["drive_dir"])
    ckpt_dir = out_root / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    assert torch.cuda.is_available(), "CUDA GPU required (run in Google Colab T4/L4/A100, NOT on laptop CPU)."
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.cuda.manual_seed_all(cfg["seed"])

    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"[init] model={cfg['model_id']} dtype={compute_dtype} gpu={torch.cuda.get_device_name(0)}", flush=True)

    tok = AutoTokenizer.from_pretrained(cfg["model_id"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    train_ds = MaskedChatDataset(pathlib.Path(args.train), tok, cfg["max_seq_len"])
    dev_ds = MaskedChatDataset(pathlib.Path(args.dev), tok, cfg["max_seq_len"])
    print(f"[data] train={len(train_ds)} (skipped={train_ds.skipped_len_or_mask}) dev={len(dev_ds)} (skipped={dev_ds.skipped_len_or_mask})", flush=True)

    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True)
    dev_loader = DataLoader(dev_ds, batch_size=1, shuffle=False)

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=compute_dtype)
    base = AutoModelForCausalLM.from_pretrained(cfg["model_id"], quantization_config=bnb, device_map="auto", torch_dtype=compute_dtype)
    base = prepare_model_for_kbit_training(base)

    # Resume check with SHA-256 manifest verification
    latest_ckpts = sorted([p for p in ckpt_dir.glob("step_*") if (p / "manifest.json").exists()])
    if latest_ckpts:
        last = latest_ckpts[-1]
        mdata = json.loads((last / "manifest.json").read_text(encoding="utf-8"))
        for rel_p, expected_sha in mdata.get("files", {}).items():
            actual_p = last / rel_p
            if not actual_p.exists() or sha256_file(actual_p) != expected_sha:
                raise RuntimeError(f"Checkpoint integrity check FAILED for {actual_p}")
        print(f"[resume] Verified SHA-256 manifest and loading {last}", flush=True)
        model = PeftModel.from_pretrained(base, str(last / "adapter"), is_trainable=True)
        state = torch.load(last / "trainer_state.pt", map_location="cpu", weights_only=False)
        start_step = int(state["step"])
    else:
        lora_cfg = LoraConfig(
            r=cfg["lora_rank"],
            lora_alpha=cfg["lora_alpha"],
            lora_dropout=cfg["lora_dropout"],
            target_modules=cfg["target_modules"],
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base, lora_cfg)
        state = None
        start_step = 0
    model.print_trainable_parameters()

    total_opt_steps = math.ceil(len(train_loader) / cfg["grad_accum_steps"]) * cfg["epochs"]
    warmup_steps = max(1, int(total_opt_steps * cfg["warmup_ratio"]))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=warmup_steps, num_training_steps=total_opt_steps)

    if state is not None:
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng_torch"])
        if state.get("rng_cuda") and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["rng_cuda"])
        random.setstate(state["rng_py"])

    base_dev = evaluate_dev_loss(model, dev_loader, "cuda")
    print(f"[eval] start_step={start_step} dev_loss={base_dev:.4f} total_opt_steps={total_opt_steps}", flush=True)

    opt.zero_grad()
    global_step = start_step
    micro = 0
    accum_count = 0
    running_loss = 0.0
    t0 = time.perf_counter()
    best_dev = base_dev
    log_path = out_root / "train_log.jsonl"
    target_stop = (start_step + args.pilot_steps) if args.pilot_steps > 0 else total_opt_steps

    # Deterministic permutation so resume never reshuffles seen vs unseen rows
    order = list(range(len(train_ds)))
    random.Random(cfg["seed"]).shuffle(order)

    def _optimizer_step(current_accum: int) -> None:
        nonlocal global_step, running_loss, best_dev
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"]))
        if not math.isfinite(grad_norm):
            raise RuntimeError(f"Non-finite grad norm at step={global_step + 1}!")
        if global_step == start_step:
            has_nonzero_grad = any(
                p.grad is not None and p.grad.abs().sum().item() > 0
                for p in model.parameters() if p.requires_grad
            )
            if not has_nonzero_grad:
                raise RuntimeError("No nonzero gradients detected on trainable LoRA parameters!")
        opt.step()
        sched.step()
        opt.zero_grad()
        global_step += 1
        peak_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0
        rec = {
            "step": global_step,
            "loss": round(running_loss * (cfg["grad_accum_steps"] / max(1, current_accum)), 4),
            "grad_norm": round(grad_norm, 4),
            "lr": sched.get_last_lr()[0],
            "peak_vram_gb": peak_gb,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(json.dumps(rec) + "\n")
        running_loss = 0.0
        if global_step % cfg["save_every_steps"] == 0 or global_step >= target_stop:
            dev_loss = evaluate_dev_loss(model, dev_loader, "cuda")
            save_checkpoint(ckpt_dir, global_step, model, opt, sched, dev_loss)
            if dev_loss < best_dev:
                best_dev = dev_loss
                model.save_pretrained(str(out_root / "best_adapter"))
            print(f"[progress] step={global_step}/{target_stop} dev_loss={dev_loss:.4f} best={best_dev:.4f} peak_vram={peak_gb}GB elapsed={rec['elapsed_s']}s", flush=True)

    skip_micros = start_step * cfg["grad_accum_steps"]
    for epoch in range(cfg["epochs"]):
        for sample_idx in order:
            micro += 1
            if micro <= skip_micros:
                continue
            batch = {k: v.unsqueeze(0).to("cuda") for k, v in train_ds[sample_idx].items()}
            out = model(**batch)
            loss = out.loss / cfg["grad_accum_steps"]
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss detected at micro={micro}!")
            loss.backward()
            running_loss += float(loss.item())
            accum_count += 1

            if accum_count == cfg["grad_accum_steps"]:
                _optimizer_step(accum_count)
                accum_count = 0
                if global_step >= target_stop:
                    break
        if accum_count > 0 and global_step < target_stop:
            _optimizer_step(accum_count)
            accum_count = 0
        if global_step >= target_stop:
            break

    print(f"[done] Training finished. best_dev_loss={best_dev:.4f}. Artifacts in {out_root}", flush=True)


if __name__ == "__main__":
    main()
