"""V3 QLoRA Trainer — exact official non-thinking template + turn-balanced assistant-only loss."""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import psutil
import torch
import yaml
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, get_cosine_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_loss_masks import load_official_tokenizer, tokenize_with_exact_mask


def detect_compute_dtype() -> torch.dtype:
    if not torch.cuda.is_available():
        return torch.float32
    major, _ = torch.cuda.get_device_capability(0)
    return torch.bfloat16 if (major >= 8 and torch.cuda.is_bf16_supported()) else torch.float16


class ExactMaskedDataset(Dataset):
    def __init__(self, items: list[tuple[list[int], list[int], list[dict[str, Any]]]]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        ids, lbls, spans = self.items[idx]
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "labels": torch.tensor(lbls, dtype=torch.long),
            "attention_mask": torch.ones(len(ids), dtype=torch.long),
            "spans": spans,
        }


def compute_weighted_assistant_loss(
    mdl: Any,
    batch: dict[str, Any],
    turn_weights: dict[str, float] | None = None,
) -> torch.Tensor:
    """Lossless CE computed ONLY on exact supervised assistant spans.

    When `turn_weights` is provided, averages CE per assistant turn first (preventing long
    post-tool JSON replies or tool-call spans from drowning out short clarification/refusal turns!).
    """
    inner = mdl.base_model.model.model if hasattr(mdl, "base_model") else mdl.model
    lm_head = mdl.base_model.model.lm_head if hasattr(mdl, "base_model") else mdl.lm_head
    out = inner(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False)
    hidden = out.last_hidden_state[0, :-1, :]  # [seq-1, dim]
    shift_lbl = batch["labels"][0, 1:]         # [seq-1]

    if not turn_weights:
        mask = shift_lbl != -100
        logits = lm_head(hidden[mask]).float()
        return torch.nn.functional.cross_entropy(logits, shift_lbl[mask])

    spans = batch["spans"][0] if isinstance(batch["spans"], list) and batch["spans"] and isinstance(batch["spans"][0], list) else batch["spans"]
    losses = []
    weights = []
    for sp in spans:
        # Shifted indices cover [start-1, end-1)
        s_idx = max(0, int(sp["start"]) - 1)
        e_idx = min(shift_lbl.shape[0], int(sp["end"]) - 1)
        if e_idx <= s_idx:
            continue
        logits = lm_head(hidden[s_idx:e_idx]).float()
        tloss = torch.nn.functional.cross_entropy(logits, shift_lbl[s_idx:e_idx])
        losses.append(tloss)
        weights.append(float(turn_weights.get(sp["kind"], 1.0)))
    if not losses:
        return hidden.sum() * 0.0
    w_sum = sum(weights)
    return sum(l * (w / w_sum) for l, w in zip(losses, weights))


def run_experiment(cfg_path: Path, pkg_root: Path, *, max_steps_override: int | None = None, resume_dir: str | None = None) -> dict[str, Any]:
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    tcfg, lcfg = cfg["training"], cfg["lora"]
    turn_weights = tcfg.get("turn_weights")  # e.g. {"tool_call": 1.0, "direct_no_tool": 2.0, "post_tool_reply": 0.6}

    torch.manual_seed(int(tcfg["seed"]))
    torch.cuda.manual_seed_all(int(tcfg["seed"]))
    torch.cuda.reset_peak_memory_stats()

    dtype = detect_compute_dtype() if tcfg.get("compute_dtype", "auto") == "auto" else (torch.bfloat16 if tcfg["compute_dtype"] == "bfloat16" else torch.float16)
    tok = load_official_tokenizer(cfg["model_id"], pkg_root / "configs/qwen3_official_chat_template.jinja")

    def _load(rel: str):
        items = []
        for l in (pkg_root / rel).read_text(encoding="utf-8").splitlines():
            if not l.strip(): continue
            r = json.loads(l)
            res = tokenize_with_exact_mask(tok, r["messages"], r["tools"], int(tcfg["max_seq_len"]))
            if res is not None:
                items.append(res)
        return items

    train_items = _load(cfg["datasets"]["train"])
    val_items = _load(cfg["datasets"]["validation"])
    print(f"[{cfg['experiment_name']}] dtype={dtype} | train={len(train_items)} | val={len(val_items)} | turn_weights={turn_weights}")

    load_kwargs: dict[str, Any] = {"device_map": {"": 0}, "dtype": dtype, "low_cpu_mem_usage": True}
    try:
        base = AutoModelForCausalLM.from_pretrained(cfg["model_id"], use_kernels=False, **load_kwargs)
    except TypeError:
        base = AutoModelForCausalLM.from_pretrained(cfg["model_id"], **load_kwargs)
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()

    if resume_dir:
        model = PeftModel.from_pretrained(base, resume_dir, is_trainable=True)
    else:
        model = get_peft_model(base, LoraConfig(
            r=int(lcfg["r"]), lora_alpha=int(lcfg["lora_alpha"]), lora_dropout=float(lcfg["lora_dropout"]),
            bias="none", task_type="CAUSAL_LM", target_modules=list(lcfg["target_modules"]),
        ))

    import bitsandbytes as bnb
    optimizer = bnb.optim.PagedAdamW8bit(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(tcfg["learning_rate"]), weight_decay=float(tcfg["weight_decay"]),
    )

    grad_accum = int(tcfg["gradient_accumulation_steps"])
    def _collate(xs): return xs[0]
    tr_loader = DataLoader(ExactMaskedDataset(train_items), batch_size=1, shuffle=True, collate_fn=_collate)
    va_loader = DataLoader(ExactMaskedDataset(val_items[:80]), batch_size=1, shuffle=False, collate_fn=_collate)

    total_full_steps = math.ceil(len(train_items) / grad_accum)
    max_steps = int(max_steps_override or tcfg.get("max_steps") or total_full_steps)
    warmup = max(1, int(max_steps * float(tcfg.get("warmup_ratio", 0.1))))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup, max_steps)

    out_dir = pkg_root / "outputs" / cfg["experiment_name"]
    out_dir.mkdir(parents=True, exist_ok=True)

    def eval_vl() -> float:
        model.eval()
        ls = []
        with torch.no_grad():
            for b in va_loader:
                bt = {k: v.unsqueeze(0).to("cuda:0") for k, v in b.items() if k != "spans"}
                bt["spans"] = b["spans"]
                with torch.amp.autocast("cuda", dtype=dtype):
                    vl = compute_weighted_assistant_loss(model, bt, turn_weights=None)
                if math.isfinite(float(vl.item())):
                    ls.append(float(vl.item()))
        model.train()
        return round(sum(ls) / len(ls), 4) if ls else float("nan")

    base_vl = eval_vl()
    val_hist = [{"step": 0, "val_loss": base_vl}]
    print(f"  step 0 baseline val_loss={base_vl:.4f}", flush=True)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    step = micro_in = 0
    running = 0.0
    loss_hist = []
    saved = []
    t0 = time.perf_counter()
    st0 = time.perf_counter()
    save_every = int(tcfg.get("save_steps", 5))

    for b in tr_loader:
        bt = {k: v.unsqueeze(0).to("cuda:0") for k, v in b.items() if k != "spans"}
        bt["spans"] = b["spans"]
        with torch.amp.autocast("cuda", dtype=dtype):
            rl_t = compute_weighted_assistant_loss(model, bt, turn_weights=turn_weights)
            loss = rl_t / grad_accum
        rl = float(rl_t.item())
        if not math.isfinite(rl):
            raise RuntimeError(f"Non-finite loss={rl} at step {step}")
        loss.backward()
        running += rl
        micro_in += 1
        if micro_in == grad_accum:
            gn = float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], float(tcfg["max_grad_norm"])).item())
            if not math.isfinite(gn):
                raise RuntimeError(f"Non-finite grad_norm={gn} at step {step}")
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            avg_l = round(running / grad_accum, 4)
            running = 0.0
            micro_in = 0
            dt = round(time.perf_counter() - st0, 2)
            st0 = time.perf_counter()
            pk = round(torch.cuda.max_memory_allocated() / 1024**2, 1)
            ram_f = round(psutil.virtual_memory().available / 1024**3, 2)
            loss_hist.append({"step": step, "loss": avg_l, "grad_norm": round(gn, 3), "step_s": dt, "vram_peak_mib": pk, "ram_free_gb": ram_f})
            print(f"  step {step}/{max_steps} | loss={avg_l:.4f} | gnorm={gn:.3f} | {dt}s | vram_pk={pk}MiB | ram_free={ram_f}GB", flush=True)
            if step % save_every == 0 or step == max_steps:
                vl = eval_vl()
                val_hist.append({"step": step, "val_loss": vl})
                cd = out_dir / f"step_{step}"
                model.save_pretrained(cd)
                tok.save_pretrained(cd)
                saved.append({"step": step, "path": str(cd), "val_loss": vl})
                print(f"    >> saved {cd.name} | val_loss={vl:.4f}", flush=True)
            if step >= max_steps:
                break

    summary = {
        "experiment_name": cfg["experiment_name"], "config": cfg,
        "dtype": str(dtype), "completed_steps": step,
        "train_seconds": round(time.perf_counter() - t0, 2),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
        "baseline_val_loss": base_vl, "loss_history": loss_hist,
        "val_history": val_hist, "saved_checkpoints": saved,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    del model, base, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--resume", default=None)
    a = p.parse_args()
    run_experiment(Path(a.config), Path(__file__).resolve().parents[1], max_steps_override=a.max_steps, resume_dir=a.resume)
