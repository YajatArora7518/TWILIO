"""V3-EN Crash-Safe QLoRA Trainer — atomic Drive checkpoints, full state resume, SHA-256 checks."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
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
from checkpoint_utils import (
    atomic_write_json,
    backup_checkpoint_atomic,
    find_latest_valid_checkpoint,
    load_full_checkpoint_state,
    restore_rng_state,
    save_full_checkpoint_state,
    sync_file_atomic,
    verify_adapter_weights_updated,
    verify_checkpoint_dir,
)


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
    """Lossless CE computed ONLY on exact supervised assistant spans."""
    inner = mdl.base_model.model.model if hasattr(mdl, "base_model") else mdl.model
    lm_head = mdl.base_model.model.lm_head if hasattr(mdl, "base_model") else mdl.lm_head
    out = inner(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False)
    hidden = out.last_hidden_state[0, :-1, :]
    shift_lbl = batch["labels"][0, 1:]

    if not turn_weights:
        mask = shift_lbl != -100
        logits = lm_head(hidden[mask]).float()
        return torch.nn.functional.cross_entropy(logits, shift_lbl[mask])

    spans = (
        batch["spans"][0]
        if isinstance(batch["spans"], list) and batch["spans"] and isinstance(batch["spans"][0], list)
        else batch["spans"]
    )
    losses = []
    weights = []
    for sp in spans:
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


def _deterministic_perm(n: int, seed: int) -> tuple[list[int], str]:
    perm = list(range(n))
    random.Random(seed).shuffle(perm)
    ph = hashlib.sha256(",".join(map(str, perm)).encode("utf-8")).hexdigest()[:16]
    return perm, ph


def _write_summary(
    out_dir: Path,
    backup_exp_dir: Path | None,
    summary: dict[str, Any],
) -> None:
    s_path = out_dir / "train_summary.json"
    atomic_write_json(s_path, summary)
    if backup_exp_dir is not None:
        sync_file_atomic(s_path, backup_exp_dir / "train_summary.json")


def run_experiment(
    cfg_path: Path,
    pkg_root: Path,
    *,
    max_steps_override: int | None = None,
    resume_dir: str | None = None,
    backup_root: Path | None = None,
    resume_auto: bool = True,
) -> dict[str, Any]:
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    tcfg, lcfg = cfg["training"], cfg["lora"]
    exp_name = cfg["experiment_name"]
    turn_weights = tcfg.get("turn_weights")
    seed = int(tcfg["seed"])

    out_dir = pkg_root / "outputs" / exp_name
    out_dir.mkdir(parents=True, exist_ok=True)
    backup_exp_dir = (Path(backup_root) / exp_name) if backup_root else None
    if backup_exp_dir is not None:
        backup_exp_dir.mkdir(parents=True, exist_ok=True)

    # Resolve resume checkpoint (explicit > latest verified local/Drive checkpoint when resume_auto)
    resolved_resume: Path | None = Path(resume_dir) if resume_dir else None
    if resolved_resume is None and resume_auto:
        roots = [pkg_root / "outputs"] + ([Path(backup_root)] if backup_root else [])
        found = find_latest_valid_checkpoint(exp_name, roots, require_training_state=True)
        if found is not None:
            resolved_resume = Path(found["path"])
            print(f"[{exp_name}] AUTO-RESUME detected verified checkpoint: step_{found['step']} @ {resolved_resume}", flush=True)

    grad_accum = int(tcfg["gradient_accumulation_steps"])
    save_every = int(tcfg.get("save_steps", 5))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats()

    dtype = (
        detect_compute_dtype()
        if tcfg.get("compute_dtype", "auto") == "auto"
        else (torch.bfloat16 if tcfg["compute_dtype"] == "bfloat16" else torch.float16)
    )
    tok = load_official_tokenizer(cfg["model_id"], pkg_root / "configs/qwen3_official_chat_template.jinja")

    def _load(rel: str):
        items = []
        for l in (pkg_root / rel).read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            res = tokenize_with_exact_mask(tok, r["messages"], r["tools"], int(tcfg["max_seq_len"]))
            if res is not None:
                items.append(res)
        return items

    train_items = _load(cfg["datasets"]["train"])
    val_items = _load(cfg["datasets"]["validation"])
    total_full_steps = math.ceil(len(train_items) / grad_accum)
    max_steps = int(max_steps_override or tcfg.get("max_steps") or total_full_steps)
    perm, perm_sha = _deterministic_perm(len(train_items), seed)

    # Short-circuit if the verified resume checkpoint already reached max_steps!
    saved_state: dict[str, Any] | None = None
    if resolved_resume is not None:
        saved_state = load_full_checkpoint_state(resolved_resume, map_location="cpu")
        if int(saved_state["step"]) >= max_steps:
            ok_w, w_stats = verify_adapter_weights_updated(resolved_resume)
            if not ok_w:
                raise RuntimeError(f"Completed checkpoint failed weight-update check: {w_stats}")
            print(f"[{exp_name}] ALREADY COMPLETE at step {saved_state['step']}/{max_steps} (lora_b_l2={w_stats['total_lora_b_l2']}) — skipping training!", flush=True)
            summary = {
                "experiment_name": exp_name, "config": cfg, "dtype": str(dtype),
                "completed_steps": int(saved_state["step"]),
                "resumed_from": str(resolved_resume),
                "train_seconds": round(float(saved_state.get("elapsed_seconds", 0.0)), 2),
                "baseline_val_loss": saved_state["val_history"][0]["val_loss"] if saved_state.get("val_history") else None,
                "loss_history": saved_state.get("loss_history", []),
                "val_history": saved_state.get("val_history", []),
                "saved_checkpoints": [
                    {"step": int(h["step"]), "path": str(resolved_resume if int(h["step"]) == int(saved_state["step"]) else (resolved_resume.parent / f"step_{h['step']}")), "val_loss": h["val_loss"]}
                    for h in saved_state.get("val_history", []) if int(h["step"]) > 0
                ],
                "backup_root": str(backup_root) if backup_root else None,
                "latest_weight_check": w_stats,
            }
            _write_summary(out_dir, backup_exp_dir, summary)
            return summary

    print(f"[{exp_name}] dtype={dtype} | train={len(train_items)} | val={len(val_items)} | max_steps={max_steps} | turn_weights={turn_weights} | backup={backup_exp_dir}")

    load_kwargs: dict[str, Any] = {"device_map": {"": 0}, "dtype": dtype, "low_cpu_mem_usage": True}
    try:
        base = AutoModelForCausalLM.from_pretrained(cfg["model_id"], use_kernels=False, **load_kwargs)
    except TypeError:
        base = AutoModelForCausalLM.from_pretrained(cfg["model_id"], **load_kwargs)
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()

    if resolved_resume is not None:
        model = PeftModel.from_pretrained(base, str(resolved_resume), is_trainable=True)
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

    def _collate(xs):
        return xs[0]

    va_loader = DataLoader(ExactMaskedDataset(val_items[:80]), batch_size=1, shuffle=False, collate_fn=_collate)
    warmup = max(1, int(max_steps * float(tcfg.get("warmup_ratio", 0.1))))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup, max_steps)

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

    # Restore state if resuming, otherwise record clean step-0 baseline val_loss
    saved_ckpts: list[dict[str, Any]] = []
    prior_elapsed = 0.0
    if saved_state is not None:
        if saved_state.get("perm_sha256") and saved_state["perm_sha256"] != perm_sha:
            raise RuntimeError("Dataset/seed permutation mismatch on resume! Refusing to corrupt training order.")
        optimizer.load_state_dict(saved_state["optimizer_state_dict"])
        scheduler.load_state_dict(saved_state["scheduler_state_dict"])
        restore_rng_state(saved_state.get("rng_state"))
        step = int(saved_state["step"])
        sample_cursor = int(saved_state["sample_cursor"])
        loss_hist = list(saved_state.get("loss_history", []))
        val_hist = list(saved_state.get("val_history", []))
        best_vl = saved_state.get("best_val_loss")
        prior_elapsed = float(saved_state.get("elapsed_seconds", 0.0))
        base_vl = val_hist[0]["val_loss"] if val_hist else eval_vl()
        for h in val_hist:
            if int(h["step"]) > 0:
                sp = out_dir / f"step_{h['step']}"
                if not sp.exists() and backup_exp_dir is not None and (backup_exp_dir / f"step_{h['step']}").exists():
                    sp = backup_exp_dir / f"step_{h['step']}"
                saved_ckpts.append({"step": int(h["step"]), "path": str(sp), "val_loss": h["val_loss"]})
        print(f"  RESUMED at step={step}/{max_steps} | sample_cursor={sample_cursor} | prior_elapsed={prior_elapsed:.1f}s | base_vl={base_vl}", flush=True)
    else:
        step = 0
        sample_cursor = 0
        loss_hist = []
        base_vl = eval_vl()
        val_hist = [{"step": 0, "val_loss": base_vl}]
        best_vl = base_vl
        print(f"  step 0 baseline val_loss={base_vl:.4f}", flush=True)

    tr_ds = ExactMaskedDataset(train_items)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    micro_in = 0
    running = 0.0
    t0 = time.perf_counter()
    st0 = time.perf_counter()
    latest_w_stats: dict[str, Any] | None = None

    def _checkpoint_now(cur_step: int, cur_cursor: int) -> None:
        nonlocal best_vl, latest_w_stats
        vl = eval_vl()
        val_hist.append({"step": cur_step, "val_loss": vl})
        if best_vl is None or (math.isfinite(vl) and vl < best_vl):
            best_vl = vl
        cd = out_dir / f"step_{cur_step}"
        cd.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(cd)
        tok.save_pretrained(cd)

        ok_w, w_stats = verify_adapter_weights_updated(cd)
        latest_w_stats = w_stats
        if not ok_w:
            raise RuntimeError(f"Saved checkpoint {cd.name} failed weight-update check: {w_stats}")

        elapsed_total = prior_elapsed + (time.perf_counter() - t0)
        save_full_checkpoint_state(
            cd,
            optimizer=optimizer,
            scheduler=scheduler,
            meta={
                "experiment_name": exp_name,
                "max_steps": max_steps,
                "dtype": str(dtype),
                "lora_r": int(lcfg["r"]),
                "lora_alpha": int(lcfg["lora_alpha"]),
                "learning_rate": float(tcfg["learning_rate"]),
                "turn_weights": turn_weights,
                "val_loss": vl,
                "weight_check": w_stats,
            },
            loss_history=loss_hist,
            val_history=val_hist,
            step=cur_step,
            sample_cursor=cur_cursor,
            perm_sha256=perm_sha,
            best_val_loss=best_vl,
            elapsed_seconds=elapsed_total,
        )

        ok_loc, rep_loc = verify_checkpoint_dir(cd, require_training_state=True)
        if not ok_loc:
            raise RuntimeError(f"Local checkpoint verification failed for {cd}: {rep_loc['errors']}")

        backup_info = None
        if backup_exp_dir is not None:
            bdir = backup_exp_dir / f"step_{cur_step}"
            b_rep = backup_checkpoint_atomic(cd, bdir, require_training_state=True)
            backup_info = {"path": str(bdir), "manifest_files_verified": b_rep["manifest_files_verified"]}
            print(f"    >> DRIVE BACKUP VERIFIED: {bdir} ({b_rep['manifest_files_verified']} files SHA-256 OK)", flush=True)

        rec: dict[str, Any] = {
            "step": cur_step,
            "path": str(cd),
            "val_loss": vl,
            "lora_b_l2": w_stats["total_lora_b_l2"],
            "verified_local": True,
            "drive_backup": backup_info,
        }
        saved_ckpts.append(rec)
        print(f"    >> saved {cd.name} | val_loss={vl:.4f} | lora_b_l2={w_stats['total_lora_b_l2']}", flush=True)

        # Persist summary immediately after every checkpoint!
        _write_summary(out_dir, backup_exp_dir, {
            "experiment_name": exp_name, "config": cfg, "dtype": str(dtype),
            "completed_steps": cur_step, "max_steps": max_steps,
            "resumed_from": str(resolved_resume) if resolved_resume else None,
            "train_seconds": round(elapsed_total, 2),
            "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
            "baseline_val_loss": base_vl, "best_val_loss": best_vl,
            "loss_history": loss_hist, "val_history": val_hist,
            "saved_checkpoints": saved_ckpts,
            "backup_root": str(backup_root) if backup_root else None,
            "latest_weight_check": latest_w_stats,
        })

    while step < max_steps and sample_cursor < len(perm):
        b = tr_ds[perm[sample_cursor]]
        sample_cursor += 1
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
            gn = float(torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], float(tcfg["max_grad_norm"])
            ).item())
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
            loss_hist.append({
                "step": step, "loss": avg_l, "grad_norm": round(gn, 3),
                "step_s": dt, "vram_peak_mib": pk, "ram_free_gb": ram_f,
            })
            print(f"  step {step}/{max_steps} | loss={avg_l:.4f} | gnorm={gn:.3f} | {dt}s | vram_pk={pk}MiB | ram_free={ram_f}GB", flush=True)
            if step % save_every == 0 or step == max_steps:
                _checkpoint_now(step, sample_cursor)

    summary = {
        "experiment_name": exp_name, "config": cfg, "dtype": str(dtype),
        "completed_steps": step, "max_steps": max_steps,
        "resumed_from": str(resolved_resume) if resolved_resume else None,
        "train_seconds": round(prior_elapsed + (time.perf_counter() - t0), 2),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
        "baseline_val_loss": base_vl, "best_val_loss": best_vl,
        "loss_history": loss_hist, "val_history": val_hist,
        "saved_checkpoints": saved_ckpts,
        "backup_root": str(backup_root) if backup_root else None,
        "latest_weight_check": latest_w_stats,
    }
    _write_summary(out_dir, backup_exp_dir, summary)
    del model, base, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--resume", default=None)
    p.add_argument("--backup-dir", default=None)
    p.add_argument("--no-auto-resume", action="store_true")
    a = p.parse_args()
    run_experiment(
        Path(a.config),
        Path(__file__).resolve().parents[1],
        max_steps_override=a.max_steps,
        resume_dir=a.resume,
        backup_root=Path(a.backup_dir) if a.backup_dir else None,
        resume_auto=not a.no_auto_resume,
    )
