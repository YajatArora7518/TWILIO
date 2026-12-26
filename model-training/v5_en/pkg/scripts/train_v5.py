"""V5-EN Corrective Trainer — continues from verified V4 Step 90 adapter with a FRESH optimizer."""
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
from peft import PeftModel
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_loss_masks import load_official_tokenizer, tokenize_with_exact_mask
from checkpoint_utils import (
    atomic_write_json,
    backup_checkpoint_atomic,
    compute_sha256,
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


def build_smooth_cosine_scheduler(optimizer: Any, num_warmup_steps: int, num_training_steps: int) -> LambdaLR:
    """Linear warmup starting at 1/warmup (never 0.0 on step 1), cosine decay to 10% floor."""
    warm = max(1, int(num_warmup_steps))
    total = max(warm + 1, int(num_training_steps))

    def lr_lambda(step_idx: int) -> float:
        if step_idx < warm:
            return float(step_idx + 1) / float(warm)
        prog = min(1.0, max(0.0, float(step_idx - warm) / float(max(1, total - warm))))
        return 0.1 + 0.9 * (0.5 * (1.0 + math.cos(math.pi * prog)))

    return LambdaLR(optimizer, lr_lambda)


def verify_init_adapter(init_dir: Path, init_cfg: dict[str, Any], pkg_root: Path) -> dict[str, Any]:
    """Verify V4 Step 90 adapter integrity, SHA-256 manifest, LoRA config & learned weights."""
    ok_d, rep_d = verify_checkpoint_dir(init_dir, require_training_state=False)
    if not ok_d:
        raise RuntimeError(f"Init adapter dir verification failed ({init_dir}): {rep_d['errors']}")
    ok_w, w_stats = verify_adapter_weights_updated(init_dir)
    if not ok_w:
        raise RuntimeError(f"Init adapter weight-update check failed: {w_stats}")
    if int(w_stats.get("r", -1)) != int(init_cfg["expected_lora_r"]):
        raise RuntimeError(f"LoRA rank mismatch: {w_stats.get('r')} != {init_cfg['expected_lora_r']}")
    if int(w_stats.get("lora_alpha", -1)) != int(init_cfg["expected_lora_alpha"]):
        raise RuntimeError(f"LoRA alpha mismatch: {w_stats.get('lora_alpha')} != {init_cfg['expected_lora_alpha']}")
    if int(w_stats.get("lora_b_count", -1)) != int(init_cfg["expected_lora_b_count"]):
        raise RuntimeError(f"LoRA B tensor count mismatch: {w_stats.get('lora_b_count')} != {init_cfg['expected_lora_b_count']}")

    # Cross-check adapter_model.safetensors SHA-256 against bundled reference manifest if present!
    ref_mf_rel = init_cfg.get("reference_manifest")
    ref_sha_match = None
    if ref_mf_rel and (pkg_root / ref_mf_rel).exists():
        ref_mf = json.loads((pkg_root / ref_mf_rel).read_text(encoding="utf-8"))
        exp_sha = ref_mf.get("files", {}).get("adapter_model.safetensors", {}).get("sha256")
        if exp_sha:
            got_sha = compute_sha256(init_dir / "adapter_model.safetensors")
            if got_sha != exp_sha:
                raise RuntimeError(f"V4 Step 90 adapter SHA-256 mismatch! got={got_sha[:16]} exp={exp_sha[:16]}")
            ref_sha_match = True
    return {"dir_ok": True, "manifest_files": rep_d["manifest_files_verified"], "weights": w_stats, "reference_sha256_match": ref_sha_match}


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


def compute_weighted_assistant_loss(mdl: Any, batch: dict[str, Any], turn_weights: dict[str, float] | None = None) -> torch.Tensor:
    inner = mdl.base_model.model.model if hasattr(mdl, "base_model") else mdl.model
    lm_head = mdl.base_model.model.lm_head if hasattr(mdl, "base_model") else mdl.lm_head
    out = inner(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False)
    hidden = out.last_hidden_state[0, :-1, :]
    shift_lbl = batch["labels"][0, 1:]
    if not turn_weights:
        mask = shift_lbl != -100
        return torch.nn.functional.cross_entropy(lm_head(hidden[mask]).float(), shift_lbl[mask])
    spans = batch["spans"][0] if isinstance(batch["spans"], list) and batch["spans"] and isinstance(batch["spans"][0], list) else batch["spans"]
    losses, weights = [], []
    for sp in spans:
        s_idx, e_idx = max(0, int(sp["start"]) - 1), min(shift_lbl.shape[0], int(sp["end"]) - 1)
        if e_idx <= s_idx:
            continue
        losses.append(torch.nn.functional.cross_entropy(lm_head(hidden[s_idx:e_idx]).float(), shift_lbl[s_idx:e_idx]))
        weights.append(float(turn_weights.get(sp["kind"], 1.0)))
    if not losses:
        return hidden.sum() * 0.0
    ws = sum(weights)
    return sum(l * (w / ws) for l, w in zip(losses, weights))


def _deterministic_perm(n: int, seed: int) -> tuple[list[int], str]:
    perm = list(range(n))
    random.Random(seed).shuffle(perm)
    return perm, hashlib.sha256(",".join(map(str, perm)).encode("utf-8")).hexdigest()[:16]


def _write_summary(out_dir: Path, backup_exp_dir: Path | None, summary: dict[str, Any]) -> None:
    s_path = out_dir / "train_summary.json"
    atomic_write_json(s_path, summary)
    if backup_exp_dir is not None:
        sync_file_atomic(s_path, backup_exp_dir / "train_summary.json")


def run_v5_training(
    cfg_path: Path,
    pkg_root: Path,
    *,
    init_adapter_override: Path | None = None,
    backup_root: Path | None = None,
    resume_auto: bool = True,
) -> dict[str, Any]:
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    tcfg, lcfg, icfg = cfg["training"], cfg["lora"], cfg["init_adapter"]
    exp_name = cfg["experiment_name"]
    seed = int(tcfg["seed"])
    turn_weights = tcfg.get("turn_weights")

    out_dir = pkg_root / "outputs" / exp_name
    out_dir.mkdir(parents=True, exist_ok=True)
    backup_exp_dir = (Path(backup_root) / exp_name) if backup_root else None
    if backup_exp_dir is not None:
        backup_exp_dir.mkdir(parents=True, exist_ok=True)

    train_path = pkg_root / cfg["datasets"]["train"]
    val_path = pkg_root / cfg["datasets"]["validation"]
    ds_hashes = {"train_sha256": compute_sha256(train_path)[:16], "val_sha256": compute_sha256(val_path)[:16]}
    cfg_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode("utf-8")).hexdigest()[:16]

    # Auto-resume any interrupted V5 checkpoint first!
    resolved_resume: Path | None = None
    if resume_auto:
        roots = [pkg_root / "outputs"] + ([Path(backup_root)] if backup_root else [])
        found = find_latest_valid_checkpoint(exp_name, roots, require_training_state=True)
        if found is not None:
            resolved_resume = Path(found["path"])
            print(f"[{exp_name}] AUTO-RESUME V5 checkpoint: step_{found['step']} @ {resolved_resume}", flush=True)

    # Verify V4 Step 90 init adapter strictly (only needed when starting fresh from V4 Step 90)
    init_dir = init_adapter_override or Path(icfg["drive_path"])
    init_report = None
    if resolved_resume is None:
        init_report = verify_init_adapter(init_dir, icfg, pkg_root)
        print(f"[{exp_name}] VERIFIED V4 Step 90 init adapter: sha256_match={init_report['reference_sha256_match']} | lora_b_l2={init_report['weights']['total_lora_b_l2']}", flush=True)

    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); torch.cuda.reset_peak_memory_stats()
    dtype = detect_compute_dtype() if tcfg.get("compute_dtype", "auto") == "auto" else (torch.bfloat16 if tcfg["compute_dtype"] == "bfloat16" else torch.float16)
    tok = load_official_tokenizer(cfg["model_id"], pkg_root / "configs/qwen3_official_chat_template.jinja")

    def _load(p: Path):
        out = []
        for l in p.read_text(encoding="utf-8").splitlines():
            if not l.strip(): continue
            r = json.loads(l)
            res = tokenize_with_exact_mask(tok, r["messages"], r["tools"], int(tcfg["max_seq_len"]))
            if res is not None: out.append(res)
        return out

    train_items, val_items = _load(train_path), _load(val_path)
    max_steps = int(tcfg["max_steps"])
    grad_accum = int(tcfg["gradient_accumulation_steps"])
    save_every = int(tcfg.get("save_steps", 10))
    perm, perm_sha = _deterministic_perm(len(train_items), seed)

    saved_state = load_full_checkpoint_state(resolved_resume, map_location="cpu") if resolved_resume else None
    if saved_state and int(saved_state["step"]) >= max_steps:
        ok_w, w_stats = verify_adapter_weights_updated(resolved_resume)
        if not ok_w: raise RuntimeError(w_stats)
        print(f"[{exp_name}] ALREADY COMPLETE at step {saved_state['step']}/{max_steps} — skipping!", flush=True)
        return {"experiment_name": exp_name, "completed_steps": int(saved_state["step"]), "val_history": saved_state.get("val_history", []), "loss_history": saved_state.get("loss_history", []), "latest_weight_check": w_stats}

    lk: dict[str, Any] = {"device_map": {"": 0}, "dtype": dtype, "low_cpu_mem_usage": True}
    try: base = AutoModelForCausalLM.from_pretrained(cfg["model_id"], use_kernels=False, **lk)
    except TypeError: base = AutoModelForCausalLM.from_pretrained(cfg["model_id"], **lk)
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()

    # Load either interrupted V5 checkpoint OR verified V4 Step 90 adapter (with FRESH optimizer!)
    load_adapter_from = resolved_resume if resolved_resume else init_dir
    model = PeftModel.from_pretrained(base, str(load_adapter_from), is_trainable=True)

    import bitsandbytes as bnb
    optimizer = bnb.optim.PagedAdamW8bit(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(tcfg["learning_rate"]), weight_decay=float(tcfg["weight_decay"]),
    )
    warmup = max(1, int(max_steps * float(tcfg.get("warmup_ratio", 0.1))))
    scheduler = build_smooth_cosine_scheduler(optimizer, warmup, max_steps)

    va_loader = DataLoader(ExactMaskedDataset(val_items[:80]), batch_size=1, shuffle=False, collate_fn=lambda xs: xs[0])
    def eval_vl() -> float:
        model.eval(); ls = []
        with torch.no_grad():
            for b in va_loader:
                bt = {k: v.unsqueeze(0).to("cuda:0") for k, v in b.items() if k != "spans"}; bt["spans"] = b["spans"]
                with torch.amp.autocast("cuda", dtype=dtype):
                    vl = compute_weighted_assistant_loss(model, bt, turn_weights=None)
                if math.isfinite(float(vl.item())): ls.append(float(vl.item()))
        model.train()
        return round(sum(ls) / len(ls), 4) if ls else float("nan")

    saved_ckpts: list[dict[str, Any]] = []
    prior_elapsed = 0.0
    if saved_state:
        if saved_state.get("perm_sha256") != perm_sha: raise RuntimeError("Permutation mismatch on V5 resume!")
        optimizer.load_state_dict(saved_state["optimizer_state_dict"])
        scheduler.load_state_dict(saved_state["scheduler_state_dict"])
        restore_rng_state(saved_state.get("rng_state"))
        step, sample_cursor = int(saved_state["step"]), int(saved_state["sample_cursor"])
        loss_hist, val_hist = list(saved_state.get("loss_history", [])), list(saved_state.get("val_history", []))
        best_vl = saved_state.get("best_val_loss")
        prior_elapsed = float(saved_state.get("elapsed_seconds", 0.0))
        base_vl = val_hist[0]["val_loss"] if val_hist else eval_vl()
        print(f"  RESUMED V5 step={step}/{max_steps} | cursor={sample_cursor} | lr={scheduler.get_last_lr()[0]:.2e}", flush=True)
    else:
        step = sample_cursor = 0
        loss_hist = []
        base_vl = eval_vl()
        val_hist = [{"step": 0, "val_loss": base_vl}]
        best_vl = base_vl
        print(f"  [{exp_name}] Fresh optimizer on V4 Step 90 | step0_vl={base_vl:.4f} | step1_lr={scheduler.get_last_lr()[0]:.2e} | train={len(train_items)}", flush=True)

    tr_ds = ExactMaskedDataset(train_items)
    model.train(); optimizer.zero_grad(set_to_none=True)
    micro_in = 0; running = 0.0; t0 = time.perf_counter(); st0 = time.perf_counter(); latest_w = None

    def _save(cur_step: int, cur_cursor: int) -> None:
        nonlocal best_vl, latest_w
        vl = eval_vl()
        val_hist.append({"step": cur_step, "val_loss": vl})
        if best_vl is None or (math.isfinite(vl) and vl < best_vl): best_vl = vl
        cd = out_dir / f"step_{cur_step}"; cd.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(cd); tok.save_pretrained(cd)
        ok_w, w_stats = verify_adapter_weights_updated(cd); latest_w = w_stats
        if not ok_w: raise RuntimeError(f"Saved V5 ckpt failed weight check: {w_stats}")
        elapsed_total = prior_elapsed + (time.perf_counter() - t0)
        save_full_checkpoint_state(
            cd, optimizer=optimizer, scheduler=scheduler,
            meta={"experiment_name": exp_name, "init_adapter": str(init_dir), "config_hash": cfg_hash, "dataset_hashes": ds_hashes, "val_loss": vl, "lora_r": int(lcfg["r"]), "lora_alpha": int(lcfg["lora_alpha"]), "learning_rate": float(tcfg["learning_rate"]), "turn_weights": turn_weights, "weight_check": w_stats},
            loss_history=loss_hist, val_history=val_hist, step=cur_step, sample_cursor=cur_cursor,
            perm_sha256=perm_sha, best_val_loss=best_vl, elapsed_seconds=elapsed_total,
        )
        ok_l, rep_l = verify_checkpoint_dir(cd, require_training_state=True)
        if not ok_l: raise RuntimeError(rep_l)
        b_info = None
        if backup_exp_dir:
            bdir = backup_exp_dir / f"step_{cur_step}"
            b_rep = backup_checkpoint_atomic(cd, bdir, require_training_state=True)
            b_info = {"path": str(bdir), "manifest_files_verified": b_rep["manifest_files_verified"]}
        saved_ckpts.append({"step": cur_step, "path": str(cd), "val_loss": vl, "lora_b_l2": w_stats["total_lora_b_l2"], "drive_backup": b_info})
        print(f"    >> SAVED V5 step_{cur_step} | vl={vl:.4f} | lora_b_l2={w_stats['total_lora_b_l2']} | seen={cur_cursor}", flush=True)
        _write_summary(out_dir, backup_exp_dir, {"experiment_name": exp_name, "config": cfg, "init_report": init_report, "config_hash": cfg_hash, "dataset_hashes": ds_hashes, "completed_steps": cur_step, "max_steps": max_steps, "train_seconds": round(elapsed_total, 2), "baseline_val_loss": base_vl, "best_val_loss": best_vl, "loss_history": loss_hist, "val_history": val_hist, "saved_checkpoints": saved_ckpts, "latest_weight_check": latest_w})

    while step < max_steps:
        b = tr_ds[perm[sample_cursor % len(perm)]]; sample_cursor += 1
        bt = {k: v.unsqueeze(0).to("cuda:0") for k, v in b.items() if k != "spans"}; bt["spans"] = b["spans"]
        with torch.amp.autocast("cuda", dtype=dtype):
            rl_t = compute_weighted_assistant_loss(model, bt, turn_weights=turn_weights)
            loss = rl_t / grad_accum
        rl = float(rl_t.item())
        if not math.isfinite(rl): raise RuntimeError(f"Non-finite loss={rl} at step {step}")
        loss.backward(); running += rl; micro_in += 1
        if micro_in == grad_accum:
            cur_lr = float(scheduler.get_last_lr()[0])
            gn = float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], float(tcfg["max_grad_norm"])).item())
            if not math.isfinite(gn): raise RuntimeError(f"Non-finite grad_norm={gn}")
            optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
            step += 1; avg_l = round(running / grad_accum, 4); running = 0.0; micro_in = 0
            dt = round(time.perf_counter() - st0, 2); st0 = time.perf_counter()
            loss_hist.append({"step": step, "lr": round(cur_lr, 8), "loss": avg_l, "grad_norm": round(gn, 3), "step_s": dt, "samples_seen": sample_cursor})
            print(f"  step {step}/{max_steps} | lr={cur_lr:.2e} | loss={avg_l:.4f} | gn={gn:.3f} | seen={sample_cursor} | {dt}s", flush=True)
            if step % save_every == 0 or step == max_steps:
                _save(step, sample_cursor)

    summary = {"experiment_name": exp_name, "config": cfg, "init_report": init_report, "config_hash": cfg_hash, "dataset_hashes": ds_hashes, "completed_steps": step, "max_steps": max_steps, "train_seconds": round(prior_elapsed + (time.perf_counter() - t0), 2), "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 1), "baseline_val_loss": base_vl, "best_val_loss": best_vl, "loss_history": loss_hist, "val_history": val_hist, "saved_checkpoints": saved_ckpts, "latest_weight_check": latest_w}
    _write_summary(out_dir, backup_exp_dir, summary)
    del model, base, optimizer; gc.collect(); torch.cuda.empty_cache()
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--init-adapter", default=None)
    p.add_argument("--backup-dir", default=None)
    a = p.parse_args()
    run_v5_training(Path(a.config), Path(__file__).resolve().parents[1], init_adapter_override=Path(a.init_adapter) if a.init_adapter else None, backup_root=Path(a.backup_dir) if a.backup_dir else None)
