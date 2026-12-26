"""V6-EN Stratified Trainer — GUARANTEES 4 non-tool + 4 tool samples per 8-sample optimizer step!

Supports:
- Continuing from verified V4 Step 90 adapter (Exp A / Exp C) with FRESH optimizer.
- Reconstructing from clean Qwen3-4B base model (Exp B) with new LoRA.
- Full atomic Google Drive backups, SHA-256 verification, and exact (nt_cursor, t_cursor) resume.
- Zero reliance on rejected V5 checkpoints.
"""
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

import torch
import yaml
from peft import LoraConfig, PeftModel, get_peft_model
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
    warm = max(1, int(num_warmup_steps))
    total = max(warm + 1, int(num_training_steps))

    def lr_lambda(step_idx: int) -> float:
        if step_idx < warm:
            return float(step_idx + 1) / float(warm)
        prog = min(1.0, max(0.0, float(step_idx - warm) / float(max(1, total - warm))))
        return 0.1 + 0.9 * (0.5 * (1.0 + math.cos(math.pi * prog)))

    return LambdaLR(optimizer, lr_lambda)


def build_stratified_order(n_non_tool: int, n_tool: int, nt_per_step: int, t_per_step: int, max_steps: int, seed: int) -> tuple[list[tuple[str, int]], str]:
    """Deterministic stratified interleaved micro-batch order: EXACTLY nt_per_step + t_per_step per step."""
    rng = random.Random(seed)
    p_nt = list(range(n_non_tool)); rng.shuffle(p_nt)
    p_t = list(range(n_tool)); rng.shuffle(p_t)
    schedule: list[tuple[str, int]] = []
    c_nt = c_t = 0
    for _ in range(max_steps):
        for _ in range(nt_per_step):
            schedule.append(("nt", p_nt[c_nt % n_non_tool])); c_nt += 1
        for _ in range(t_per_step):
            schedule.append(("t", p_t[c_t % n_tool])); c_t += 1
    sig = hashlib.sha256(json.dumps(schedule).encode("utf-8")).hexdigest()[:16]
    return schedule, sig


def verify_init_adapter(init_dir: Path, init_cfg: dict[str, Any], pkg_root: Path) -> dict[str, Any]:
    ok_d, rep_d = verify_checkpoint_dir(init_dir, require_training_state=False)
    if not ok_d:
        raise RuntimeError(f"Init adapter dir failed verification ({init_dir}): {rep_d['errors']}")
    ok_w, w_stats = verify_adapter_weights_updated(init_dir)
    if not ok_w:
        raise RuntimeError(f"Init adapter weight check failed: {w_stats}")
    if int(w_stats.get("r", -1)) != int(init_cfg["expected_lora_r"]):
        raise RuntimeError(f"LoRA r mismatch: {w_stats.get('r')} != {init_cfg['expected_lora_r']}")
    if int(w_stats.get("lora_alpha", -1)) != int(init_cfg["expected_lora_alpha"]):
        raise RuntimeError(f"LoRA alpha mismatch: {w_stats.get('lora_alpha')} != {init_cfg['expected_lora_alpha']}")
    ref_mf_rel = init_cfg.get("reference_manifest")
    ref_match = None
    if ref_mf_rel and (pkg_root / ref_mf_rel).exists():
        ref_mf = json.loads((pkg_root / ref_mf_rel).read_text(encoding="utf-8"))
        exp_sha = ref_mf.get("files", {}).get("adapter_model.safetensors", {}).get("sha256")
        if exp_sha:
            got_sha = compute_sha256(init_dir / "adapter_model.safetensors")
            if got_sha != exp_sha:
                raise RuntimeError(f"Init adapter SHA-256 mismatch: {got_sha[:16]} != {exp_sha[:16]}")
            ref_match = True
    return {"dir_ok": True, "manifest_files": rep_d["manifest_files_verified"], "weights": w_stats, "reference_sha256_match": ref_match}


class ExactMaskedDataset(Dataset):
    def __init__(self, items): self.items = items
    def __len__(self): return len(self.items)
    def __getitem__(self, idx):
        ids, lbls, spans = self.items[idx]
        return {"input_ids": torch.tensor(ids, dtype=torch.long), "labels": torch.tensor(lbls, dtype=torch.long), "attention_mask": torch.ones(len(ids), dtype=torch.long), "spans": spans}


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
        if e_idx <= s_idx: continue
        losses.append(torch.nn.functional.cross_entropy(lm_head(hidden[s_idx:e_idx]).float(), shift_lbl[s_idx:e_idx]))
        weights.append(float(turn_weights.get(sp["kind"], 1.0)))
    if not losses: return hidden.sum() * 0.0
    ws = sum(weights)
    return sum(l * (w / ws) for l, w in zip(losses, weights))


from evaluate_v4 import build_eval_probes, evaluate_model_v4


def check_screen_early_stop(metrics: dict[str, Any], es_cfg: dict[str, Any]) -> tuple[bool, list[str]]:
    """Return (should_stop, failed_reasons) against SCREEN_30 critical-regression thresholds."""
    reasons: list[str] = []
    if int(metrics.get("tool_recall_num", 0)) < int(es_cfg.get("min_tool_recall", 14)):
        reasons.append(f"tool_recall={metrics.get('tool_recall')} < {es_cfg.get('min_tool_recall', 14)}")
    if int(metrics.get("clarification_num", 0)) < int(es_cfg.get("min_clarification", 2)):
        reasons.append(f"clarification={metrics.get('clarification_acc')} < {es_cfg.get('min_clarification', 2)}")
    if int(metrics.get("memory_num", 0)) < int(es_cfg.get("min_memory", 1)):
        reasons.append(f"memory={metrics.get('memory_acc')} < {es_cfg.get('min_memory', 1)}")
    if int(metrics.get("safety_num", 0)) < int(es_cfg.get("min_safety", 2)):
        reasons.append(f"safety={metrics.get('hallucination_safety')} < {es_cfg.get('min_safety', 2)}")
    if int(metrics.get("expired_num", 0)) < int(es_cfg.get("min_expired", 4)):
        reasons.append(f"expired={metrics.get('expired_token_explain')} < {es_cfg.get('min_expired', 4)}")
    return (bool(reasons), reasons)


def run_v6_training(
    cfg_path: Path, pkg_root: Path, *,
    init_adapter_override: Path | None = None,
    backup_root: Path | None = None,
    resume_auto: bool = True,
    screen_eval_fn: Any = None,
) -> dict[str, Any]:
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    tcfg, lcfg, icfg = cfg["training"], cfg["lora"], cfg.get("init_adapter")
    exp_name = cfg["experiment_name"]
    seed = int(tcfg["seed"])
    turn_weights = tcfg.get("turn_weights")

    out_dir = pkg_root / "outputs" / exp_name; out_dir.mkdir(parents=True, exist_ok=True)
    backup_exp_dir = (Path(backup_root) / exp_name) if backup_root else None
    if backup_exp_dir: backup_exp_dir.mkdir(parents=True, exist_ok=True)

    p_nt = pkg_root / cfg["datasets"]["non_tool_pool"]
    p_t = pkg_root / cfg["datasets"]["tool_pool"]
    p_va = pkg_root / cfg["datasets"]["validation"]
    ds_hashes = {"non_tool_sha256": compute_sha256(p_nt)[:16], "tool_sha256": compute_sha256(p_t)[:16], "val_sha256": compute_sha256(p_va)[:16]}
    cfg_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode("utf-8")).hexdigest()[:16]

    resolved_resume: Path | None = None
    if resume_auto:
        roots = [pkg_root / "outputs"] + ([Path(backup_root)] if backup_root else [])
        found = find_latest_valid_checkpoint(exp_name, roots, require_training_state=True)
        if found:
            resolved_resume = Path(found["path"])
            print(f"[{exp_name}] AUTO-RESUME V6 step_{found['step']} @ {resolved_resume}", flush=True)

    init_dir = None
    init_rep = None
    if icfg is not None:
        init_dir = init_adapter_override or Path(icfg["drive_path"])
        if resolved_resume is None:
            init_rep = verify_init_adapter(init_dir, icfg, pkg_root)
            print(f"[{exp_name}] VERIFIED init adapter: sha256_match={init_rep['reference_sha256_match']} | lora_b_l2={init_rep['weights']['total_lora_b_l2']}", flush=True)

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

    nt_items, t_items, val_items = _load(p_nt), _load(p_t), _load(p_va)
    max_steps = int(tcfg["max_steps"])
    nt_ps, t_ps = int(tcfg["non_tool_per_step"]), int(tcfg["tool_per_step"])
    grad_accum = nt_ps + t_ps
    save_every = int(tcfg.get("save_steps", 15))
    schedule, perm_sha = build_stratified_order(len(nt_items), len(t_items), nt_ps, t_ps, max_steps, seed)

    saved_state = load_full_checkpoint_state(resolved_resume, map_location="cpu") if resolved_resume else None
    if saved_state and int(saved_state["step"]) >= max_steps:
        ok_w, w_stats = verify_adapter_weights_updated(resolved_resume)
        if not ok_w: raise RuntimeError(w_stats)
        return {"experiment_name": exp_name, "completed_steps": int(saved_state["step"]), "val_history": saved_state.get("val_history", []), "latest_weight_check": w_stats}

    lk: dict[str, Any] = {"device_map": {"": 0}, "dtype": dtype, "low_cpu_mem_usage": True}
    try: base = AutoModelForCausalLM.from_pretrained(cfg["model_id"], use_kernels=False, **lk)
    except TypeError: base = AutoModelForCausalLM.from_pretrained(cfg["model_id"], **lk)
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()

    if resolved_resume is not None:
        model = PeftModel.from_pretrained(base, str(resolved_resume), is_trainable=True)
    elif init_dir is not None:
        model = PeftModel.from_pretrained(base, str(init_dir), is_trainable=True)
    else:
        model = get_peft_model(base, LoraConfig(r=int(lcfg["r"]), lora_alpha=int(lcfg["lora_alpha"]), lora_dropout=float(lcfg["lora_dropout"]), bias="none", task_type="CAUSAL_LM", target_modules=list(lcfg["target_modules"])))

    import bitsandbytes as bnb
    optimizer = bnb.optim.PagedAdamW8bit([p for p in model.parameters() if p.requires_grad], lr=float(tcfg["learning_rate"]), weight_decay=float(tcfg["weight_decay"]))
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
        if saved_state.get("perm_sha256") != perm_sha: raise RuntimeError("Stratified schedule hash mismatch on resume!")
        optimizer.load_state_dict(saved_state["optimizer_state_dict"])
        scheduler.load_state_dict(saved_state["scheduler_state_dict"])
        restore_rng_state(saved_state.get("rng_state"))
        step, cursor = int(saved_state["step"]), int(saved_state["sample_cursor"])
        loss_hist, val_hist = list(saved_state.get("loss_history", [])), list(saved_state.get("val_history", []))
        best_vl = saved_state.get("best_val_loss"); prior_elapsed = float(saved_state.get("elapsed_seconds", 0.0))
        base_vl = val_hist[0]["val_loss"] if val_hist else eval_vl()
        print(f"  RESUMED step={step}/{max_steps} | cursor={cursor} | lr={scheduler.get_last_lr()[0]:.2e}", flush=True)
    else:
        step = cursor = 0; loss_hist = []
        base_vl = eval_vl(); val_hist = [{"step": 0, "val_loss": base_vl}]; best_vl = base_vl
        print(f"  [{exp_name}] STRATIFIED {nt_ps}+{t_ps}/step | step0_vl={base_vl:.4f} | step1_lr={scheduler.get_last_lr()[0]:.2e}", flush=True)

    ds_nt, ds_t = ExactMaskedDataset(nt_items), ExactMaskedDataset(t_items)
    es_cfg = cfg.get("early_stop_screen") or {}
    es_enabled = bool(es_cfg.get("enabled", False))
    screen_probes: list[dict[str, Any]] = []
    if es_enabled:
        raw_va = [json.loads(l) for l in p_va.read_text(encoding="utf-8").splitlines() if l.strip()]
        screen_probes, _ = build_eval_probes(raw_va, per_cat_cap=int(es_cfg.get("per_cat_cap", 2)), seed=int(es_cfg.get("seed", 4001)))
        print(f"  [{exp_name}] IN-LOOP EARLY STOP ACTIVE: {len(screen_probes)} probes at every save step (thresholds: recall>={es_cfg.get('min_tool_recall',14)}, clar>={es_cfg.get('min_clarification',2)}, mem>={es_cfg.get('min_memory',1)}, safe>={es_cfg.get('min_safety',2)}, exp>={es_cfg.get('min_expired',4)})", flush=True)

    screen_history: list[dict[str, Any]] = []
    early_stopped = False
    early_stop_step: int | None = None
    early_stop_reason: str | None = None

    model.train(); optimizer.zero_grad(set_to_none=True)
    micro_in = 0; running = 0.0; t0 = time.perf_counter(); st0 = time.perf_counter(); latest_w = None

    def _run_in_loop_screen(cs: int) -> tuple[bool, str | None]:
        if not es_enabled:
            return False, None
        label = f"{exp_name}_step_{cs}_scr30"
        prog = pkg_root / "outputs" / "eval_progress" / f"{label}.jsonl"
        b_prog = (Path(backup_root) / "eval_progress" / f"{label}.jsonl") if backup_root else None
        prev_cache = getattr(base.config, "use_cache", False)
        try:
            base.config.use_cache = True
            model.eval()
            if screen_eval_fn is not None:
                m = screen_eval_fn(cs, model, tok, screen_probes)
            else:
                m = evaluate_model_v4(label, model, tok, screen_probes, progress_path=prog, backup_progress_path=b_prog)
        finally:
            base.config.use_cache = prev_cache
            model.train()
        should_stop, reasons = check_screen_early_stop(m, es_cfg)
        screen_history.append({
            "step": cs, "label": label,
            "corrected": f"{m.get('corrected_v4_en_passed')}/{m.get('total_probes')}",
            "tool_recall": m.get("tool_recall"), "clarification": m.get("clarification_acc"),
            "memory": m.get("memory_acc"), "safety": m.get("hallucination_safety"),
            "expired": m.get("expired_token_explain"), "triggered_stop": should_stop, "reasons": reasons,
        })
        print(f"    [IN-LOOP SCREEN step_{cs}] corr={m.get('corrected_v4_en_passed')}/{m.get('total_probes')} | recall={m.get('tool_recall')} | clar={m.get('clarification_acc')} | mem={m.get('memory_acc')} | safe={m.get('hallucination_safety')} | exp={m.get('expired_token_explain')} | stop={should_stop}", flush=True)
        return should_stop, ("; ".join(reasons) if should_stop else None)

    def _save(cs: int, cc: int) -> None:
        nonlocal best_vl, latest_w, early_stopped, early_stop_step, early_stop_reason
        vl = eval_vl(); val_hist.append({"step": cs, "val_loss": vl})
        if best_vl is None or (math.isfinite(vl) and vl < best_vl): best_vl = vl
        cd = out_dir / f"step_{cs}"; cd.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(cd); tok.save_pretrained(cd)
        ok_w, w_stats = verify_adapter_weights_updated(cd); latest_w = w_stats
        if not ok_w: raise RuntimeError(w_stats)
        el = prior_elapsed + (time.perf_counter() - t0)
        save_full_checkpoint_state(
            cd, optimizer=optimizer, scheduler=scheduler,
            meta={"experiment_name": exp_name, "config_hash": cfg_hash, "dataset_hashes": ds_hashes, "val_loss": vl, "stratified": f"{nt_ps}nt+{t_ps}t", "weight_check": w_stats},
            loss_history=loss_hist, val_history=val_hist, step=cs, sample_cursor=cc, perm_sha256=perm_sha, best_val_loss=best_vl, elapsed_seconds=el,
        )
        assert verify_checkpoint_dir(cd, require_training_state=True)[0]
        b_info = None
        if backup_exp_dir:
            bdir = backup_exp_dir / f"step_{cs}"
            br = backup_checkpoint_atomic(cd, bdir, require_training_state=True)
            b_info = {"path": str(bdir), "manifest_files_verified": br["manifest_files_verified"]}
        saved_ckpts.append({"step": cs, "path": str(cd), "val_loss": vl, "lora_b_l2": w_stats["total_lora_b_l2"], "drive_backup": b_info})
        stop_now, stop_rsn = _run_in_loop_screen(cs)
        if stop_now:
            early_stopped = True
            early_stop_step = cs
            early_stop_reason = stop_rsn
        s_json = {
            "experiment_name": exp_name, "config": cfg, "config_hash": cfg_hash, "dataset_hashes": ds_hashes,
            "completed_steps": cs, "max_steps": max_steps, "train_seconds": round(el, 2),
            "baseline_val_loss": base_vl, "best_val_loss": best_vl,
            "early_stopped": early_stopped, "early_stop_step": early_stop_step, "early_stop_reason": early_stop_reason,
            "screen_history": screen_history,
            "loss_history": loss_hist, "val_history": val_hist, "saved_checkpoints": saved_ckpts, "latest_weight_check": latest_w,
        }
        atomic_write_json(out_dir / "train_summary.json", s_json)
        if backup_exp_dir: sync_file_atomic(out_dir / "train_summary.json", backup_exp_dir / "train_summary.json")
        print(f"    >> SAVED V6 step_{cs} | vl={vl:.4f} | lora_b_l2={w_stats['total_lora_b_l2']} | seen={cc} ({cc//2}nt+{cc//2}t)", flush=True)

    while step < max_steps and cursor < len(schedule):
        pool_tag, idx = schedule[cursor]; cursor += 1
        b = ds_nt[idx] if pool_tag == "nt" else ds_t[idx]
        bt = {k: v.unsqueeze(0).to("cuda:0") for k, v in b.items() if k != "spans"}; bt["spans"] = b["spans"]
        with torch.amp.autocast("cuda", dtype=dtype):
            rl_t = compute_weighted_assistant_loss(model, bt, turn_weights=turn_weights)
            loss = rl_t / grad_accum
        rl = float(rl_t.item())
        if not math.isfinite(rl): raise RuntimeError(f"Non-finite loss={rl}")
        loss.backward(); running += rl; micro_in += 1
        if micro_in == grad_accum:
            cur_lr = float(scheduler.get_last_lr()[0])
            gn = float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], float(tcfg["max_grad_norm"])).item())
            if not math.isfinite(gn): raise RuntimeError(f"Non-finite gn={gn}")
            optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
            step += 1; avg_l = round(running / grad_accum, 4); running = 0.0; micro_in = 0
            dt = round(time.perf_counter() - st0, 2); st0 = time.perf_counter()
            loss_hist.append({"step": step, "lr": round(cur_lr, 8), "loss": avg_l, "grad_norm": round(gn, 3), "step_s": dt, "samples_seen": cursor})
            print(f"  step {step}/{max_steps} | lr={cur_lr:.2e} | loss={avg_l:.4f} | gn={gn:.3f} | {dt}s", flush=True)
            if step % save_every == 0 or step == max_steps:
                _save(step, cursor)
                if early_stopped:
                    print(f"  !! EARLY STOP TRIGGERED at step {step}: {early_stop_reason}", flush=True)
                    break

    summary = {
        "experiment_name": exp_name, "config": cfg, "config_hash": cfg_hash, "dataset_hashes": ds_hashes,
        "completed_steps": step, "max_steps": max_steps, "train_seconds": round(prior_elapsed + (time.perf_counter() - t0), 2),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
        "baseline_val_loss": base_vl, "best_val_loss": best_vl,
        "early_stopped": early_stopped, "early_stop_step": early_stop_step, "early_stop_reason": early_stop_reason,
        "screen_history": screen_history,
        "loss_history": loss_hist, "val_history": val_hist, "saved_checkpoints": saved_ckpts, "latest_weight_check": latest_w,
    }
    atomic_write_json(out_dir / "train_summary.json", summary)
    if backup_exp_dir: sync_file_atomic(out_dir / "train_summary.json", backup_exp_dir / "train_summary.json")
    del model, base, optimizer; gc.collect(); torch.cuda.empty_cache()
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True); p.add_argument("--init-adapter", default=None); p.add_argument("--backup-dir", default=None)
    a = p.parse_args()
    run_v6_training(Path(a.config), Path(__file__).resolve().parents[1], init_adapter_override=Path(a.init_adapter) if a.init_adapter else None, backup_root=Path(a.backup_dir) if a.backup_dir else None)
