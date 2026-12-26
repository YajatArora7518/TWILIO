"""Crash-safe checkpoint persistence, SHA-256 verification, RNG capture & adapter checks."""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            blk = fh.read(chunk_size)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def _fsync_file(path: Path) -> None:
    with path.open("rb+") as fh:
        fh.flush()
        os.fsync(fh.fileno())


def atomic_write_json(path: Path, obj: Any) -> None:
    """Write JSON atomically via temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    data = json.dumps(obj, indent=2, ensure_ascii=False)
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def sync_file_atomic(src: Path, dst: Path) -> dict[str, Any]:
    """Atomically copy a single file to backup location and verify SHA-256."""
    if not src.exists():
        raise FileNotFoundError(f"Source file missing: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, tmp)
    _fsync_file(tmp)
    src_hash = compute_sha256(src)
    tmp_hash = compute_sha256(tmp)
    if src_hash != tmp_hash:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"SHA-256 mismatch copying {src.name} -> {dst.name}")
    os.replace(tmp, dst)
    return {"file": dst.name, "bytes": dst.stat().st_size, "sha256": src_hash}


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "torch_cpu": torch.get_rng_state(),
    }
    try:
        import numpy as np
        state["numpy"] = np.random.get_state()
    except Exception:
        pass
    if torch.cuda.is_available():
        state["torch_cuda_all"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any] | None) -> None:
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "torch_cpu" in state:
        cpu_st = state["torch_cpu"]
        if not isinstance(cpu_st, torch.Tensor):
            cpu_st = torch.tensor(cpu_st, dtype=torch.uint8)
        torch.set_rng_state(cpu_st.to(dtype=torch.uint8, device="cpu"))
    if "numpy" in state:
        try:
            import numpy as np
            np.random.set_state(state["numpy"])
        except Exception:
            pass
    if torch.cuda.is_available() and "torch_cuda_all" in state:
        cuda_states = []
        for s in state["torch_cuda_all"]:
            t = s if isinstance(s, torch.Tensor) else torch.tensor(s, dtype=torch.uint8)
            cuda_states.append(t.to(dtype=torch.uint8, device="cpu"))
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_states)


def build_manifest(ckpt_dir: Path, meta: dict[str, Any] | None = None) -> dict[str, Any]:
    """Create SHA-256 manifest for every file inside ckpt_dir (excluding manifest itself)."""
    files: dict[str, dict[str, Any]] = {}
    for f in sorted(ckpt_dir.rglob("*")):
        if not f.is_file() or f.name in ("backup_manifest.json", "backup_manifest.json.tmp"):
            continue
        if f.name.endswith(".tmp"):
            continue
        rel = f.relative_to(ckpt_dir).as_posix()
        files[rel] = {"bytes": f.stat().st_size, "sha256": compute_sha256(f)}
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "file_count": len(files),
        "total_bytes": sum(v["bytes"] for v in files.values()),
        "meta": meta or {},
        "files": files,
    }
    atomic_write_json(ckpt_dir / "backup_manifest.json", manifest)
    return manifest


def verify_checkpoint_dir(ckpt_dir: Path, *, require_training_state: bool = True) -> tuple[bool, dict[str, Any]]:
    """Verify structural integrity + SHA-256 manifest of a saved checkpoint directory."""
    errors: list[str] = []
    if not ckpt_dir.exists() or not ckpt_dir.is_dir():
        return False, {"path": str(ckpt_dir), "ok": False, "errors": ["directory_missing"]}

    cfg_path = ckpt_dir / "adapter_config.json"
    if not cfg_path.exists():
        errors.append("missing_adapter_config.json")
    else:
        try:
            acfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if not isinstance(acfg, dict) or not acfg.get("r"):
                errors.append("invalid_adapter_config.json")
        except Exception as exc:
            errors.append(f"corrupt_adapter_config:{exc}")

    weights_sf = ckpt_dir / "adapter_model.safetensors"
    weights_bin = ckpt_dir / "adapter_model.bin"
    if not ((weights_sf.exists() and weights_sf.stat().st_size > 0) or (weights_bin.exists() and weights_bin.stat().st_size > 0)):
        errors.append("missing_or_empty_adapter_weights")

    if require_training_state:
        ts = ckpt_dir / "training_state.pt"
        tm = ckpt_dir / "trainer_meta.json"
        if not ts.exists() or ts.stat().st_size == 0:
            errors.append("missing_or_empty_training_state.pt")
        if not tm.exists():
            errors.append("missing_trainer_meta.json")
        else:
            try:
                json.loads(tm.read_text(encoding="utf-8"))
            except Exception as exc:
                errors.append(f"corrupt_trainer_meta:{exc}")

    mf_path = ckpt_dir / "backup_manifest.json"
    checked = 0
    if mf_path.exists():
        try:
            mf = json.loads(mf_path.read_text(encoding="utf-8"))
            for rel, spec in mf.get("files", {}).items():
                fp = ckpt_dir / rel
                if not fp.exists():
                    errors.append(f"manifest_missing:{rel}")
                    continue
                if fp.stat().st_size != int(spec["bytes"]):
                    errors.append(f"manifest_size_mismatch:{rel}")
                    continue
                if compute_sha256(fp) != spec["sha256"]:
                    errors.append(f"manifest_sha256_mismatch:{rel}")
                    continue
                checked += 1
        except Exception as exc:
            errors.append(f"corrupt_manifest:{exc}")
    else:
        errors.append("missing_backup_manifest.json")

    return len(errors) == 0, {
        "path": str(ckpt_dir),
        "ok": len(errors) == 0,
        "manifest_files_verified": checked,
        "errors": errors,
    }


def backup_checkpoint_atomic(local_ckpt: Path, backup_ckpt: Path, *, require_training_state: bool = True) -> dict[str, Any]:
    """Copy checkpoint directory to Google Drive atomically and verify SHA-256 on Drive."""
    ok_src, rep_src = verify_checkpoint_dir(local_ckpt, require_training_state=require_training_state)
    if not ok_src:
        raise RuntimeError(f"Refusing to back up invalid local checkpoint {local_ckpt}: {rep_src['errors']}")

    backup_ckpt.parent.mkdir(parents=True, exist_ok=True)
    staging = backup_ckpt.parent / f".{backup_ckpt.name}.staging_{int(time.time())}"
    prev = backup_ckpt.parent / f".{backup_ckpt.name}.prev"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)

    try:
        for f in sorted(local_ckpt.rglob("*")):
            if not f.is_file() or f.name.endswith(".tmp"):
                continue
            rel = f.relative_to(local_ckpt)
            dest = staging / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dest)
            _fsync_file(dest)

        ok_stg, rep_stg = verify_checkpoint_dir(staging, require_training_state=require_training_state)
        if not ok_stg:
            raise RuntimeError(f"Backup staging verification failed: {rep_stg['errors']}")

        if prev.exists():
            shutil.rmtree(prev)
        if backup_ckpt.exists():
            os.replace(backup_ckpt, prev)
        os.replace(staging, backup_ckpt)
        if prev.exists():
            shutil.rmtree(prev, ignore_errors=True)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        # Restore previous good backup if swap failed mid-way
        if not backup_ckpt.exists() and prev.exists():
            os.replace(prev, backup_ckpt)
        raise

    ok_dst, rep_dst = verify_checkpoint_dir(backup_ckpt, require_training_state=require_training_state)
    if not ok_dst:
        raise RuntimeError(f"Post-swap backup verification failed on {backup_ckpt}: {rep_dst['errors']}")
    return rep_dst


def find_latest_valid_checkpoint(
    exp_name: str,
    search_roots: list[Path],
    *,
    require_training_state: bool = True,
) -> dict[str, Any] | None:
    """Return the highest-step SHA-256-verified checkpoint across local & Drive roots."""
    candidates: list[tuple[int, int, Path, dict[str, Any]]] = []
    for root_idx, root in enumerate(search_roots):
        if root is None:
            continue
        exp_dir = Path(root) / exp_name
        if not exp_dir.exists():
            continue
        for sd in exp_dir.glob("step_*"):
            if not sd.is_dir() or sd.name.startswith("."):
                continue
            try:
                step_num = int(sd.name.split("_", 1)[1])
            except Exception:
                continue
            ok, rep = verify_checkpoint_dir(sd, require_training_state=require_training_state)
            if ok:
                # Prefer local root on tie (root_idx=0) for faster I/O
                candidates.append((step_num, -root_idx, sd, rep))
    if not candidates:
        return None
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    step_num, _, path, rep = candidates[0]
    meta = {}
    tm = path / "trainer_meta.json"
    if tm.exists():
        meta = json.loads(tm.read_text(encoding="utf-8"))
    return {"step": step_num, "path": str(path), "verify": rep, "meta": meta}


def verify_adapter_weights_updated(adapter_dir: Path | str, *, tol: float = 1e-9) -> tuple[bool, dict[str, Any]]:
    """Inspect saved LoRA adapter weights on CPU to confirm finite, non-zero updates."""
    d = Path(adapter_dir)
    errors: list[str] = []
    if not d.exists():
        return False, {"ok": False, "path": str(d), "errors": ["adapter_dir_missing"]}

    cfg_path = d / "adapter_config.json"
    if not cfg_path.exists():
        return False, {"ok": False, "path": str(d), "errors": ["missing_adapter_config.json"]}
    acfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    sf = d / "adapter_model.safetensors"
    bn = d / "adapter_model.bin"
    if sf.exists():
        from safetensors.torch import load_file
        tensors = load_file(str(sf), device="cpu")
    elif bn.exists():
        tensors = torch.load(str(bn), map_location="cpu", weights_only=True)
    else:
        return False, {"ok": False, "path": str(d), "errors": ["missing_adapter_weights"]}

    a_norms: list[float] = []
    b_norms: list[float] = []
    nonfinite: list[str] = []
    for name, t in tensors.items():
        tf = t.detach().float()
        if not torch.isfinite(tf).all():
            nonfinite.append(name)
            continue
        nrm = float(tf.norm().item())
        if "lora_A" in name:
            a_norms.append(nrm)
        elif "lora_B" in name:
            b_norms.append(nrm)

    if nonfinite:
        errors.append(f"nonfinite_tensors:{len(nonfinite)}")
    if not b_norms or not a_norms:
        errors.append("missing_lora_A_or_B_tensors")
    nonzero_b = sum(1 for x in b_norms if x > tol)
    if b_norms and nonzero_b == 0:
        errors.append("all_lora_B_tensors_are_zero_no_training_update")

    total_b = sum(x * x for x in b_norms) ** 0.5
    stats = {
        "ok": len(errors) == 0,
        "path": str(d),
        "r": acfg.get("r"),
        "lora_alpha": acfg.get("lora_alpha"),
        "tensor_count": len(tensors),
        "lora_a_count": len(a_norms),
        "lora_b_count": len(b_norms),
        "nonzero_lora_b": nonzero_b,
        "total_lora_b_l2": round(total_b, 6),
        "max_lora_b_l2": round(max(b_norms) if b_norms else 0.0, 6),
        "max_lora_a_l2": round(max(a_norms) if a_norms else 0.0, 6),
        "nonfinite_count": len(nonfinite),
        "errors": errors,
    }
    return len(errors) == 0, stats


def verify_loaded_peft_model(model: Any, *, tol: float = 1e-9) -> tuple[bool, dict[str, Any]]:
    """Verify an in-memory loaded PeftModel actually contains non-zero finite LoRA_B weights."""
    b_norms: list[float] = []
    nonfinite: list[str] = []
    for name, param in model.named_parameters():
        if "lora_B" not in name:
            continue
        tf = param.detach().float()
        if not torch.isfinite(tf).all():
            nonfinite.append(name)
            continue
        b_norms.append(float(tf.norm().item()))
    nonzero_b = sum(1 for x in b_norms if x > tol)
    errors = []
    if nonfinite:
        errors.append(f"nonfinite_lora_B:{len(nonfinite)}")
    if not b_norms:
        errors.append("no_lora_B_params_found")
    elif nonzero_b == 0:
        errors.append("loaded_lora_B_all_zero")
    total_b = sum(x * x for x in b_norms) ** 0.5
    return len(errors) == 0, {
        "ok": len(errors) == 0,
        "lora_b_params": len(b_norms),
        "nonzero_lora_b": nonzero_b,
        "total_lora_b_l2": round(total_b, 6),
        "max_lora_b_l2": round(max(b_norms) if b_norms else 0.0, 6),
        "errors": errors,
    }


def save_full_checkpoint_state(
    ckpt_dir: Path,
    *,
    optimizer: Any,
    scheduler: Any,
    meta: dict[str, Any],
    loss_history: list[dict[str, Any]],
    val_history: list[dict[str, Any]],
    step: int,
    sample_cursor: int,
    perm_sha256: str,
    best_val_loss: float | None,
    elapsed_seconds: float,
) -> dict[str, Any]:
    """Persist optimizer, scheduler, RNG, cursor, metadata & SHA-256 manifest atomically."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    state_payload = {
        "step": step,
        "sample_cursor": sample_cursor,
        "perm_sha256": perm_sha256,
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "rng_state": capture_rng_state(),
        "loss_history": loss_history,
        "val_history": val_history,
        "best_val_loss": best_val_loss,
        "elapsed_seconds": elapsed_seconds,
    }
    ts_tmp = ckpt_dir / "training_state.pt.tmp"
    torch.save(state_payload, ts_tmp)
    _fsync_file(ts_tmp)
    os.replace(ts_tmp, ckpt_dir / "training_state.pt")

    full_meta = {
        **meta,
        "step": step,
        "sample_cursor": sample_cursor,
        "perm_sha256": perm_sha256,
        "best_val_loss": best_val_loss,
        "elapsed_seconds": round(elapsed_seconds, 2),
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_write_json(ckpt_dir / "trainer_meta.json", full_meta)
    manifest = build_manifest(ckpt_dir, meta={"step": step, "experiment": meta.get("experiment_name")})
    return {"meta": full_meta, "manifest_files": manifest["file_count"], "manifest_bytes": manifest["total_bytes"]}


def load_full_checkpoint_state(ckpt_dir: Path, *, map_location: str = "cpu") -> dict[str, Any]:
    """Load and validate saved optimizer/scheduler/RNG/cursor state."""
    ok, rep = verify_checkpoint_dir(ckpt_dir, require_training_state=True)
    if not ok:
        raise RuntimeError(f"Cannot resume from invalid checkpoint {ckpt_dir}: {rep['errors']}")
    # weights_only=False required for Python/NumPy RNG tuples and optimizer dicts
    return torch.load(ckpt_dir / "training_state.pt", map_location=map_location, weights_only=False)
