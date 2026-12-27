"""Phase 5 — CPU-only preflight validation of EXTERNAL_GPU_PILOT_PACKAGE_V2.zip."""
from __future__ import annotations

import ast
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ZIP_PATH = ROOT / "deliverables" / "PRE_TRAINING_READY" / "EXTERNAL_GPU_PILOT_PACKAGE_V2.zip"


def main() -> None:
    assert ZIP_PATH.exists(), f"Missing {ZIP_PATH}"
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        assert zf.testzip() is None, "CRC check failed"
        names = set(zf.namelist())
        forbidden = [n for n in names if ".env" in n.lower() or "blind_holdout" in n.lower() or "private" in n.lower()]
        assert not forbidden, f"Forbidden files found in ZIP: {forbidden}"

        # Verify manifest SHA-256 hashes
        manifest = json.loads(zf.read("SHA256_MANIFEST.json").decode("utf-8"))
        for rel, meta in manifest["subsets"].items():
            raw = zf.read(rel)
            sha = hashlib.sha256(raw).hexdigest()
            assert sha == meta["sha256"], f"SHA mismatch on {rel}"
            rows = [l for l in raw.decode("utf-8").splitlines() if l.strip()]
            assert len(rows) == meta["rows"], f"Row count mismatch on {rel}: {len(rows)} != {meta['rows']}"
            print(f"  VERIFIED {rel}: rows={len(rows)} sha256={sha[:12]}...")

        # Verify Python scripts parse cleanly (syntax/AST check)
        for py in ("train_kaggle.py", "evaluate_dev.py"):
            src = zf.read(py).decode("utf-8")
            ast.parse(src, filename=py)
            print(f"  AST OK: {py} ({len(src.splitlines())} lines)")

        # Verify Colab notebook JSON & cell code syntax
        nb = json.loads(zf.read("colab_v8_pilot.ipynb").decode("utf-8"))
        assert nb["nbformat"] == 4 and len(nb["cells"]) >= 4
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code":
                code = "".join(cell["source"])
                # Strip shell magics (!) for AST check
                py_only = "\n".join("" if l.lstrip().startswith("!") else l for l in code.splitlines())
                if py_only.strip():
                    ast.parse(py_only, filename=f"cell_{idx}")
        print(f"  NOTEBOOK OK: {len(nb['cells'])} cells parsed cleanly")

        # Verify subset membership inside clean full
        full_set = set(zf.read("datasets/v8_train_clean_full.jsonl").decode("utf-8").splitlines())
        for sub in ("datasets/v8_train_1000.jsonl", "datasets/v8_train_3000.jsonl", "datasets/v8_train_7500.jsonl"):
            sub_lines = {l for l in zf.read(sub).decode("utf-8").splitlines() if l.strip()}
            assert sub_lines.issubset(full_set), f"{sub} not a strict subset of clean_full!"
            print(f"  SUBSET OK: {sub} ({len(sub_lines)} rows ⊆ clean_full)")

    print(f"PREFLIGHT_PASS: {ZIP_PATH.name} ({ZIP_PATH.stat().st_size:,} bytes) | 0 forbidden files | all SHA-256 verified")


if __name__ == "__main__":
    main()
