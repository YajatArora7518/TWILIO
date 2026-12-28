"""In-place patch script for an already-connected Colab Tesla T4 runtime.

Run inside Colab (no pip reinstall, no runtime restart needed):
    !python apply_colab_patch.py
"""
from __future__ import annotations

import shutil
from pathlib import Path

PATCH_FILES = ("train_v8_corrective.py", "diag_gpu_step.py", "eval_v8_dev.py")


def main() -> None:
    src_dir = Path("patched_v8_v2")
    if not src_dir.exists():
        raise FileNotFoundError(
            "Place updated train_v8_corrective.py, diag_gpu_step.py, eval_v8_dev.py inside ./patched_v8_v2/ "
            "or unzip the updated SKYLINE_V8_CORRECTIVE_V2.zip directly over your working directory."
        )
    for name in PATCH_FILES:
        src = src_dir / name
        if not src.exists():
            raise FileNotFoundError(f"Missing {src}")
        shutil.copy2(src, Path(name))
        print(f"PATCHED IN-PLACE: {name}")
    print("DONE. Now re-run Cell 2 (full 1,385-row mask audit) and Cell 3 (isolated T4 FP16 diagnostic).")


if __name__ == "__main__":
    main()
