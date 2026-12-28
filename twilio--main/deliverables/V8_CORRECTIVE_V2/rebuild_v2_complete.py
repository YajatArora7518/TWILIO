"""Rebuild zero-placeholder 7-cell colab_v8_v2_pilot.ipynb + SKYLINE_V8_CORRECTIVE_V2.zip."""
from __future__ import annotations

import ast
import hashlib
import json
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ZIP_PATH = HERE / "SKYLINE_V8_CORRECTIVE_V2.zip"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def build_notebook() -> dict:
    cells = [
        # Cell 1 — Environment, CUDA, SHA-256
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
            "import hashlib, json, platform, subprocess, sys\n",
            "from pathlib import Path\n",
            "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements.txt'], check=True)\n",
            "import torch, transformers, peft, bitsandbytes, accelerate\n",
            "assert torch.cuda.is_available(), 'STOP: External CUDA GPU required (do NOT run on laptop GPU).'\n",
            "print(f'Python={platform.python_version()} GPU={torch.cuda.get_device_name(0)} NativeBF16={torch.cuda.is_bf16_supported(including_emulation=False)}')\n",
            "print(f'torch={torch.__version__} transformers={transformers.__version__} peft={peft.__version__} bnb={bitsandbytes.__version__} accelerate={accelerate.__version__}')\n",
            "man = json.loads(Path('SHA256_MANIFEST.json').read_text(encoding='utf-8'))\n",
            "for rel, exp in man['files'].items():\n",
            "    got = hashlib.sha256(Path(rel).read_bytes()).hexdigest()\n",
            "    assert got == exp, f'SHA mismatch on {rel}: {got} != {exp}'\n",
            "    print(f'SHA256 OK: {rel} ({got[:12]}...)')\n",
        ]},
        # Cell 2 — Full 1,385-row Loss-Mask Audit
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
            "import json\n",
            "from pathlib import Path\n",
            "from transformers import AutoTokenizer\n",
            "from train_v8_corrective import tokenize_assistant_only\n",
            "cfg = json.loads(Path('pilot_config_r8.json').read_text(encoding='utf-8'))\n",
            "tok = AutoTokenizer.from_pretrained(cfg['base_model'])\n",
            "if tok.pad_token is None:\n",
            "    tok.pad_token = tok.eos_token\n",
            "rows = [json.loads(l) for l in Path('datasets/v8_corrective_v2_train.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]\n",
            "zero_sup = truncated = missing_eos = tc_checked = 0\n",
            "for i, r in enumerate(rows):\n",
            "    item = tokenize_assistant_only(r, tok, cfg['max_seq_length'])\n",
            "    sup = [t for t in item['labels'] if t != -100]\n",
            "    if not sup:\n",
            "        zero_sup += 1\n",
            "    if len(item['input_ids']) >= cfg['max_seq_length']:\n",
            "        truncated += 1\n",
            "    if tok.eos_token_id is not None and tok.eos_token_id not in sup:\n",
            "        missing_eos += 1\n",
            "    if any(m.get('tool_calls') for m in r['messages']):\n",
            "        tc_checked += 1\n",
            "        dec = tok.decode(sup)\n",
            "        assert any(k in dec for k in ('<tool_call>', 'search_live_flights', 'get_booking_options', 'select_return_flights')), f'STOP: Row {i} tool-call target not supervised! dec={dec[:120]!r}'\n",
            "print(f'FULL_AUDIT ({len(rows)} rows): zero_sup={zero_sup} truncated={truncated} missing_eos={missing_eos} tc_rows={tc_checked}')\n",
            "assert zero_sup == 0, 'STOP: Found rows with zero supervised tokens!'\n",
            "rep_tc = next(r for r in rows if any(m.get('tool_calls') for m in r['messages']))\n",
            "rep_item = tokenize_assistant_only(rep_tc, tok, cfg['max_seq_length'])\n",
            "print('SAMPLE_TC_DECODED_SUP:', repr(tok.decode([t for t in rep_item['labels'] if t != -100][:160])))\n",
        ]},
        # Cell 3 — Isolated Subprocess 1-Step Forward/Backward + Restore Diagnostic
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
            "import json, subprocess, sys\n",
            "from pathlib import Path\n",
            "subprocess.run([sys.executable, 'diag_gpu_step.py'], check=True)\n",
            "diag = json.loads(Path('gpu_diagnostic_result.json').read_text(encoding='utf-8'))\n",
            "assert diag.get('status') == 'PASS' and diag.get('disposable_adapter_deleted') is True\n",
            "print('ISOLATED_DIAG_VERIFIED:', json.dumps(diag, indent=2))\n",
        ]},
        # Cell 4 — Real Executable Baseline Evaluation (154 dev rows)
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
            "import json, subprocess, sys\n",
            "from pathlib import Path\n",
            "cfg = json.loads(Path('pilot_config_r8.json').read_text(encoding='utf-8'))\n",
            "subprocess.run([\n",
            "    sys.executable, 'eval_v8_dev.py',\n",
            "    '--base_model', cfg['base_model'],\n",
            "    '--dev_file', 'datasets/v8_corrective_v2_dev.jsonl',\n",
            "    '--output', 'baseline_dev_results.json',\n",
            "    '--label', 'base_untrained',\n",
            "], check=True)\n",
            "base_res = json.loads(Path('baseline_dev_results.json').read_text(encoding='utf-8'))\n",
            "print('BASELINE_SUMMARY:', json.dumps(base_res['summary'], indent=2))\n",
        ]},
        # Cell 5 — Prerequisite-Enforced Controlled Rank-8 50-Step Pilot
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
            "import json, subprocess, sys\n",
            "from pathlib import Path\n",
            "RUN_PILOT = False  # Explicit opt-in required after verifying Cells 1-4\n",
            "cfg = json.loads(Path('pilot_config_r8.json').read_text(encoding='utf-8'))\n",
            "assert cfg['max_steps'] == 50 and cfg['save_steps'] == 25, 'Unexpected pilot step config!'\n",
            "if not RUN_PILOT:\n",
            "    print('SKIPPED: Set RUN_PILOT = True explicitly to start the 50-step r=8 pilot.')\n",
            "else:\n",
            "    diag_p = Path('gpu_diagnostic_result.json')\n",
            "    base_p = Path('baseline_dev_results.json')\n",
            "    assert diag_p.exists() and json.loads(diag_p.read_text(encoding='utf-8')).get('status') == 'PASS', 'STOP: Run Cell 3 diagnostic first!'\n",
            "    assert base_p.exists(), 'STOP: Run Cell 4 baseline evaluation first!'\n",
            "    subprocess.run([\n",
            "        sys.executable, 'train_v8_corrective.py',\n",
            "        '--config', 'pilot_config_r8.json',\n",
            "        '--train_file', 'datasets/v8_corrective_v2_train.jsonl',\n",
            "        '--dev_file', 'datasets/v8_corrective_v2_dev.jsonl',\n",
            "        '--output_dir', './runs/v8_v2_r8',\n",
            "    ], check=True)\n",
        ]},
        # Cell 6 — Executable Sequential Behavioral Comparison
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
            "import json, subprocess, sys\n",
            "from pathlib import Path\n",
            "cfg = json.loads(Path('pilot_config_r8.json').read_text(encoding='utf-8'))\n",
            "comparison = []\n",
            "if Path('baseline_dev_results.json').exists():\n",
            "    comparison.append(json.loads(Path('baseline_dev_results.json').read_text(encoding='utf-8'))['summary'])\n",
            "run_root = Path('./runs/v8_v2_r8')\n",
            "for ckpt_name in ('checkpoint-25', 'checkpoint-50'):\n",
            "    ck = run_root / ckpt_name\n",
            "    if ck.exists():\n",
            "        out_f = f'{ckpt_name}_dev_results.json'\n",
            "        subprocess.run([\n",
            "            sys.executable, 'eval_v8_dev.py',\n",
            "            '--base_model', cfg['base_model'],\n",
            "            '--adapter_dir', str(ck),\n",
            "            '--dev_file', 'datasets/v8_corrective_v2_dev.jsonl',\n",
            "            '--output', out_f,\n",
            "            '--label', ckpt_name,\n",
            "        ], check=True)\n",
            "        comparison.append(json.loads(Path(out_f).read_text(encoding='utf-8'))['summary'])\n",
            "Path('pilot_behavioral_comparison.json').write_text(json.dumps(comparison, indent=2), encoding='utf-8')\n",
            "print(f\"{'Model':<16} {'Pass':>6} {'Fail':>6} {'Pending':>8} {'Halls':>6} {'Med ms':>8}\")\n",
            "for row in comparison:\n",
            "    print(f\"{row['label']:<16} {row['pass']:>6} {row['fail']:>6} {row['pending_human_review']:>8} {row['hallucinations']:>6} {row['median_latency_ms']:>8.1f}\")\n",
        ]},
        # Cell 7 — Complete Backup, SHA-256 & Resume Instructions
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
            "import hashlib, zipfile\n",
            "from pathlib import Path\n",
            "run_root = Path('./runs/v8_v2_r8')\n",
            "extra_files = [Path(n) for n in ('gpu_diagnostic_result.json', 'baseline_dev_results.json', 'checkpoint-25_dev_results.json', 'checkpoint-50_dev_results.json', 'pilot_behavioral_comparison.json') if Path(n).exists()]\n",
            "run_files = sorted(fp for fp in run_root.rglob('*') if fp.is_file()) if run_root.exists() else []\n",
            "all_files = run_files + extra_files\n",
            "if not all_files:\n",
            "    print('Nothing to archive yet.')\n",
            "else:\n",
            "    lines = [f'{hashlib.sha256(fp.read_bytes()).hexdigest()}  {fp}' for fp in all_files]\n",
            "    Path('CHECKPOINT_SHA256.txt').write_text('\\n'.join(lines) + '\\n', encoding='utf-8')\n",
            "    archive = Path('v8_v2_r8_complete_backup.zip')\n",
            "    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as zf:\n",
            "        for fp in all_files + [Path('CHECKPOINT_SHA256.txt')]:\n",
            "            zf.write(fp, arcname=str(fp))\n",
            "    with zipfile.ZipFile(archive, 'r') as zf:\n",
            "        assert zf.testzip() is None\n",
            "    print(f'BACKUP OK: {archive} ({archive.stat().st_size:,} bytes, {len(all_files)} files). Resume via: python train_v8_corrective.py --resume --output_dir ./runs/v8_v2_r8')\n",
        ]},
    ]
    return {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.11"}},
        "nbformat": 4, "nbformat_minor": 5,
    }


def main() -> None:
    nb = build_notebook()
    for i, c in enumerate(nb["cells"], 1):
        src = "".join(c["source"])
        assert "TODO" not in src and "placeholder" not in src.lower(), f"Placeholder found in cell {i}"
        ast.parse(src, filename=f"cell_{i}.py")

    for py in ("eval_v8_dev.py", "diag_gpu_step.py"):
        ast.parse((HERE / py).read_text(encoding="utf-8"), filename=py)

    with zipfile.ZipFile(ZIP_PATH, "r") as zr:
        files = {n: zr.read(n) for n in zr.namelist()}

    files["colab_v8_v2_pilot.ipynb"] = json.dumps(nb, indent=2).encode("utf-8")
    files["eval_v8_dev.py"] = (HERE / "eval_v8_dev.py").read_bytes()
    files["diag_gpu_step.py"] = (HERE / "diag_gpu_step.py").read_bytes()
    files["train_v8_corrective.py"] = (HERE / "train_v8_corrective.py").read_bytes()

    man = json.loads(files["SHA256_MANIFEST.json"].decode("utf-8"))
    for k in ("datasets/v8_corrective_v2_train.jsonl", "datasets/v8_corrective_v2_dev.jsonl", "colab_v8_v2_pilot.ipynb", "eval_v8_dev.py", "diag_gpu_step.py", "train_v8_corrective.py", "requirements.txt"):
        man["files"][k] = sha256_bytes(files[k])
    man["notebook_cells"] = 7
    man["zero_placeholders"] = True
    files["SHA256_MANIFEST.json"] = json.dumps(man, indent=2).encode("utf-8")

    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zw:
        for name, data in sorted(files.items()):
            zw.writestr(name, data)

    (HERE / "colab_v8_v2_pilot.ipynb").write_text(json.dumps(nb, indent=2), encoding="utf-8")
    (HERE / "SHA256_MANIFEST.json").write_text(json.dumps(man, indent=2), encoding="utf-8")

    with zipfile.ZipFile(ZIP_PATH, "r") as zv:
        assert zv.testzip() is None
        print(f"COMPLETE_V2_ZIP: {ZIP_PATH.name} ({ZIP_PATH.stat().st_size:,} bytes) | files={zv.namelist()}")


if __name__ == "__main__":
    main()
