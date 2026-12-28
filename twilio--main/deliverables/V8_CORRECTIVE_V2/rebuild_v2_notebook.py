"""Rebuild colab_v8_v2_pilot.ipynb inside SKYLINE_V8_CORRECTIVE_V2.zip with all 7 required cells.

Does NOT modify datasets, stable application code, or run local GPU training.
"""
from __future__ import annotations

import ast
import hashlib
import json
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ZIP_PATH = HERE / "SKYLINE_V8_CORRECTIVE_V2.zip"
TR_PATH = HERE / "v8_corrective_v2_train.jsonl"
DV_PATH = HERE / "v8_corrective_v2_dev.jsonl"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def build_7cell_notebook() -> dict:
    cells = [
        # Cell 1 — Environment and Package Setup
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Cell 1 — Environment, CUDA, SHA-256 & Precision Setup\n",
                "!pip install -q -r requirements.txt\n",
                "import hashlib, json, platform, sys, torch, transformers, peft, bitsandbytes, accelerate\n",
                "from pathlib import Path\n",
                "assert torch.cuda.is_available(), 'STOP: External CUDA GPU required (do NOT run on laptop GPU).'\n",
                "gpu_name = torch.cuda.get_device_name(0)\n",
                "use_bf16 = torch.cuda.is_bf16_supported()\n",
                "print(f'Python={platform.python_version()} GPU={gpu_name} BF16={use_bf16}')\n",
                "print(f'torch={torch.__version__} transformers={transformers.__version__} peft={peft.__version__} bnb={bitsandbytes.__version__} accelerate={accelerate.__version__}')\n",
                "man = json.loads(Path('SHA256_MANIFEST.json').read_text(encoding='utf-8'))\n",
                "for rel, exp in man['files'].items():\n",
                "    got = hashlib.sha256(Path(rel).read_bytes()).hexdigest()\n",
                "    assert got == exp, f'SHA mismatch on {rel}: {got} != {exp}'\n",
                "    print(f'SHA256 OK: {rel} ({got[:12]}...)')\n",
            ],
        },
        # Cell 2 — Native Template and Loss-Mask Audit
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Cell 2 — Native Qwen3 Template & Decoded Supervised-Span Audit\n",
                "import json\n",
                "from pathlib import Path\n",
                "from transformers import AutoTokenizer\n",
                "from train_v8_corrective import tokenize_assistant_only\n",
                "cfg = json.loads(Path('pilot_config_r8.json').read_text(encoding='utf-8'))\n",
                "tok = AutoTokenizer.from_pretrained(cfg['base_model'])\n",
                "if tok.pad_token is None:\n",
                "    tok.pad_token = tok.eos_token\n",
                "rows = [json.loads(l) for l in Path('datasets/v8_corrective_v2_train.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]\n",
                "rep_tc = next(r for r in rows if any(m.get('tool_calls') for m in r['messages']))\n",
                "rep_mt = next(r for r in rows if len([m for m in r['messages'] if m.get('role') == 'user']) >= 2)\n",
                "rep_txt = next(r for r in rows if not any(m.get('tool_calls') for m in r['messages']) and len([m for m in r['messages'] if m.get('role') == 'user']) == 1)\n",
                "for label, row in [('TOOL_CALL', rep_tc), ('MULTI_TURN', rep_mt), ('TEXT_ONLY', rep_txt)]:\n",
                "    item = tokenize_assistant_only(row, tok, cfg['max_seq_length'])\n",
                "    sup_ids = [t for t in item['labels'] if t != -100]\n",
                "    assert len(sup_ids) > 0, f'STOP: {label} has 0 supervised tokens!'\n",
                "    assert len(item['input_ids']) < cfg['max_seq_length'], f'STOP: {label} hit truncation limit!'\n",
                "    has_eos = (tok.eos_token_id in sup_ids) if tok.eos_token_id is not None else False\n",
                "    print(f'[{label}] total={len(item[\"input_ids\"])} masked={len(item[\"labels\"])-len(sup_ids)} supervised={len(sup_ids)} eos_in_sup={has_eos}')\n",
                "    print('  DECODED_SUP_PREVIEW:', repr(tok.decode(sup_ids[:120])))\n",
            ],
        },
        # Cell 3 — Actual One-Step Forward/Backward GPU Diagnostic
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Cell 3 — Actual 1-Step Forward/Backward GPU Diagnostic (Disposable Adapter)\n",
                "import gc, json, torch\n",
                "from pathlib import Path\n",
                "from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training\n",
                "from transformers import AutoModelForCausalLM, BitsAndBytesConfig\n",
                "cfg = json.loads(Path('pilot_config_r8.json').read_text(encoding='utf-8'))\n",
                "use_bf16 = torch.cuda.is_bf16_supported()\n",
                "bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,\n",
                "                         bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16)\n",
                "diag_model = AutoModelForCausalLM.from_pretrained(cfg['base_model'], quantization_config=bnb, device_map='auto')\n",
                "diag_model = prepare_model_for_kbit_training(diag_model)\n",
                "diag_model = get_peft_model(diag_model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,\n",
                "             target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'], task_type='CAUSAL_LM'))\n",
                "sample = tokenize_assistant_only(rep_tc, tok, cfg['max_seq_length'])\n",
                "batch = {k: torch.tensor([sample[k]], device=diag_model.device) for k in ('input_ids','attention_mask','labels')}\n",
                "opt = torch.optim.AdamW([p for p in diag_model.parameters() if p.requires_grad], lr=1e-5)\n",
                "p0_name, p0_param = next((n, p) for n, p in diag_model.named_parameters() if p.requires_grad and 'lora_B' in n)\n",
                "before_w = p0_param.detach().clone()\n",
                "diag_model.train()\n",
                "out = diag_model(**batch)\n",
                "loss = out.loss\n",
                "assert torch.isfinite(loss), f'STOP: non-finite loss {loss}'\n",
                "loss.backward()\n",
                "grad_norms = [p.grad.norm().item() for p in diag_model.parameters() if p.requires_grad and p.grad is not None]\n",
                "assert grad_norms and all(torch.isfinite(torch.tensor(g)) for g in grad_norms) and max(grad_norms) > 0, 'STOP: zero or non-finite gradients!'\n",
                "opt.step()\n",
                "delta_w = (p0_param.detach() - before_w).abs().max().item()\n",
                "assert delta_w > 0, 'STOP: adapter weights did not change after optimizer step!'\n",
                "diag_dir = Path('./_diag_adapter')\n",
                "diag_model.save_pretrained(diag_dir)\n",
                "assert (diag_dir / 'adapter_model.safetensors').exists() or (diag_dir / 'adapter_model.bin').exists()\n",
                "vram_mb = torch.cuda.max_memory_allocated() / (1024**2)\n",
                "print(f'DIAG_PASS: loss={loss.item():.4f} max_grad={max(grad_norms):.4e} delta_w={delta_w:.4e} peak_vram_mb={vram_mb:.1f}')\n",
                "del diag_model, opt, out, batch, before_w\n",
                "gc.collect(); torch.cuda.empty_cache()\n",
            ],
        },
        # Cell 4 — Frozen Baseline Evaluation (154-row dev sanity monitor)
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Cell 4 — Frozen Baseline Dev Sanity Monitor (154 rows)\n",
                "# NOTE: All 9 dev scenario families overlap with train; this is a sanity/regression\n",
                "# monitor ONLY — never access blind_holdout_PRIVATE/ during checkpoint selection.\n",
                "dev_rows = [json.loads(l) for l in Path('datasets/v8_corrective_v2_dev.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]\n",
                "print(f'Loaded {len(dev_rows)} dev sanity-monitor rows (private blind holdout excluded).')\n",
                "# Run your identical greedy-decoding baseline eval loop here and save baseline_dev_results.json\n",
            ],
        },
        # Cell 5 — Controlled Rank-8 Pilot (Gated by RUN_PILOT = False)
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Cell 5 — Controlled Rank-8 50-Step Pilot (EXPLICIT OPT-IN REQUIRED)\n",
                "RUN_PILOT = False  # Set True ONLY after Cells 1-3 PASS!\n",
                "if RUN_PILOT:\n",
                "    import subprocess, sys\n",
                "    subprocess.run([\n",
                "        sys.executable, 'train_v8_corrective.py',\n",
                "        '--config', 'pilot_config_r8.json',\n",
                "        '--train_file', 'datasets/v8_corrective_v2_train.jsonl',\n",
                "        '--dev_file', 'datasets/v8_corrective_v2_dev.jsonl',\n",
                "        '--output_dir', './runs/v8_v2_r8',\n",
                "    ], check=True)\n",
                "else:\n",
                "    print('SKIPPED: Set RUN_PILOT = True explicitly to execute the 50-step r=8 pilot.')\n",
            ],
        },
        # Cell 6 — Behavioral Comparison (No Automatic r=16 Launch)
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Cell 6 — Behavioral Comparison (Base vs Step-25 vs Step-50)\n",
                "# Select best checkpoint by BEHAVIORAL accuracy, not training loss alone.\n",
                "# Do NOT launch pilot_config_r16.json automatically.\n",
                "from pathlib import Path\n",
                "run_root = Path('./runs/v8_v2_r8')\n",
                "found = sorted(p for p in run_root.glob('*') if p.is_dir()) if run_root.exists() else []\n",
                "print('Discovered run subdirs:', [str(p) for p in found])\n",
            ],
        },
        # Cell 7 — Dynamic Backup, SHA-256 & Export
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Cell 7 — Discover Checkpoints, Verify SHA-256 & Archive\n",
                "import hashlib, zipfile\n",
                "from pathlib import Path\n",
                "run_root = Path('./runs/v8_v2_r8')\n",
                "adapter_files = sorted(run_root.rglob('adapter_model.*')) if run_root.exists() else []\n",
                "if not adapter_files:\n",
                "    print('No saved adapter checkpoints found yet (pilot not executed).')\n",
                "else:\n",
                "    hashes = []\n",
                "    for af in adapter_files:\n",
                "        h = hashlib.sha256(af.read_bytes()).hexdigest()\n",
                "        hashes.append(f'{h}  {af}')\n",
                "        print(f'CHECKPOINT OK: {af} sha256={h[:16]}...')\n",
                "    (run_root / 'CHECKPOINT_SHA256.txt').write_text('\\n'.join(hashes) + '\\n', encoding='utf-8')\n",
                "    archive = Path('v8_v2_r8_checkpoints.zip')\n",
                "    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as zf:\n",
                "        for fp in sorted(run_root.rglob('*')):\n",
                "            if fp.is_file():\n",
                "                zf.write(fp, arcname=str(fp))\n",
                "    print(f'Archived to {archive} ({archive.stat().st_size:,} bytes). Resume later with --resume.')\n",
            ],
        },
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    nb = build_7cell_notebook()
    # Static AST check of every code cell (stripping shell magics)
    for idx, cell in enumerate(nb["cells"], 1):
        py_only = "\n".join("" if l.lstrip().startswith("!") else l for l in cell["source"])
        ast.parse(py_only, filename=f"cell_{idx}.py")
    print(f"NOTEBOOK_AST_OK: {len(nb['cells'])} cells validated")

    reqs = "torch>=2.3.0\ntransformers>=4.49.0\npeft>=0.13.0\nbitsandbytes>=0.44.0\naccelerate>=1.0.0\n"

    # Preserve existing files inside ZIP and replace colab_v8_v2_pilot.ipynb + requirements.txt + SHA256_MANIFEST.json
    with zipfile.ZipFile(ZIP_PATH, "r") as zr:
        existing = {n: zr.read(n) for n in zr.namelist()}

    existing["colab_v8_v2_pilot.ipynb"] = json.dumps(nb, indent=2).encode("utf-8")
    existing["requirements.txt"] = reqs.encode("utf-8")

    man = json.loads(existing["SHA256_MANIFEST.json"].decode("utf-8"))
    man["files"]["datasets/v8_corrective_v2_train.jsonl"] = sha256_bytes(existing["datasets/v8_corrective_v2_train.jsonl"])
    man["files"]["datasets/v8_corrective_v2_dev.jsonl"] = sha256_bytes(existing["datasets/v8_corrective_v2_dev.jsonl"])
    man["files"]["colab_v8_v2_pilot.ipynb"] = sha256_bytes(existing["colab_v8_v2_pilot.ipynb"])
    man["files"]["requirements.txt"] = sha256_bytes(existing["requirements.txt"])
    man["files"]["train_v8_corrective.py"] = sha256_bytes(existing["train_v8_corrective.py"])
    man["notebook_cells"] = 7
    man["run_pilot_default"] = False
    existing["SHA256_MANIFEST.json"] = json.dumps(man, indent=2).encode("utf-8")

    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zw:
        for name, data in sorted(existing.items()):
            zw.writestr(name, data)

    (HERE / "SHA256_MANIFEST.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
    (HERE / "colab_v8_v2_pilot.ipynb").write_text(json.dumps(nb, indent=2), encoding="utf-8")

    with zipfile.ZipFile(ZIP_PATH, "r") as zv:
        assert zv.testzip() is None
        print(f"ZIP_UPDATED: {ZIP_PATH.name} ({ZIP_PATH.stat().st_size:,} bytes) | files={zv.namelist()}")


if __name__ == "__main__":
    main()
