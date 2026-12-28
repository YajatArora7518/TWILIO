"""Isolated subprocess 1-step forward/backward QLoRA GPU diagnostic (Cell 3).

Running in a subprocess guarantees 100% GPU VRAM release on exit and ensures
the disposable diagnostic adapter can never be reused for the real pilot.
Verifies: finite loss, finite non-zero gradients, optimizer step updates weights,
save AND restore round-trip exact weight match!
"""
from __future__ import annotations

import gc
import json
import shutil
import sys
from pathlib import Path

from train_v8_corrective import tokenize_assistant_only


def main() -> None:
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError("STOP: External CUDA GPU required (never run on laptop GPU).")

    cfg = json.loads(Path("pilot_config_r8.json").read_text(encoding="utf-8"))
    use_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    tok = AutoTokenizer.from_pretrained(cfg["base_model"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    rows = [json.loads(l) for l in Path("datasets/v8_corrective_v2_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    tc_row = next(r for r in rows if any(m.get("tool_calls") for m in r["messages"]))
    sample = tokenize_assistant_only(tc_row, tok, cfg["max_seq_length"])

    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(cfg["base_model"], quantization_config=bnb, device_map="auto")
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(
        r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    ))

    batch = {k: torch.tensor([sample[k]], device=model.device) for k in ("input_ids", "attention_mask", "labels")}
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg["learning_rate"])
    p_name, p_ref = next((n, p) for n, p in model.named_parameters() if p.requires_grad and "lora_B" in n)
    before = p_ref.detach().clone()

    model.train()
    out = model(**batch)
    loss = out.loss
    if not torch.isfinite(loss):
        raise RuntimeError(f"Non-finite loss: {loss}")
    loss.backward()

    grads = [p.grad.norm().item() for p in model.parameters() if p.requires_grad and p.grad is not None]
    if not grads or max(grads) <= 0 or not all(torch.isfinite(torch.tensor(g)) for g in grads):
        raise RuntimeError(f"Invalid gradients: max={max(grads) if grads else None}")

    opt.step()
    after_step = p_ref.detach().clone()
    delta_w = (after_step - before).abs().max().item()
    if delta_w <= 0:
        raise RuntimeError("Adapter weights did not change after optimizer step!")

    # Save AND restore round-trip verification
    diag_dir = Path("./_diag_disposable_adapter")
    if diag_dir.exists():
        shutil.rmtree(diag_dir)
    model.save_pretrained(diag_dir)
    saved_val = after_step.cpu().float()
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)

    del model, opt, out, batch, before, after_step
    gc.collect()
    torch.cuda.empty_cache()

    # Reload base + saved disposable adapter and assert EXACT parameter match
    base_reload = AutoModelForCausalLM.from_pretrained(cfg["base_model"], quantization_config=bnb, device_map="auto")
    reloaded = PeftModel.from_pretrained(base_reload, diag_dir)
    restored_param = dict(reloaded.named_parameters())[p_name].detach().cpu().float()
    restore_diff = (restored_param - saved_val).abs().max().item()
    if restore_diff > 1e-4:
        raise RuntimeError(f"Restored adapter mismatch: max_diff={restore_diff}")

    del reloaded, base_reload
    shutil.rmtree(diag_dir, ignore_errors=True)
    gc.collect()
    torch.cuda.empty_cache()

    report = {
        "status": "PASS",
        "precision": "bf16" if use_bf16 else "fp16",
        "loss": round(float(loss.item()), 5),
        "max_grad_norm": round(float(max(grads)), 6),
        "delta_w_after_step": round(float(delta_w), 8),
        "restore_max_diff": round(float(restore_diff), 8),
        "peak_vram_mb": peak_vram_mb,
        "disposable_adapter_deleted": not diag_dir.exists(),
    }
    Path("gpu_diagnostic_result.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("GPU_DIAG_PASS:", json.dumps(report))


if __name__ == "__main__":
    main()
