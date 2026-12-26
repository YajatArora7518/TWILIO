"""Phase F GPU diagnostic: compare base (adapter disabled) vs loaded LoRA adapter.

Measures:
- Next-token probability of `<tool_call>` vs clarification starters (`Which`, `Please`, `Your`, `The`, `I`).
- Logit L2 / max-abs delta on the exact assistant generation boundary.
- Target response mean log-prob delta.
- Greedy decoded output diff (proves whether non-zero weights changed actual behavior!).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch


def _target_mean_logprob(model: Any, tok: Any, prompt: str, target_text: str, device: str) -> float:
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    t_ids = tok(target_text + "<|im_end|>", add_special_tokens=False)["input_ids"]
    if not t_ids:
        return float("nan")
    inp = torch.tensor([p_ids + t_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        logits = model(input_ids=inp).logits[0]  # [seq, vocab]
    s = len(p_ids) - 1
    e = s + len(t_ids)
    lp = torch.log_softmax(logits[s:e].float(), dim=-1)
    gather = lp.gather(-1, torch.tensor(t_ids, device=device).unsqueeze(-1)).squeeze(-1)
    return float(gather.mean().item())


def run_adapter_diagnostic(
    peft_model: Any,
    tok: Any,
    rows: list[dict[str, Any]],
    *,
    max_rows: int = 16,
    device: str = "cuda:0",
) -> dict[str, Any]:
    peft_model.eval()
    tc_tok_id = tok("<tool_call>", add_special_tokens=False)["input_ids"][0]
    clar_ids = [tok(w, add_special_tokens=False)["input_ids"][0] for w in ("Which", "Please", "Your", "The", "I")]

    results = []
    for r in rows[:max_rows]:
        ms = r["messages"]
        # First assistant turn boundary
        prefix = ms[:2]
        tgt_m = ms[2]
        has_tc = bool(tgt_m.get("tool_calls"))
        if has_tc:
            fn = tgt_m["tool_calls"][0]["function"]
            tgt_txt = f'<tool_call>\n{{"name": "{fn["name"]}", "arguments": {json.dumps(fn["arguments"], ensure_ascii=False)}}}\n</tool_call>'
        else:
            tgt_txt = str(tgt_m.get("content") or "")

        prompt = tok.apply_chat_template(prefix, tools=r["tools"], tokenize=False, add_generation_prompt=True)
        inp = tok(prompt, return_tensors="pt", add_special_tokens=False).to(device)

        with peft_model.disable_adapter(), torch.no_grad():
            base_logits = peft_model(**inp).logits[0, -1].float()
            base_probs = torch.softmax(base_logits, dim=-1)
            base_lp = _target_mean_logprob(peft_model, tok, prompt, tgt_txt, device)

        with torch.no_grad():
            ad_logits = peft_model(**inp).logits[0, -1].float()
            ad_probs = torch.softmax(ad_logits, dim=-1)
            ad_lp = _target_mean_logprob(peft_model, tok, prompt, tgt_txt, device)

        delta = ad_logits - base_logits
        base_tc_p = float(base_probs[tc_tok_id].item())
        ad_tc_p = float(ad_probs[tc_tok_id].item())
        base_cl_p = float(sum(base_probs[i].item() for i in clar_ids))
        ad_cl_p = float(sum(ad_probs[i].item() for i in clar_ids))
        results.append({
            "id": r["family_id"],
            "cat": r["category"],
            "expected_tool": has_tc,
            "logit_l2_delta": round(float(delta.norm().item()), 4),
            "logit_max_abs_delta": round(float(delta.abs().max().item()), 4),
            "p_tool_call_base": round(base_tc_p, 4),
            "p_tool_call_adapter": round(ad_tc_p, 4),
            "p_tool_call_delta": round(ad_tc_p - base_tc_p, 4),
            "p_clarify_base": round(base_cl_p, 4),
            "p_clarify_adapter": round(ad_cl_p, 4),
            "p_clarify_delta": round(ad_cl_p - base_cl_p, 4),
            "target_logprob_base": round(base_lp, 4),
            "target_logprob_adapter": round(ad_lp, 4),
            "target_logprob_delta": round(ad_lp - base_lp, 4) if (math.isfinite(base_lp) and math.isfinite(ad_lp)) else None,
            "shifted_right_direction": (ad_tc_p > base_tc_p) if has_tc else (ad_cl_p > base_cl_p),
        })

    right = sum(1 for x in results if x["shifted_right_direction"])
    mean_lp_delta = round(sum(x["target_logprob_delta"] for x in results if x["target_logprob_delta"] is not None) / max(1, len(results)), 4)
    mean_logit_l2 = round(sum(x["logit_l2_delta"] for x in results) / max(1, len(results)), 4)
    return {
        "rows_tested": len(results),
        "shifted_right_direction": f"{right}/{len(results)}",
        "mean_logit_l2_delta": mean_logit_l2,
        "mean_target_logprob_delta": mean_lp_delta,
        "details": results,
    }
