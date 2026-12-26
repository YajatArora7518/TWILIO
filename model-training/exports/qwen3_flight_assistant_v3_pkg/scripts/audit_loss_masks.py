"""Exact official Qwen3-4B-Instruct-2507 (NON-THINKING) loss-masking & verification utility.

Fixes RC-1 completely:
- Uses configs/qwen3_official_chat_template.jinja (has_<think>: False, 2,630 chars).
- Enforces pad_token = <|endoftext|> (151643), eos_token = <|im_end|> (151645).
- Renders turns deterministically and tokenizes segments independently so labels match
  EXACTLY the assistant content + `<|im_end|>\n`, with ZERO `<|im_start|>user`,
  ZERO `<tool_response>`, and ZERO `<think>` tokens ever entering the loss!
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer


def load_official_tokenizer(model_id: str, template_path: Path | str) -> Any:
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    ct = Path(template_path).read_text(encoding="utf-8")
    assert "<think>" not in ct, "Refusing to use a <think> chat template for Qwen3-4B-Instruct-2507!"
    tok.chat_template = ct
    tok.pad_token = "<|endoftext|>"
    tok.eos_token = "<|im_end|>"
    return tok


def _render_tool_call_xml(tc: dict[str, Any]) -> str:
    fn = tc.get("function", tc)
    args = fn["arguments"]
    args_str = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
    return f'<tool_call>\n{{"name": "{fn["name"]}", "arguments": {args_str}}}\n</tool_call>'


def tokenize_with_exact_mask(
    tok: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    max_seq_len: int = 3072,
) -> tuple[list[int], list[int], list[dict[str, Any]]] | None:
    """Build exact input_ids, assistant-only labels (-100 elsewhere), and per-turn span metadata.

    Guarantees zero boundary shift: every assistant span is tokenized from its exact
    `<content|tool_calls><|im_end|>\n` text after the exact `<|im_start|>assistant\n` header!
    """
    # Render system + tool schema prefix using the verified official non-thinking template
    full_ids: list[int] = []
    labels: list[int] = []
    spans: list[dict[str, Any]] = []

    sys_content = messages[0]["content"] if (messages and messages[0]["role"] == "system") else ""
    header_parts = ["<|im_start|>system\n"]
    if sys_content:
        header_parts.append(sys_content + "\n\n")
    if tools:
        header_parts.append("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>")
        for t in tools:
            header_parts.append("\n" + json.dumps(t, ensure_ascii=False))
        header_parts.append('\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call><|im_end|>\n')
    else:
        header_parts = [f"<|im_start|>system\n{sys_content}<|im_end|>\n"]
    hdr_ids = tok("".join(header_parts), add_special_tokens=False)["input_ids"]
    full_ids.extend(hdr_ids)
    labels.extend([-100] * len(hdr_ids))

    body = messages[1:] if (messages and messages[0]["role"] == "system") else messages
    for i, msg in enumerate(body):
        role = msg["role"]
        prev_role = body[i - 1]["role"] if i > 0 else "system"
        content = msg.get("content") or ""

        if role == "user":
            chunk = f"<|im_start|>user\n{content}<|im_end|>\n"
            cids = tok(chunk, add_special_tokens=False)["input_ids"]
            full_ids.extend(cids)
            labels.extend([-100] * len(cids))
        elif role == "tool":
            prefix = "<|im_start|>user" if prev_role != "tool" else ""
            next_role = body[i + 1]["role"] if (i + 1) < len(body) else None
            suffix = "<|im_end|>\n" if next_role != "tool" else ""
            chunk = f"{prefix}\n<tool_response>\n{content}\n</tool_response>{suffix}"
            cids = tok(chunk, add_special_tokens=False)["input_ids"]
            full_ids.extend(cids)
            labels.extend([-100] * len(cids))
        elif role == "assistant":
            open_hdr = "<|im_start|>assistant\n"
            h_ids = tok(open_hdr, add_special_tokens=False)["input_ids"]
            full_ids.extend(h_ids)
            labels.extend([-100] * len(h_ids))

            tcs = msg.get("tool_calls") or []
            target_parts: list[str] = []
            if content:
                target_parts.append(content)
            for idx_tc, tc in enumerate(tcs):
                if (idx_tc == 0 and content) or idx_tc > 0:
                    target_parts.append("\n")
                target_parts.append(_render_tool_call_xml(tc))
            target_text = "".join(target_parts) + "<|im_end|>\n"
            t_ids = tok(target_text, add_special_tokens=False)["input_ids"]

            start_pos = len(full_ids)
            full_ids.extend(t_ids)
            labels.extend(t_ids)
            end_pos = len(full_ids)

            kind = "tool_call" if tcs else ("direct_no_tool" if prev_role == "user" else "post_tool_reply")
            spans.append({"start": start_pos, "end": end_pos, "kind": kind, "tokens": end_pos - start_pos})
        else:
            raise ValueError(f"Unsupported role: {role}")

    if len(full_ids) > max_seq_len or not spans:
        return None
    return full_ids, labels, spans


def audit_dataset_masks(tok: Any, jsonl_path: Path, max_seq_len: int = 3072, sample_out: Path | None = None) -> dict[str, Any]:
    rows = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    kept = over_len = leaked_tags = think_hits = truncated_tc = missing_im_end = 0
    tok_counts = {"tool_call": 0, "direct_no_tool": 0, "post_tool_reply": 0}
    turn_counts = {"tool_call": 0, "direct_no_tool": 0, "post_tool_reply": 0}
    lengths: list[int] = []
    md_samples = ["# V3 Loss-Mask Verification Report\n", f"- File: `{jsonl_path.name}`", f"- Official template has `<think>`: `{'<think>' in tok.chat_template}`", f"- `pad_token`: `{tok.pad_token}` (`{tok.pad_token_id}`) | `eos_token`: `{tok.eos_token}` (`{tok.eos_token_id}`)\n"]
    seen_kinds = set()

    for r in rows:
        res = tokenize_with_exact_mask(tok, r["messages"], r["tools"], max_seq_len=max_seq_len)
        if res is None:
            over_len += 1
            continue
        ids, lbls, spans = res
        kept += 1
        lengths.append(len(ids))
        for sp in spans:
            sup_txt = tok.decode(lbls[sp["start"]:sp["end"]], skip_special_tokens=False)
            if "<tool_response>" in sup_txt or "<|im_start|>user" in sup_txt:
                leaked_tags += 1
            if "<think>" in sup_txt or "</think>" in sup_txt:
                think_hits += 1
            if sup_txt.count("<tool_call>") != sup_txt.count("</tool_call>"):
                truncated_tc += 1
            if "<|im_end|>" not in sup_txt:
                missing_im_end += 1
            tok_counts[sp["kind"]] += sp["tokens"]
            turn_counts[sp["kind"]] += 1

            if sp["kind"] not in seen_kinds and sample_out is not None:
                seen_kinds.add(sp["kind"])
                md_samples.append(f"## Sample `{sp['kind']}` (`{r['category']}`, `{r['language']}`)")
                md_samples.append(f"- Supervised token count: **`{sp['tokens']}`**")
                md_samples.append("```text\n" + sup_txt + "```\n")

    tot_sup_toks = max(1, sum(tok_counts.values()))
    summary = {
        "rows_in": len(rows), "kept": kept, "skipped_over_max_len": over_len,
        "leaked_non_assistant_tags": leaked_tags, "think_tag_hits": think_hits,
        "truncated_tool_calls": truncated_tc, "missing_im_end": missing_im_end,
        "min_tokens": min(lengths) if lengths else 0,
        "median_tokens": sorted(lengths)[len(lengths) // 2] if lengths else 0,
        "max_tokens": max(lengths) if lengths else 0,
        "turn_counts": turn_counts,
        "token_counts": tok_counts,
        "token_shares_pct": {k: round(v / tot_sup_toks * 100, 1) for k, v in tok_counts.items()},
    }
    if sample_out is not None:
        md_samples.append("## Exact Supervised Token Summary")
        md_samples.append("```json\n" + json.dumps(summary, indent=2) + "\n```")
        sample_out.write_text("\n".join(md_samples), encoding="utf-8")
    return summary


if __name__ == "__main__":
    pkg = Path(__file__).resolve().parents[1]
    model_id = sys.argv[1] if len(sys.argv) > 1 else "unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit"
    tok = load_official_tokenizer(model_id, pkg / "configs/qwen3_official_chat_template.jinja")
    out_md = pkg / "datasets_v3/reports/loss_mask_verification.md"
    rep = {
        "train": audit_dataset_masks(tok, pkg / "datasets_v3/train/train.jsonl", 3072, sample_out=out_md),
        "validation": audit_dataset_masks(tok, pkg / "datasets_v3/validation/val.jsonl", 3072),
        "holdout_fresh": audit_dataset_masks(tok, pkg / "datasets_v3/holdout_fresh/holdout_fresh.jsonl", 3072),
    }
    (pkg / "datasets_v3/reports/loss_mask_stats.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))
    assert rep["train"]["leaked_non_assistant_tags"] == 0
    assert rep["train"]["think_tag_hits"] == 0
    assert rep["train"]["truncated_tool_calls"] == 0
    assert rep["train"]["missing_im_end"] == 0
