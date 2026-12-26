"""Exact official Qwen3-4B-Instruct-2507 (NON-THINKING) loss-masking & V3-EN audit utility."""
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
    """Build (input_ids, labels, spans) by independently tokenizing prefix vs assistant target."""
    if not messages:
        return None
    full_ids: list[int] = []
    full_labels: list[int] = []
    spans: list[dict[str, Any]] = []

    prefix_msgs = [messages[0]]
    p_text = tok.apply_chat_template(prefix_msgs, tools=tools, tokenize=False, add_generation_prompt=False)
    p_ids = tok(p_text, add_special_tokens=False)["input_ids"]
    full_ids.extend(p_ids)
    full_labels.extend([-100] * len(p_ids))

    i = 1
    while i < len(messages):
        m = messages[i]
        role = m["role"]
        if role == "assistant":
            open_ids = tok("<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
            full_ids.extend(open_ids)
            full_labels.extend([-100] * len(open_ids))

            tcs = m.get("tool_calls") or []
            if tcs:
                parts = []
                if m.get("content"):
                    parts.append(str(m["content"]))
                for tc in tcs:
                    parts.append(_render_tool_call_xml(tc))
                body = "\n".join(parts) + "<|im_end|>\n"
                kind = "tool_call"
            else:
                body = str(m.get("content") or "") + "<|im_end|>\n"
                kind = "post_tool_reply" if (i > 0 and messages[i - 1]["role"] == "tool") else "direct_no_tool"

            tgt_ids = tok(body, add_special_tokens=False)["input_ids"]
            start = len(full_ids)
            full_ids.extend(tgt_ids)
            full_labels.extend(tgt_ids)
            end = len(full_ids)
            spans.append({"turn_idx": i, "kind": kind, "start": start, "end": end, "n_tokens": len(tgt_ids)})
        elif role == "user":
            seg = f"<|im_start|>user\n{m['content']}<|im_end|>\n"
            s_ids = tok(seg, add_special_tokens=False)["input_ids"]
            full_ids.extend(s_ids)
            full_labels.extend([-100] * len(s_ids))
        elif role == "tool":
            # Group consecutive tool messages into one user <tool_response> block (matches official template!)
            j = i
            parts = []
            while j < len(messages) and messages[j]["role"] == "tool":
                parts.append(f"<tool_response>\n{messages[j]['content']}\n</tool_response>")
                j += 1
            seg = "<|im_start|>user\n" + "\n".join(parts) + "<|im_end|>\n"
            s_ids = tok(seg, add_special_tokens=False)["input_ids"]
            full_ids.extend(s_ids)
            full_labels.extend([-100] * len(s_ids))
            i = j
            continue
        i += 1

    if len(full_ids) > max_seq_len:
        return None
    return full_ids, full_labels, spans


def audit_split(tok: Any, path: Path, max_seq_len: int = 3072) -> tuple[dict[str, Any], list[str]]:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    leaked_tags = think_hits = truncated_tc = missing_im_end = skipped = 0
    tok_counts = {"tool_call": 0, "direct_no_tool": 0, "post_tool_reply": 0}
    turn_counts = {"tool_call": 0, "direct_no_tool": 0, "post_tool_reply": 0}
    lens: list[int] = []
    md_samples: list[str] = []
    seen_sample_kinds: set[str] = set()

    for r in rows:
        res = tokenize_with_exact_mask(tok, r["messages"], r["tools"], max_seq_len)
        if res is None:
            skipped += 1
            continue
        ids, lbls, spans = res
        lens.append(len(ids))
        for sp in spans:
            chunk_ids = [x for x in lbls[sp["start"]:sp["end"]] if x != -100]
            dec = tok.decode(chunk_ids, skip_special_tokens=False)
            if "<tool_response>" in dec or "<|im_start|>user" in dec:
                leaked_tags += 1
            if "<think>" in dec or "</think>" in dec:
                think_hits += 1
            if sp["kind"] == "tool_call" and ("</tool_call>" not in dec or "<tool_call>" not in dec):
                truncated_tc += 1
            if "<|im_end|>" not in dec:
                missing_im_end += 1
            tok_counts[sp["kind"]] += sp["n_tokens"]
            turn_counts[sp["kind"]] += 1
            if sp["kind"] not in seen_sample_kinds and len(md_samples) < 3:
                seen_sample_kinds.add(sp["kind"])
                md_samples.append(
                    f"## Sample `{sp['kind']}` (`{r['category']}`, `id={r['family_id']}`)\n"
                    f"- Supervised token count: **`{sp['n_tokens']}`**\n```text\n{dec.strip()}\n```\n"
                )

    tot_tok = max(1, sum(tok_counts.values()))
    lens_s = sorted(lens)
    avg_len = {k: round(tok_counts[k] / max(1, turn_counts[k]), 1) for k in tok_counts}
    stats = {
        "rows_in": len(rows),
        "kept": len(lens),
        "skipped_over_max_len": skipped,
        "leaked_non_assistant_tags": leaked_tags,
        "think_tag_hits": think_hits,
        "truncated_tool_calls": truncated_tc,
        "missing_im_end": missing_im_end,
        "min_tokens": lens_s[0] if lens_s else 0,
        "median_tokens": lens_s[len(lens_s) // 2] if lens_s else 0,
        "max_tokens": lens_s[-1] if lens_s else 0,
        "turn_counts": turn_counts,
        "token_counts": tok_counts,
        "avg_tokens_per_turn": avg_len,
        "token_shares_pct": {k: round(v / tot_tok * 100, 1) for k, v in tok_counts.items()},
    }
    return stats, md_samples


def main() -> None:
    pkg = Path(__file__).resolve().parents[1]
    ds_root = Path(sys.argv[1]) if len(sys.argv) > 1 else pkg / "datasets_v4_en"
    tpl = pkg / "configs/qwen3_official_chat_template.jinja"
    tok = load_official_tokenizer("unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit", tpl)

    all_stats = {}
    samples_md = []
    for name, rel in [("v4_train", "v4_train.jsonl"), ("v4_val", "v4_val.jsonl"), ("diagnostic_train", "diagnostic_train.jsonl"), ("diagnostic_unseen", "diagnostic_unseen.jsonl")]:
        st, smp = audit_split(tok, ds_root / rel, 3072)
        all_stats[name] = st
        if name == "v4_train":
            samples_md = smp

    rep_dir = ds_root / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / "loss_mask_stats.json").write_text(json.dumps(all_stats, indent=2), encoding="utf-8")
    md = [
        "# V3-EN Loss-Mask Verification Report (English-Only)",
        "",
        "- File: `train.jsonl`",
        f"- Official template has `<think>`: `{'<think>' in tok.chat_template}`",
        f"- `pad_token`: `{tok.pad_token}` (`{tok.pad_token_id}`) | `eos_token`: `{tok.eos_token}` (`{tok.eos_token_id}`)",
        "",
        *samples_md,
        "## Exact Supervised Token Summary (`v4_train`)",
        "```json",
        json.dumps(all_stats["v4_train"], indent=2),
        "```",
    ]
    (rep_dir / "loss_mask_verification.md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps(all_stats, indent=2))
    for k, st in all_stats.items():
        if st["leaked_non_assistant_tags"] or st["think_tag_hits"] or st["truncated_tool_calls"] or st["missing_im_end"]:
            raise SystemExit(f"AUDIT FAIL on {k}: {st}")


if __name__ == "__main__":
    main()
