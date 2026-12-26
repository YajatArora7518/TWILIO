# V3-EN Loss-Mask Verification Report (English-Only)

- File: `train.jsonl`
- Official template has `<think>`: `False`
- `pad_token`: `<|endoftext|>` (`151643`) | `eos_token`: `<|im_end|>` (`151645`)

## Sample `direct_no_tool` (`ambiguous_clarification`, `id=v6_amb_0`)
- Supervised token count: **`35`**
```text
Thailand has several major airports. Do you want Bangkok (BKK/DMK), Phuket (HKT), or Chiang Mai (CNX)?<|im_end|>
```

## Sample `tool_call` (`hallucination_and_safety`, `id=v3entr_sfmt_143`)
- Supervised token count: **`47`**
```text
<tool_call>
{"name": "search_live_flights", "arguments": {"origin": "Surat", "destination": "Delhi", "departure_date": "2027-05-31"}}
</tool_call><|im_end|>
```

## Sample `post_tool_reply` (`hallucination_and_safety`, `id=v3entr_sfmt_143`)
- Supervised token count: **`162`**
```text
Matching Google Flights offers from STV to DEL on 2027-05-31:
1. IndiGo (6E 562) — 07:20-10:15, 1h 45m (nonstop), INR 4,100
2. Air India Express (IX 211) — 18:40-23:10, 3h 55m (1 stop), INR 3,526
3. Air India (AI 428) — 12:15-15:40, 2h 20m (nonstop), INR 4,592<|im_end|>
```

## Exact Supervised Token Summary (`v6_train`)
```json
{
  "rows_in": 1040,
  "kept": 1040,
  "skipped_over_max_len": 0,
  "leaked_non_assistant_tags": 0,
  "think_tag_hits": 0,
  "truncated_tool_calls": 0,
  "missing_im_end": 0,
  "min_tokens": 1518,
  "median_tokens": 1948,
  "max_tokens": 2443,
  "turn_counts": {
    "tool_call": 811,
    "direct_no_tool": 520,
    "post_tool_reply": 811
  },
  "token_counts": {
    "tool_call": 38903,
    "direct_no_tool": 12856,
    "post_tool_reply": 102602
  },
  "avg_tokens_per_turn": {
    "tool_call": 48.0,
    "direct_no_tool": 24.7,
    "post_tool_reply": 126.5
  },
  "token_shares_pct": {
    "tool_call": 25.2,
    "direct_no_tool": 8.3,
    "post_tool_reply": 66.5
  }
}
```