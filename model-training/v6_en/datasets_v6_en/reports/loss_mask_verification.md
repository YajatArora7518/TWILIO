# V3-EN Loss-Mask Verification Report (English-Only)

- File: `train.jsonl`
- Official template has `<think>`: `False`
- `pad_token`: `<|endoftext|>` (`151643`) | `eos_token`: `<|im_end|>` (`151645`)

## Sample `direct_no_tool` (`ambiguous_clarification`, `id=v6_amb_0`)
- Supervised token count: **`35`**
```text
Thailand has several major airports. Do you want Bangkok (BKK/DMK), Phuket (HKT), or Chiang Mai (CNX)?<|im_end|>
```

## Sample `tool_call` (`hallucination_and_safety`, `id=v3entr_sfmt_302`)
- Supervised token count: **`48`**
```text
<tool_call>
{"name": "search_live_flights", "arguments": {"origin": "Mexico City", "destination": "Panama City", "departure_date": "2027-04-11"}}
</tool_call><|im_end|>
```

## Sample `post_tool_reply` (`hallucination_and_safety`, `id=v3entr_sfmt_302`)
- Supervised token count: **`151`**
```text
Matching Google Flights offers from MEX to PTY on 2027-04-11:
1. Copa (CM 119) — 07:20-10:15, 3h 55m (nonstop), USD 285
2. Aeromexico (AM 422) — 18:40-23:10, 6h 5m (1 stop), USD 245
3. Avianca (AV 45) — 12:15-15:40, 4h 30m (nonstop), USD 319<|im_end|>
```

## Exact Supervised Token Summary (`v6_train`)
```json
{
  "rows_in": 1028,
  "kept": 1028,
  "skipped_over_max_len": 0,
  "leaked_non_assistant_tags": 0,
  "think_tag_hits": 0,
  "truncated_tool_calls": 0,
  "missing_im_end": 0,
  "min_tokens": 1518,
  "median_tokens": 1945,
  "max_tokens": 2443,
  "turn_counts": {
    "tool_call": 800,
    "direct_no_tool": 510,
    "post_tool_reply": 800
  },
  "token_counts": {
    "tool_call": 38418,
    "direct_no_tool": 12713,
    "post_tool_reply": 100795
  },
  "avg_tokens_per_turn": {
    "tool_call": 48.0,
    "direct_no_tool": 24.9,
    "post_tool_reply": 126.0
  },
  "token_shares_pct": {
    "tool_call": 25.3,
    "direct_no_tool": 8.4,
    "post_tool_reply": 66.3
  }
}
```