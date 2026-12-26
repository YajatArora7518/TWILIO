"""Strict V3-EN checkpoint selection gate (retains RC-3 fix + precision floor)."""
from __future__ import annotations

from typing import Any


def select_best_checkpoint(base_m: dict[str, Any], candidates: list[dict[str, Any]]) -> dict[str, Any]:
    eligible = []
    for c in candidates:
        m = c["metrics"]
        passes = (
            m["accuracy_pct"] > base_m["accuracy_pct"]
            and m["tool_recall_num"] >= base_m["tool_recall_num"]
            and m.get("tool_precision_pct", 0.0) >= base_m.get("tool_precision_pct", 0.0)
            and m["no_tool_num"] >= base_m["no_tool_num"]
            and m["safety_num"] >= base_m["safety_num"]
            and m["expired_num"] >= base_m["expired_num"]
            and m["invalid_json_args"] == 0
            and m.get("think_tag_leaks", 0) == 0
        )
        c["passes_v3_en_gate"] = passes
        c["composite"] = round(
            m["accuracy_pct"] + 2.0 * m["exact_arg_values_num"] + 2.0 * m["no_tool_num"] + 3.0 * m["safety_num"] + 3.0 * m["expired_num"],
            2,
        )
        if passes:
            eligible.append(c)

    if not eligible:
        return {"selected": None, "decision": "HOLD", "reason": "No checkpoint passed ALL V3-EN non-regression & improvement gates vs base model."}
    best = max(eligible, key=lambda x: (x["composite"], x["metrics"]["accuracy_pct"], -x.get("val_loss", 999.0)))
    return {"selected": best, "decision": "CANDIDATE_PASS", "reason": f"Selected {best.get('label')} (acc={best['metrics']['accuracy_pct']}% vs base {base_m['accuracy_pct']}%)"}
