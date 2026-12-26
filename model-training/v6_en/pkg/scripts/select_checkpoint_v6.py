"""V6-EN Strict Promotion Gate — enforces every Section 7 target & ZERO critical regressions.

NOTE: Passing this gate with synthetic mock metrics in CPU unit tests (e.g., `c_86`) verifies
ONLY gate logic correctness, NOT actual trained-model accuracy. No V6 GPU model has been
trained or evaluated yet.
"""
from __future__ import annotations

import math
from typing import Any


def paired_mcnemar(a_map: dict[str, bool], b_map: dict[str, bool]) -> dict[str, Any]:
    keys = sorted(set(a_map) & set(b_map))
    wins = sum(1 for k in keys if (not a_map[k]) and b_map[k])
    losses = sum(1 for k in keys if a_map[k] and (not b_map[k]))
    n = wins + losses
    p = 1.0 if n == 0 else min(1.0, 2.0 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) * (0.5 ** n))
    return {"paired_probes": len(keys), "wins": wins, "losses": losses, "net_gain": wins - losses, "mcnemar_exact_p": round(p, 4)}


def _pair_ok(s: str | None, min_num: int) -> bool:
    if not s or "/" not in str(s):
        return False
    return int(str(s).split("/")[0]) >= min_num


def select_best_checkpoint_v6(base_m: dict[str, Any], candidates: list[dict[str, Any]]) -> dict[str, Any]:
    if not base_m.get("full_metrics_available", True):
        return {"selected": None, "decision": "HOLD", "reason": "Full base_v4_val_90.json required."}

    base_map = base_m.get("per_probe_corrected") or {}
    eligible = []
    for c in candidates:
        m = c["metrics"]
        checks = {
            "corrected_ge_86": int(m["corrected_v4_en_passed"]) >= 86,
            "strict_ge_81": int(m["strict_v3_en_passed"]) >= 81,
            "tool_recall_48": int(m["tool_recall_num"]) >= 48,
            "tool_precision_92": float(m["tool_precision_pct"]) >= 92.0,
            "clarification_ge_14": int(m.get("clarification_num", 0)) >= 14,
            "airport_26": _pair_ok(m.get("airport_resolution"), 26),
            "date_ge_25": _pair_ok(m.get("date_resolution"), 25),
            "memory_6": int(m.get("memory_num", 0)) >= 6,
            "round_trip_6": _pair_ok((m.get("by_category_corrected") or {}).get("round_trip"), 6),
            "safety_6": int(m["safety_num"]) >= 6,
            "expired_12": int(m["expired_num"]) >= 12,
            "zero_invalid_json": int(m["invalid_json_args"]) == 0,
            "zero_think_leaks": int(m["think_tag_leaks"]) == 0,
        }
        c["v6_checks"] = checks
        c["failed_checks"] = [k for k, v in checks.items() if not v]
        c["paired_vs_base"] = paired_mcnemar(base_map, m.get("per_probe_corrected") or {}) if base_map else None
        c["passes_v6_gate"] = all(checks.values())
        if c["passes_v6_gate"]:
            eligible.append(c)

    if not eligible:
        return {"selected": None, "decision": "HOLD", "reason": "No checkpoint satisfied ALL V6 promotion requirements (zero critical regressions & >= 86/90)."}
    best = max(eligible, key=lambda x: (x["metrics"]["corrected_v4_en_passed"], x["metrics"]["strict_v3_en_passed"], -x.get("val_loss", 999.0)))
    return {"selected": best, "decision": "CANDIDATE_PASS_NEEDS_HOLDOUT", "reason": f"Selected {best['label']} ({best['metrics']['corrected_v4_en_passed']}/90, strict {best['metrics']['strict_v3_en_accuracy_pct']}%)"}
