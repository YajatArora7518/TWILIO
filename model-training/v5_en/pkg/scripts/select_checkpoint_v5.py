"""V5-EN Promotion Gate — compares vs BOTH original base AND V4 Step 90 (zero regressions!)."""
from __future__ import annotations

import math
from typing import Any


def paired_mcnemar(a_map: dict[str, bool], b_map: dict[str, bool]) -> dict[str, Any]:
    keys = sorted(set(a_map) & set(b_map))
    wins = sum(1 for k in keys if (not a_map[k]) and b_map[k])
    losses = sum(1 for k in keys if a_map[k] and (not b_map[k]))
    n = wins + losses
    if n == 0:
        p = 1.0
    else:
        k_lo = min(wins, losses)
        p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k_lo + 1)) * (0.5 ** n))
    return {"paired_probes": len(keys), "wins": wins, "losses": losses, "net_gain": wins - losses, "mcnemar_exact_p": round(p, 4)}


def select_best_checkpoint_v5(
    base_m: dict[str, Any],
    candidates: list[dict[str, Any]],
    *,
    v4_s90_passed: int = 81,
    min_gain_vs_v4: int = 1,
    target_passed: int = 86,
) -> dict[str, Any]:
    if not base_m.get("full_metrics_available", True):
        return {"selected": None, "decision": "HOLD", "reason": "Full base_v4_val_90.json required!"}

    base_map = base_m.get("per_probe_corrected") or {}
    eligible = []
    for c in candidates:
        m = c["metrics"]
        gain_vs_base = int(m["corrected_v4_en_passed"]) - int(base_m["corrected_v4_en_passed"])
        gain_vs_v4 = int(m["corrected_v4_en_passed"]) - int(v4_s90_passed)
        mc_base = paired_mcnemar(base_map, m.get("per_probe_corrected") or {}) if base_map else None

        # Zero observed critical regressions vs ORIGINAL base!
        no_regress = (
            m["tool_recall_num"] >= base_m["tool_recall_num"]
            and m["tool_precision_pct"] >= base_m["tool_precision_pct"]
            and m.get("memory_num", 0) >= base_m.get("memory_num", 0)
            and m["safety_num"] >= base_m["safety_num"]
            and m["expired_num"] >= base_m["expired_num"]
            and m["booking_intent"] == base_m["booking_intent"]
            and m["invalid_json_args"] == 0
            and m["think_tag_leaks"] == 0
        )
        # Round-trip must also be 6/6 if present in by_category_corrected
        rt_ok = True
        rt_str = (m.get("by_category_corrected") or {}).get("round_trip")
        if rt_str and "/" in rt_str:
            got_r, tot_r = map(int, rt_str.split("/"))
            rt_ok = (got_r == tot_r)

        passes = no_regress and rt_ok and (gain_vs_v4 >= min_gain_vs_v4) and (gain_vs_base >= 3)
        c["paired_vs_base"] = mc_base
        c["gain_vs_base"] = gain_vs_base
        c["gain_vs_v4_s90"] = gain_vs_v4
        c["meets_95_target"] = int(m["corrected_v4_en_passed"]) >= target_passed
        c["no_critical_regressions"] = no_regress and rt_ok
        c["passes_v5_gate"] = passes
        if passes:
            eligible.append(c)

    if not eligible:
        return {
            "selected": None,
            "decision": "HOLD",
            "reason": "No V5 checkpoint achieved zero critical regressions (incl. recall/memory/round_trip/booking/safety/expired) AND beat V4 Step 90 (81/90).",
        }
    best = max(eligible, key=lambda x: (x["metrics"]["corrected_v4_en_passed"], x["metrics"]["strict_v3_en_passed"], -x.get("val_loss", 999.0)))
    return {
        "selected": best,
        "decision": "CANDIDATE_PASS_NEEDS_HOLDOUT",
        "reason": f"Selected {best['label']}: {best['metrics']['corrected_v4_en_passed']}/90 ({best['metrics']['corrected_v4_en_accuracy_pct']}%) | +{best['gain_vs_v4_s90']} vs V4s90 | +{best['gain_vs_base']} vs base | meets_95_target={best['meets_95_target']}",
    }
