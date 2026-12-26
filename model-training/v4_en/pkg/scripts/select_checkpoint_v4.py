"""V4-EN Promotion Gate — requires meaningful gain (>= +3 probes), full baseline, paired McNemar."""
from __future__ import annotations

import math
from typing import Any


def paired_mcnemar(base_map: dict[str, bool], cand_map: dict[str, bool]) -> dict[str, Any]:
    """Exact two-sided binomial McNemar test on paired probe outcomes."""
    keys = sorted(set(base_map) & set(cand_map))
    wins = sum(1 for k in keys if (not base_map[k]) and cand_map[k])
    losses = sum(1 for k in keys if base_map[k] and (not cand_map[k]))
    n = wins + losses
    if n == 0:
        p_val = 1.0
    else:
        k_lo = min(wins, losses)
        tail = sum(math.comb(n, i) for i in range(k_lo + 1)) * (0.5 ** n)
        p_val = min(1.0, 2.0 * tail)
    return {"paired_probes": len(keys), "cand_wins": wins, "cand_losses": losses, "net_gain": wins - losses, "mcnemar_exact_p": round(p_val, 4)}


def select_best_checkpoint_v4(
    base_m: dict[str, Any],
    candidates: list[dict[str, Any]],
    *,
    min_probe_gain: int = 3,
) -> dict[str, Any]:
    if not base_m.get("full_metrics_available", True):
        return {
            "selected": None,
            "decision": "HOLD",
            "reason": "Full baseline metrics missing — capture real base_val_eval.json before promotion!",
        }
    eligible = []
    base_map = base_m.get("per_probe_corrected") or {}
    for c in candidates:
        m = c["metrics"]
        gain = int(m["corrected_v4_en_passed"]) - int(base_m["corrected_v4_en_passed"])
        mc = paired_mcnemar(base_map, m.get("per_probe_corrected") or {}) if base_map else None
        c["paired_vs_base"] = mc
        passes = (
            gain >= min_probe_gain
            and m["tool_recall_num"] >= base_m["tool_recall_num"]
            and m["tool_precision_pct"] >= base_m["tool_precision_pct"]
            and m["no_tool_num"] >= base_m["no_tool_num"]
            and m["safety_num"] >= base_m["safety_num"]
            and m["expired_num"] >= base_m["expired_num"]
            and m.get("memory_num", 0) >= base_m.get("memory_num", 0)
            and m["invalid_json_args"] == 0
            and m["think_tag_leaks"] == 0
        )
        c["passes_v4_gate"] = passes
        c["net_probe_gain"] = gain
        if passes:
            eligible.append(c)

    if not eligible:
        return {
            "selected": None,
            "decision": "HOLD",
            "reason": f"No checkpoint met >= +{min_probe_gain} probe gain AND zero regression on all critical categories.",
        }
    best = max(eligible, key=lambda x: (x["net_probe_gain"], x["metrics"]["corrected_v4_en_accuracy_pct"], -x.get("val_loss", 999.0)))
    return {
        "selected": best,
        "decision": "CANDIDATE_PASS",
        "reason": f"Selected {best['label']} (+{best['net_probe_gain']} probes, {best['metrics']['corrected_v4_en_accuracy_pct']}% vs base {base_m['corrected_v4_en_accuracy_pct']}%)",
    }
