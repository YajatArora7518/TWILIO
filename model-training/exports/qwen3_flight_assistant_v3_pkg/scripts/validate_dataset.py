"""Validate Dataset V3 JSONL structure, tool schemas, privacy, balance, and split leakage."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

SECRET_RES = [
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"sk-[0-9A-Za-z]{20,}"),
    re.compile(r"SERPAPI_API_KEY\s*=\s*[A-Za-z0-9]{10,}"),
    re.compile(r"\bAC[0-9a-f]{32}\b"),
    re.compile(r"\+91\d{10}"),
]
DEVA_RE = re.compile(r"[\u0900-\u097F]")
ALLOWED_TOOLS = {"search_live_flights", "select_return_flights", "get_booking_options", "reset_flight_search", "get_live_flight_status"}


def validate_split(path: Path) -> dict[str, Any]:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    bad = priv = deva_arg = unspoken_cur = dec_tool = dec_nontool = 0
    cats, langs = Counter(), Counter()
    hashes = set()
    for r in rows:
        blob = json.dumps(r["messages"], ensure_ascii=False)
        hashes.add(hashlib.sha256(blob.encode("utf-8")).hexdigest())
        if any(p.search(blob) for p in SECRET_RES):
            priv += 1
        cats[r.get("category", "?")] += 1
        langs[r.get("language", "?")] += 1
        ms = r["messages"]
        if not ms or ms[0]["role"] != "system":
            bad += 1
            continue
        for i, m in enumerate(ms):
            if m["role"] == "assistant":
                has_tc = bool(m.get("tool_calls"))
                if i > 0 and ms[i - 1]["role"] == "user":
                    if has_tc: dec_tool += 1
                    else: dec_nontool += 1
                if has_tc:
                    for tc in m["tool_calls"]:
                        fn = tc["function"]["name"]
                        args = tc["function"]["arguments"]
                        if fn not in ALLOWED_TOOLS or not isinstance(args, dict):
                            bad += 1
                        if fn == "search_live_flights":
                            for k in ("origin", "destination"):
                                if k in args and DEVA_RE.search(str(args[k])):
                                    deva_arg += 1
                            if "currency" in args:
                                prev = ms[i - 1]["content"] if i > 0 else ""
                                if str(args["currency"]).lower() not in prev.lower():
                                    unspoken_cur += 1
    tot = max(1, dec_tool + dec_nontool)
    return {
        "file": path.name, "rows": len(rows), "invalid_rows": bad, "privacy_hits": priv,
        "devanagari_in_tool_args": deva_arg, "unspoken_currency_labels": unspoken_cur,
        "user_decision_tool": dec_tool, "user_decision_non_tool": dec_nontool,
        "user_decision_tool_pct": round(dec_tool / tot * 100, 1),
        "user_decision_non_tool_pct": round(dec_nontool / tot * 100, 1),
        "languages": dict(sorted(langs.items())), "categories": dict(sorted(cats.items())),
        "_hashes": hashes,
    }


def main() -> None:
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "datasets_v3"
    splits = {k: validate_split(base / v) for k, v in [("train", "train/train.jsonl"), ("validation", "validation/val.jsonl"), ("holdout_fresh", "holdout_fresh/holdout_fresh.jsonl")]}
    overlaps = {
        "train_val": len(splits["train"]["_hashes"] & splits["validation"]["_hashes"]),
        "train_holdout": len(splits["train"]["_hashes"] & splits["holdout_fresh"]["_hashes"]),
        "val_holdout": len(splits["validation"]["_hashes"] & splits["holdout_fresh"]["_hashes"]),
    }
    clean = {k: {fk: fv for fk, fv in v.items() if fk != "_hashes"} for k, v in splits.items()}
    ok = all(v["invalid_rows"] == 0 and v["privacy_hits"] == 0 and v["devanagari_in_tool_args"] == 0 and v["unspoken_currency_labels"] == 0 for v in clean.values()) and all(x == 0 for x in overlaps.values())
    print(json.dumps({"ok": ok, "overlaps": overlaps, "splits": clean}, indent=2))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
