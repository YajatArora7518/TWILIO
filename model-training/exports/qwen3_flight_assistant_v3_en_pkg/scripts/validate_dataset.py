"""Portable V3-EN Dataset Validator (schema, English-only, privacy, zero-overlap)."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

SECRET_RE = re.compile(r"AIza[0-9A-Za-z\-_]{20,}|sk-[0-9A-Za-z]{20,}|SERPAPI_API_KEY\s*=|\+91\d{10}")
DEVA_RE = re.compile(r"[\u0900-\u097F]")
HINGLISH_RE = re.compile(
    r"\b(kar do|dikhao|chahiye|sabse sasti|batao|kripya|mujhe|bhai|yaar|batayein|bhejo|kaunsi|kitne ki|jaana|waapas|wapas|nahi|hata do|chalega|shukriya|namaste|namaskar)\b",
    re.IGNORECASE,
)
ALLOWED_TOOLS = {"search_live_flights", "select_return_flights", "get_booking_options", "get_live_flight_status", "reset_flight_search"}


def validate_split(path: Path) -> tuple[dict, set[str]]:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    hashes = set()
    invalid = privacy = non_en = unspoken_cur = 0
    dt = dnt = 0
    cats = Counter()
    langs = Counter()
    for r in rows:
        ms = r.get("messages", [])
        blob = json.dumps(ms, ensure_ascii=False)
        hashes.add(hashlib.sha256(blob.encode("utf-8")).hexdigest())
        if SECRET_RE.search(blob):
            privacy += 1
        cats[r.get("category", "unknown")] += 1
        langs[r.get("language", "unknown")] += 1
        if r.get("language") != "en":
            non_en += 1
        for i, m in enumerate(ms):
            if i > 0 and m.get("role") in ("user", "assistant"):
                txt = str(m.get("content") or "")
                if DEVA_RE.search(txt) or HINGLISH_RE.search(txt):
                    non_en += 1
            if m.get("role") == "assistant":
                tcs = m.get("tool_calls") or []
                if i > 0 and ms[i - 1]["role"] == "user":
                    if tcs:
                        dt += 1
                    else:
                        dnt += 1
                for tc in tcs:
                    fn = tc.get("function", {}).get("name")
                    args = tc.get("function", {}).get("arguments")
                    if fn not in ALLOWED_TOOLS or not isinstance(args, dict):
                        invalid += 1
                    elif fn == "search_live_flights":
                        if "currency" in args:
                            u_prev = ms[i - 1]["content"] if i > 0 else ""
                            if str(args["currency"]).lower() not in u_prev.lower():
                                unspoken_cur += 1
    return {
        "file": path.name,
        "rows": len(rows),
        "invalid_rows": invalid,
        "privacy_hits": privacy,
        "non_english_hits": non_en,
        "unspoken_currency_labels": unspoken_cur,
        "user_decision_tool": dt,
        "user_decision_non_tool": dnt,
        "user_decision_tool_pct": round(dt / max(1, dt + dnt) * 100, 1),
        "user_decision_non_tool_pct": round(dnt / max(1, dt + dnt) * 100, 1),
        "languages": dict(sorted(langs.items())),
        "categories_count": len(cats),
        "categories": dict(sorted(cats.items())),
    }, hashes


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "datasets_v3_en"
    tr, htr = validate_split(root / "train/train.jsonl")
    va, hva = validate_split(root / "validation/val.jsonl")
    fr, hfr = validate_split(root / "holdout_fresh/holdout_fresh.jsonl")
    overlaps = {
        "train_val": len(htr & hva),
        "train_holdout": len(htr & hfr),
        "val_holdout": len(hva & hfr),
    }
    ok = (
        all(s["invalid_rows"] == 0 and s["privacy_hits"] == 0 and s["non_english_hits"] == 0 and s["unspoken_currency_labels"] == 0 and s["categories_count"] == 14 for s in (tr, va, fr))
        and all(v == 0 for v in overlaps.values())
    )
    rep = {"ok": ok, "overlaps": overlaps, "splits": {"train": tr, "validation": va, "holdout_fresh": fr}}
    print(json.dumps(rep, indent=2))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
