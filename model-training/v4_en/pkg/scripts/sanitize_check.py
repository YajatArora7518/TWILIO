"""Security & privacy sanitizer scan for the portable V3 training package."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

PATTERNS = {
    "gemini_key": re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    "openai_key": re.compile(r"sk-[0-9A-Za-z]{20,}"),
    "serpapi_val": re.compile(r"SERPAPI_API_KEY\s*=\s*[A-Za-z0-9]{10,}"),
    "twilio_sid": re.compile(r"\bAC[0-9a-f]{32}\b"),
    "indian_phone": re.compile(r"\+91\d{10}"),
    "local_user_path": re.compile(r"C:\\Users\\yajat", re.IGNORECASE),
    "raw_booking_token": re.compile(r"booking_token[\"']?\s*:\s*[\"'][^\"']{20,}"),
}


def scan(root: Path) -> dict:
    findings = []
    scanned = 0
    for f in sorted(root.rglob("*")):
        if not f.is_file() or f.name in ("sanitize_check.json",):
            continue
        rel = f.relative_to(root).as_posix()
        if f.name == ".env" or f.suffix.lower() in (".db", ".sqlite", ".pyc"):
            findings.append({"file": rel, "issue": "forbidden_file"})
            continue
        txt = f.read_text(encoding="utf-8", errors="ignore")
        scanned += 1
        for k, pat in PATTERNS.items():
            if pat.search(txt):
                findings.append({"file": rel, "issue": k})
    rep = {"files_scanned": scanned, "issues_found": len(findings), "findings": findings, "clean": len(findings) == 0}
    (root / "sanitize_check.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


if __name__ == "__main__":
    r = scan(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1])
    print(json.dumps(r, indent=2))
    if not r["clean"]:
        raise SystemExit(1)
