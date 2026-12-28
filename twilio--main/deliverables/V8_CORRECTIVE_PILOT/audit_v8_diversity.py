"""Honest diversity, semantic-template, replay-coverage & ZIP preflight audit
for SKYLINE_V8_CORRECTIVE_PILOT.zip (commit 0cbef87).
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ZIP_PATH = HERE / "SKYLINE_V8_CORRECTIVE_PILOT.zip"
OUT_JSON = HERE / "V8_SEMANTIC_DUPLICATION_REPORT.json"

_VARIANT_TAG_RE = re.compile(r"\s*\((?:variant|example|case|mix|ctx|h)\s+\d+\)\s*$", re.I)


def strip_tag(s: str) -> str:
    return _VARIANT_TAG_RE.sub("", (s or "").strip())


def skeleton(s: str) -> str:
    # Mask numbers and quoted strings to reveal structural template families
    t = strip_tag(s.lower())
    t = re.sub(r"\d+", "<N>", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def main() -> None:
    assert ZIP_PATH.exists(), f"Missing {ZIP_PATH}"
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        assert zf.testzip() is None, "ZIP CRC failed"
        names = zf.namelist()
        forbidden = [n for n in names if ".env" in n.lower() or "blind_holdout" in n.lower() or "private" in n.lower()]
        manifest = json.loads(zf.read("SHA256_MANIFEST.json").decode("utf-8"))
        sha_ok = {}
        for rel, exp_sha in manifest["files"].items():
            got = hashlib.sha256(zf.read(rel)).hexdigest()
            sha_ok[rel] = (got == exp_sha)

        trainer_src = zf.read("train_v8_corrective.py").decode("utf-8")
        ast.parse(trainer_src, filename="train_v8_corrective.py")
        nb = json.loads(zf.read("colab_v8_corrective_pilot.ipynb").decode("utf-8"))

        rows = [json.loads(l) for l in zf.read("datasets/v8_corrective_3000.jsonl").decode("utf-8").splitlines() if l.strip()]

    by_cat = defaultdict(list)
    unique_user_notag = set()
    unique_asst = set()
    unique_user_skel = set()
    tok_lens = []
    has_eos_or_content = 0
    bad_struct = 0

    for r in rows:
        msgs = r.get("messages") or []
        if not msgs or not any(m.get("role") == "assistant" and str(m.get("content") or "").strip() for m in msgs):
            bad_struct += 1
        u = " ".join(str(m.get("content") or "") for m in msgs if m.get("role") == "user")
        a = " ".join(str(m.get("content") or "") for m in msgs if m.get("role") == "assistant")
        if a.strip():
            has_eos_or_content += 1
        cat = r.get("category") or "unknown"
        by_cat[cat].append((u, a))
        unique_user_notag.add(strip_tag(u.lower()))
        unique_asst.add(a.strip())
        unique_user_skel.add(skeleton(u))
        tok_lens.append(len(json.dumps(r)) // 4)

    tok_lens.sort()
    cat_stats = {}
    for cat, pairs in sorted(by_cat.items()):
        u_notag = {strip_tag(u.lower()) for u, _ in pairs}
        a_uniq = {a.strip() for _, a in pairs}
        u_skel = {skeleton(u) for u, _ in pairs}
        cat_stats[cat] = {
            "rows": len(pairs),
            "unique_user_without_tag": len(u_notag),
            "unique_assistant_responses": len(a_uniq),
            "unique_user_skeletons": len(u_skel),
            "template_inflation_ratio": round(len(pairs) / max(1, len(u_notag)), 2),
        }

    report = {
        "zip_path": str(ZIP_PATH),
        "zip_bytes": ZIP_PATH.stat().st_size,
        "zip_crc_ok": True,
        "forbidden_files": forbidden,
        "sha256_verified": sha_ok,
        "trainer_ast_ok": True,
        "notebook_cells": len(nb["cells"]),
        "total_rows": len(rows),
        "bad_struct": bad_struct,
        "unique_user_without_variant_tag": len(unique_user_notag),
        "unique_assistant_responses": len(unique_asst),
        "unique_user_skeletons": len(unique_user_skel),
        "estimated_tokens": {
            "min": tok_lens[0],
            "p50": tok_lens[len(tok_lens) // 2],
            "p95": tok_lens[int(0.95 * (len(tok_lens) - 1))],
            "max": tok_lens[-1],
            "gt_2048": sum(1 for x in tok_lens if x > 2048),
        },
        "overlap_from_manifest": {
            "dev_overlap": manifest["dev_overlap"],
            "blind_1000_overlap": manifest["blind_1000_overlap"],
            "blind_200_overlap": manifest["blind_200_overlap"],
        },
        "category_diversity": cat_stats,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"TOTAL={len(rows)} | unique_user_notag={len(unique_user_notag)} | unique_asst={len(unique_asst)} | unique_skel={len(unique_user_skel)}")
    print(f"TOKENS: {report['estimated_tokens']}")
    print(f"SHA256_ALL_OK={all(sha_ok.values())} | FORBIDDEN={forbidden} | BAD_STRUCT={bad_struct}")
    for cat, st in cat_stats.items():
        print(f"  {cat}: rows={st['rows']} uniq_u_notag={st['unique_user_without_tag']} uniq_asst={st['unique_assistant_responses']} inflation={st['template_inflation_ratio']}x")


if __name__ == "__main__":
    main()
