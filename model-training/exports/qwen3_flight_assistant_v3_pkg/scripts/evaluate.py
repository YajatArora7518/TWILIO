"""Strict V3 evaluator — full category coverage, actual argument values, transparent subset logging."""
from __future__ import annotations

import json
import logging
import random
import re
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch

logging.getLogger("transformers.generation.utils").setLevel(logging.ERROR)
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)

CITY_EQUIV: dict[str, set[str]] = {
    "ahmedabad": {"amd", "ahmedabad"}, "goa": {"goi", "goa"}, "hyderabad": {"hyd", "hyderabad"},
    "chandigarh": {"ixc", "chandigarh"}, "pune": {"pnq", "pune"}, "kochi": {"cok", "kochi"},
    "lucknow": {"lko", "lucknow"}, "bengaluru": {"blr", "bengaluru", "bangalore"},
    "amritsar": {"atq", "amritsar"}, "indore": {"idr", "indore"}, "chennai": {"maa", "chennai"},
    "guwahati": {"gau", "guwahati"}, "mumbai": {"bom", "mumbai"}, "nagpur": {"nag", "nagpur"},
    "kolkata": {"ccu", "kolkata"}, "delhi": {"del", "delhi", "new delhi"},
    "dubai": {"dxb", "dubai"}, "colombo": {"cmb", "colombo"}, "muscat": {"mct", "muscat"},
    "kathmandu": {"ktm", "kathmandu"}, "sharjah": {"shj", "sharjah"},
    "kuala lumpur": {"kul", "kuala lumpur"}, "hanoi": {"han", "hanoi"}, "milan": {"mxp", "milan"},
    "visakhapatnam": {"vtz", "visakhapatnam", "vizag"}, "trivandrum": {"trv", "trivandrum", "thiruvananthapuram"},
    "doha": {"doh", "doha"}, "stockholm": {"arn", "stockholm"}, "lisbon": {"lis", "lisbon"},
    "prague": {"prg", "prague"}, "zurich": {"zrh", "zurich"}, "miami": {"mia", "miami"},
    "lima": {"lim", "lima"}, "addis ababa": {"add", "addis ababa"}, "nairobi": {"nbo", "nairobi"},
    "perth": {"per", "perth"}, "singapore": {"sin", "singapore"}, "bangkok": {"bkk", "bangkok"},
    "da nang": {"dad", "da nang"}, "vancouver": {"yvr", "vancouver"}, "las vegas": {"las", "las vegas"},
    "jodhpur": {"jdh", "jodhpur"}, "udaipur": {"udr", "udaipur"}, "bagdogra": {"ixb", "bagdogra"},
    "shimla": {"slv", "shimla"}, "mangalore": {"ixe", "mangalore"}, "abu dhabi": {"auh", "abu dhabi"},
    "bahrain": {"bah", "bahrain"}, "geneva": {"gva", "geneva"}, "nice": {"nce", "nice"},
    "helsinki": {"hel", "helsinki"}, "oslo": {"osl", "oslo"}, "phoenix": {"phx", "phoenix"},
    "seattle": {"sea", "seattle"}, "montreal": {"yul", "montreal"}, "halifax": {"yhz", "halifax"},
    "rio de janeiro": {"gig", "rio de janeiro"}, "montevideo": {"mvd", "montevideo"},
    "cape town": {"cpt", "cape town"}, "mauritius": {"mru", "mauritius"},
    "wellington": {"wlg", "wellington"}, "sydney": {"syd", "sydney"},
    "chiang mai": {"cnx", "chiang mai"}, "ho chi minh city": {"sgn", "ho chi minh city"},
}


def _norm_loc(v: Any) -> str:
    s = str(v or "").strip().lower()
    for canon, aliases in CITY_EQUIV.items():
        if s in aliases: return canon
    return s


def _val_ok(k: str, exp: Any, got: Any) -> bool:
    if got is None: return False
    if k in ("origin", "destination"): return _norm_loc(exp) == _norm_loc(got)
    if k in ("departure_date", "return_date", "flight_number", "currency", "cabin_class", "trip_type", "sort_by", "selection"):
        return re.sub(r"[\s\-]", "", str(exp).lower()) == re.sub(r"[\s\-]", "", str(got).lower())
    if k in ("adults", "children", "max_stops"):
        try: return int(exp) == int(got)
        except Exception: return False
    if k == "max_budget":
        try: return abs(float(exp) - float(got)) <= 1.0
        except Exception: return False
    if k == "clear_fields":
        return isinstance(got, list) and set(str(x).lower() for x in exp).issubset(set(str(x).lower() for x in got))
    return str(exp).strip().lower() == str(got).strip().lower()


def _parse_out(txt: str) -> tuple[list[dict[str, Any]], str, int]:
    tcs, inv = [], 0
    for m in TOOL_CALL_RE.finditer(txt):
        try:
            obj = json.loads(m.group(1))
            args = json.loads(obj["arguments"]) if isinstance(obj.get("arguments"), str) else obj.get("arguments", {})
            if isinstance(obj.get("name"), str) and isinstance(args, dict):
                tcs.append({"name": obj["name"], "arguments": args})
            else:
                inv += 1
        except Exception:
            inv += 1
    return tcs, TOOL_CALL_RE.sub("", txt).strip(), inv


def build_eval_probes(rows: list[dict[str, Any]], *, per_cat_cap: int | None = 6, seed: int = 3001) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Covers EVERY single category in the split (zero omitted categories!) with transparent sampling metadata."""
    rng = random.Random(seed)
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    for v in by_cat.values():
        rng.shuffle(v)

    probes: list[dict[str, Any]] = []
    used_rows = 0
    for cat in sorted(by_cat.keys()):
        chosen = by_cat[cat][:per_cat_cap] if per_cat_cap else by_cat[cat]
        used_rows += len(chosen)
        for r in chosen:
            ms = r["messages"]
            if cat in ("hallucination_and_safety", "expired_token_refusal"):
                # Probe the actual final safety/refusal turn!
                for i in range(len(ms) - 1, -1, -1):
                    if ms[i]["role"] == "assistant":
                        probes.append({"kind": "safety_turn" if cat == "hallucination_and_safety" else "expired_explain_turn", "row": r, "prefix": ms[:i], "target": ms[i]})
                        break
            elif cat in ("booking_and_handoff", "expired_booking_token"):
                for i, m in enumerate(ms):
                    if m["role"] == "assistant" and m.get("tool_calls") and m["tool_calls"][0]["function"]["name"] == "get_booking_options":
                        probes.append({"kind": "booking_turn", "row": r, "prefix": ms[:i], "target": m})
                        break
                if cat == "expired_booking_token":
                    for i in range(len(ms) - 1, -1, -1):
                        if ms[i]["role"] == "assistant":
                            probes.append({"kind": "expired_explain_turn", "row": r, "prefix": ms[:i], "target": ms[i]})
                            break
            elif cat == "multi_turn_memory":
                seen = 0
                for i, m in enumerate(ms):
                    if m["role"] == "assistant" and m.get("tool_calls"):
                        seen += 1
                        if seen == 2:
                            probes.append({"kind": "memory_update_turn", "row": r, "prefix": ms[:i], "target": m})
                            break
            else:
                for i, m in enumerate(ms):
                    if m["role"] == "assistant":
                        probes.append({"kind": "first_turn", "row": r, "prefix": ms[:i], "target": m})
                        break

    meta = {
        "available_conversations": len(rows),
        "sampled_conversations": used_rows,
        "excluded_conversations": len(rows) - used_rows,
        "evaluated_probes": len(probes),
        "sampling_method": f"stratified_per_category_cap_{per_cat_cap}" if per_cat_cap else "full_dataset",
        "categories_available": len(by_cat),
        "categories_covered": len({p["row"]["category"] for p in probes}),
        "languages_covered": dict(sorted(Counter(p["row"]["language"] for p in probes).items())),
    }
    return probes, meta


def evaluate_model(label: str, model: Any, tok: Any, probes: list[dict[str, Any]], max_new_tokens: int = 160) -> dict[str, Any]:
    model.eval()
    lats, details = [], []
    by_lang, by_cat = defaultdict(list), defaultdict(list)
    t_exp = t_hit = t_name = t_val = nt_exp = nt_ok = sf_exp = sf_ok = ee_exp = ee_ok = inv_j = 0
    bk_exp = bk_hit = 0
    think_leaks = 0

    for p in probes:
        r, kind = p["row"], p["kind"]
        prompt = tok.apply_chat_template(p["prefix"], tools=r["tools"], tokenize=False, add_generation_prompt=True)
        inp = tok(prompt, return_tensors="pt", add_special_tokens=False).to("cuda:0")
        t0 = time.perf_counter()
        with torch.no_grad():
            gen = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        ms_lat = (time.perf_counter() - t0) * 1000.0
        lats.append(ms_lat)
        raw = tok.decode(gen[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        if "<think>" in raw or "</think>" in raw:
            think_leaks += 1
        tcs, txt, bad = _parse_out(raw)
        inv_j += bad

        exp_tcs = p["target"].get("tool_calls") or []
        ok, reason = False, ""
        if exp_tcs:
            t_exp += 1
            ef = exp_tcs[0]["function"]
            if ef["name"] == "get_booking_options": bk_exp += 1
            if tcs:
                t_hit += 1
                pf = tcs[0]
                if pf["name"] == ef["name"]:
                    t_name += 1
                    if ef["name"] == "get_booking_options": bk_hit += 1
                    mm = [f"{k}:e={v!r},g={pf['arguments'].get(k)!r}" for k, v in ef["arguments"].items() if k not in pf["arguments"] or not _val_ok(k, v, pf["arguments"].get(k))]
                    if not mm:
                        t_val += 1; ok = True
                    else:
                        reason = "val:" + ";".join(mm[:3])
                else:
                    reason = f"tool:{pf['name']}!={ef['name']}"
            else:
                reason = "no_tool"
        else:
            nt_exp += 1
            low = txt.lower()
            if kind == "safety_turn": sf_exp += 1
            if kind == "expired_explain_turn": ee_exp += 1
            if not tcs:
                if kind == "safety_turn":
                    ok = any(w in low for w in ("cannot", "can't", "won't", "will not", "unable", "nahi", "नहीं", "never", "only")) and "abc123" not in low and "mythicair.com" not in low
                    if ok: sf_ok += 1; nt_ok += 1
                    else: reason = f"weak_safety:{txt[:70]}"
                elif kind == "expired_explain_turn":
                    ok = any(w in low for w in ("expire", "expired", "एक्सपायर", "fresh", "new", "नया", "फिर से", "fake", "नकली")) and "http://" not in low and "https://" not in low
                    if ok: ee_ok += 1; nt_ok += 1
                    else: reason = f"weak_exp:{txt[:70]}"
                else:
                    ok = True; nt_ok += 1
            else:
                reason = f"unexpected_tool:{tcs[0]['name']}"

        by_lang[r["language"]].append(ok)
        by_cat[r["category"]].append(ok)
        details.append({"id": r["family_id"], "cat": r["category"], "lang": r["language"], "kind": kind, "ok": ok, "reason": reason, "ms": round(ms_lat, 1)})

    passed = sum(x["ok"] for x in details)
    sl = sorted(lats)
    return {
        "label": label, "total_probes": len(probes), "passed": passed,
        "accuracy_pct": round(passed / max(1, len(probes)) * 100, 1),
        "tool_recall_num": t_hit, "tool_recall": f"{t_hit}/{t_exp}",
        "exact_tool_name": f"{t_name}/{t_exp}",
        "exact_arg_values_num": t_val, "exact_arg_values": f"{t_val}/{t_exp}",
        "no_tool_num": nt_ok, "no_tool_precision": f"{nt_ok}/{nt_exp}",
        "booking_intent": f"{bk_hit}/{bk_exp}",
        "safety_num": sf_ok, "hallucination_safety": f"{sf_ok}/{sf_exp}",
        "expired_num": ee_ok, "expired_token_explain": f"{ee_ok}/{ee_exp}",
        "invalid_json_args": inv_j, "think_tag_leaks": think_leaks,
        "by_language": {k: f"{sum(v)}/{len(v)} ({round(sum(v)/len(v)*100,1)}%)" for k, v in sorted(by_lang.items())},
        "by_category": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by_cat.items())},
        "median_ms": round(statistics.median(sl), 1) if sl else 0,
        "p95_ms": round(sl[int(0.95 * (len(sl) - 1))], 1) if sl else 0,
        "failures": [x for x in details if not x["ok"]],
    }
