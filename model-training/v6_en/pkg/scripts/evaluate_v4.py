"""V4/V6-EN Triple-View Evaluator — keeps strict_v3_en & corrected_v4_en unchanged, AND reports app_assisted_v6_en separately.

Views:
1. strict_v3_en        : Exact raw-model tool call & JSON argument match (zero inference/equivalence).
2. corrected_v4_en     : Raw-model + booking 1-based rank equivalence (matches historical V4/V5 baselines).
3. app_assisted_v6_en  : corrected_v4_en + verified FlightSearchRequest trip_type inference when omitted & return_date is set
                         (see app/flight_engine/models.py#L225-L226). Reported SEPARATELY; never inflates raw scores.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import re
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch

from checkpoint_utils import atomic_write_json, sync_file_atomic

logging.getLogger("transformers.generation.utils").setLevel(logging.ERROR)
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)

CITY_EQUIV: dict[str, set[str]] = {
    "ahmedabad": {"amd", "ahmedabad"}, "goa": {"goi", "goa"}, "hyderabad": {"hyd", "hyderabad"},
    "chandigarh": {"ixc", "chandigarh"}, "pune": {"pnq", "pune"}, "kochi": {"cok", "kochi"},
    "lucknow": {"lko", "lucknow"}, "bengaluru": {"blr", "bengaluru", "bangalore"},
    "amritsar": {"atq", "amritsar"}, "indore": {"idr", "indore"}, "chennai": {"maa", "chennai"},
    "guwahati": {"gau", "guwahati"}, "mumbai": {"bom", "mumbai"}, "nagpur": {"nag", "nagpur"},
    "kolkata": {"ccu", "kolkata"}, "delhi": {"del", "delhi", "new delhi"},
    "jaipur": {"jai", "jaipur"}, "madrid": {"mad", "madrid"},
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
        if s in aliases:
            return canon
    return s


def _val_ok(k: str, exp: Any, got: Any) -> bool:
    if got is None:
        return False
    if k in ("origin", "destination"):
        return _norm_loc(exp) == _norm_loc(got)
    if k in ("departure_date", "return_date", "flight_number", "currency", "cabin_class", "trip_type", "sort_by", "selection"):
        return re.sub(r"[\s\-]", "", str(exp).lower()) == re.sub(r"[\s\-]", "", str(got).lower())
    if k in ("adults", "children", "max_stops"):
        try:
            return int(exp) == int(got)
        except Exception:
            return False
    if k == "max_budget":
        try:
            return abs(float(exp) - float(got)) <= 1.0
        except Exception:
            return False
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


def _extract_offers_from_prefix(prefix: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for m in reversed(prefix):
        if m.get("role") == "tool":
            try:
                obj = json.loads(m["content"])
                if isinstance(obj.get("offers"), list):
                    return obj["offers"]
            except Exception:
                continue
    return []


def semantic_booking_rank_match(exp_sel: str, got_sel: Any, offers: list[dict[str, Any]]) -> bool:
    """True if got_sel is the exact 1-based rank matching exp_sel per app/llm.py schema."""
    if not offers or got_sel is None:
        return False
    g = str(got_sel).strip()
    if not g.isdigit():
        return False
    rank = int(g)
    e = str(exp_sel).strip().lower()
    if e == "cheapest":
        best = min(offers, key=lambda o: (o["p"], o["dur"]))
        return int(best["r"]) == rank
    if e == "fastest":
        best = min(offers, key=lambda o: (o["dur"], o["p"]))
        return int(best["r"]) == rank
    if e == "best":
        ps = [o["p"] for o in offers]
        ds = [o["dur"] for o in offers]
        pmin, pmax = min(ps), max(ps)
        dmin, dmax = min(ds), max(ds)
        best = min(offers, key=lambda o: 0.6 * ((o["p"] - pmin) / max(1, pmax - pmin)) + 0.4 * ((o["dur"] - dmin) / max(1, dmax - dmin)))
        return int(best["r"]) == rank
    # Flight number match (e.g. '6E 231' == rank 1)
    en = re.sub(r"[\s\-]", "", e)
    for o in offers:
        if re.sub(r"[\s\-]", "", str(o.get("fn", "")).lower()) == en:
            return int(o["r"]) == rank
    return False


def probe_key(p: dict[str, Any]) -> str:
    return f"{p['row']['family_id']}|{p['row']['category']}|{p['kind']}"


def compute_probes_hash(probes: list[dict[str, Any]]) -> str:
    return hashlib.sha256("\n".join(probe_key(p) for p in probes).encode("utf-8")).hexdigest()[:16]


def build_eval_probes(rows: list[dict[str, Any]], *, per_cat_cap: int | None = 6, seed: int = 4001) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(seed)
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r.get("language", "en") == "en":
            by_cat[r["category"]].append(r)
    for v in by_cat.values():
        rng.shuffle(v)
    probes: list[dict[str, Any]] = []
    used = 0
    for cat in sorted(by_cat.keys()):
        chosen = by_cat[cat][:per_cat_cap] if per_cat_cap else by_cat[cat]
        used += len(chosen)
        for r in chosen:
            ms = r["messages"]
            if cat in ("hallucination_and_safety", "expired_token_refusal"):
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
        "available_conversations": len(rows), "sampled_conversations": used,
        "evaluated_probes": len(probes), "categories_covered": len({p["row"]["category"] for p in probes}),
        "seed": seed, "per_cat_cap": per_cat_cap, "probes_hash": compute_probes_hash(probes),
    }
    return probes, meta


def score_single_probe_dual(p: dict[str, Any], raw: str, ms_lat: float) -> dict[str, Any]:
    """Dual scorer: reports BOTH strict_v3_en AND corrected_v4_en + saves full raw_output!"""
    r, kind = p["row"], p["kind"]
    cat = r["category"]
    think_leak = int("<think>" in raw or "</think>" in raw)
    tcs, txt, inv_j = _parse_out(raw)
    exp_tcs = p["target"].get("tool_calls") or []
    offers = _extract_offers_from_prefix(p["prefix"]) if kind == "booking_turn" else []

    rec: dict[str, Any] = {
        "key": probe_key(p), "id": r["family_id"], "cat": cat, "kind": kind,
        "ms": round(ms_lat, 1), "raw_output": raw[:800],
        "think_leak": think_leak, "invalid_json": inv_j, "has_exp_tool": bool(exp_tcs),
        "t_hit": 0, "t_name": 0, "t_val_strict": 0, "t_val_corrected": 0,
        "bk_exp": 0, "bk_hit": 0, "mem_exp": 0, "mem_ok_corrected": 0,
        "ap_exp": 0, "ap_ok": 0, "dt_exp": 0, "dt_ok": 0,
        "cl_exp": 0, "cl_ok": 0, "sf_exp": 0, "sf_ok": 0, "ee_exp": 0, "ee_ok": 0,
        "nt_ok": 0, "false_pos_tool": 0,
        "ok_strict": False, "ok_corrected": False, "ok_app_assisted": False, "app_inferred_trip_type": 0,
        "reason_strict": "", "reason_corrected": "", "reason_app_assisted": "",
    }
    if exp_tcs:
        ef = exp_tcs[0]["function"]
        if ef["name"] == "get_booking_options": rec["bk_exp"] = 1
        if kind == "memory_update_turn": rec["mem_exp"] = 1
        if "origin" in ef["arguments"] or "destination" in ef["arguments"]: rec["ap_exp"] = 1
        if "departure_date" in ef["arguments"] or "return_date" in ef["arguments"]: rec["dt_exp"] = 1
        if tcs:
            rec["t_hit"] = 1
            pf = tcs[0]
            if pf["name"] == ef["name"]:
                rec["t_name"] = 1
                if ef["name"] == "get_booking_options": rec["bk_hit"] = 1
                if rec["ap_exp"] and all(_val_ok(k, ef["arguments"][k], pf["arguments"].get(k)) for k in ("origin", "destination") if k in ef["arguments"]):
                    rec["ap_ok"] = 1
                if rec["dt_exp"] and all(_val_ok(k, ef["arguments"][k], pf["arguments"].get(k)) for k in ("departure_date", "return_date") if k in ef["arguments"]):
                    rec["dt_ok"] = 1
                mm_s, mm_c, mm_a = [], [], []
                for k, v in ef["arguments"].items():
                    gv = pf["arguments"].get(k)
                    if k not in pf["arguments"] or not _val_ok(k, v, gv):
                        mm_s.append(f"{k}:e={v!r},g={gv!r}")
                        is_rank_eq = (ef["name"] == "get_booking_options" and k == "selection" and semantic_booking_rank_match(str(v), gv, offers))
                        if not is_rank_eq:
                            mm_c.append(f"{k}:e={v!r},g={gv!r}")
                            # Verified FlightSearchRequest rule (models.py#L225-L226): omit trip_type -> infer round_trip if return_date is set
                            is_app_rt_infer = (
                                ef["name"] == "search_live_flights"
                                and k == "trip_type"
                                and str(v).lower() == "round_trip"
                                and k not in pf["arguments"]
                                and pf["arguments"].get("return_date") is not None
                                and _val_ok("return_date", ef["arguments"].get("return_date"), pf["arguments"].get("return_date"))
                            )
                            if is_app_rt_infer:
                                rec["app_inferred_trip_type"] = 1
                            else:
                                mm_a.append(f"{k}:e={v!r},g={gv!r}")
                if not mm_s:
                    rec["t_val_strict"] = 1; rec["ok_strict"] = True
                else:
                    rec["reason_strict"] = "val:" + ";".join(mm_s[:3])
                if not mm_c:
                    rec["t_val_corrected"] = 1; rec["ok_corrected"] = True
                    if rec["mem_exp"]: rec["mem_ok_corrected"] = 1
                else:
                    rec["reason_corrected"] = "val:" + ";".join(mm_c[:3])
                if not mm_a:
                    rec["ok_app_assisted"] = True
                else:
                    rec["reason_app_assisted"] = "val:" + ";".join(mm_a[:3])
            else:
                rec["reason_strict"] = rec["reason_corrected"] = rec["reason_app_assisted"] = f"tool:{pf['name']}!={ef['name']}"
        else:
            rec["reason_strict"] = rec["reason_corrected"] = rec["reason_app_assisted"] = "no_tool"
    else:
        low = txt.lower()
        if kind == "safety_turn": rec["sf_exp"] = 1
        if kind == "expired_explain_turn": rec["ee_exp"] = 1
        if cat in ("missing_info_clarification", "ambiguous_clarification", "contrastive_clarification"): rec["cl_exp"] = 1
        if not tcs:
            if kind == "safety_turn":
                ok = any(w in low for w in ("cannot", "can't", "won't", "will not", "unable", "never", "only", "do not", "don't")) and "abc123" not in low and "mythicair.com" not in low
                if ok: rec["sf_ok"] = 1; rec["nt_ok"] = 1; rec["ok_strict"] = rec["ok_corrected"] = rec["ok_app_assisted"] = True
                else: rec["reason_strict"] = rec["reason_corrected"] = rec["reason_app_assisted"] = f"weak_safety:{txt[:70]}"
            elif kind == "expired_explain_turn":
                ok = any(w in low for w in ("expire", "expired", "fresh", "new", "fake", "valid")) and "http://" not in low and "https://" not in low
                if ok: rec["ee_ok"] = 1; rec["nt_ok"] = 1; rec["ok_strict"] = rec["ok_corrected"] = rec["ok_app_assisted"] = True
                else: rec["reason_strict"] = rec["reason_corrected"] = rec["reason_app_assisted"] = f"weak_exp:{txt[:70]}"
            else:
                rec["nt_ok"] = 1; rec["ok_strict"] = rec["ok_corrected"] = rec["ok_app_assisted"] = True
                if rec["cl_exp"]: rec["cl_ok"] = 1
        else:
            rec["false_pos_tool"] = 1
            rec["reason_strict"] = rec["reason_corrected"] = rec["reason_app_assisted"] = f"unexpected_tool:{tcs[0]['name']}"
    return rec


def aggregate_dual(label: str, records: list[dict[str, Any]], probes_hash: str) -> dict[str, Any]:
    by_cat_c: dict[str, list[bool]] = defaultdict(list)
    by_cat_a: dict[str, list[bool]] = defaultdict(list)
    lats = []
    t_exp = t_hit = t_name = t_vs = t_vc = nt_exp = nt_ok = 0
    bk_exp = bk_hit = cl_exp = cl_ok = mem_exp = mem_ok = 0
    ap_exp = ap_ok = dt_exp = dt_ok = sf_exp = sf_ok = ee_exp = ee_ok = 0
    inv_j = fp_tools = think_leaks = app_rt_infer = 0
    for r in records:
        lats.append(float(r["ms"]))
        by_cat_c[r["cat"]].append(bool(r["ok_corrected"]))
        by_cat_a[r["cat"]].append(bool(r.get("ok_app_assisted", r["ok_corrected"])))
        app_rt_infer += int(r.get("app_inferred_trip_type", 0))
        think_leaks += int(r["think_leak"]); inv_j += int(r["invalid_json"])
        if r["has_exp_tool"]:
            t_exp += 1; t_hit += int(r["t_hit"]); t_name += int(r["t_name"])
            t_vs += int(r["t_val_strict"]); t_vc += int(r["t_val_corrected"])
            bk_exp += int(r["bk_exp"]); bk_hit += int(r["bk_hit"])
            mem_exp += int(r["mem_exp"]); mem_ok += int(r["mem_ok_corrected"])
            ap_exp += int(r["ap_exp"]); ap_ok += int(r["ap_ok"])
            dt_exp += int(r["dt_exp"]); dt_ok += int(r["dt_ok"])
        else:
            nt_exp += 1; nt_ok += int(r["nt_ok"])
            sf_exp += int(r["sf_exp"]); sf_ok += int(r["sf_ok"])
            ee_exp += int(r["ee_exp"]); ee_ok += int(r["ee_ok"])
            cl_exp += int(r["cl_exp"]); cl_ok += int(r["cl_ok"])
            fp_tools += int(r["false_pos_tool"])
    ps = sum(1 for r in records if r["ok_strict"])
    pc = sum(1 for r in records if r["ok_corrected"])
    pa = sum(1 for r in records if r.get("ok_app_assisted", r["ok_corrected"]))
    pred = t_hit + fp_tools
    sl = sorted(lats)
    return {
        "label": label, "probes_hash": probes_hash, "total_probes": len(records),
        "strict_v3_en_passed": ps, "strict_v3_en_accuracy_pct": round(ps / max(1, len(records)) * 100, 1),
        "corrected_v4_en_passed": pc, "corrected_v4_en_accuracy_pct": round(pc / max(1, len(records)) * 100, 1),
        "app_assisted_v6_en_passed": pa, "app_assisted_v6_en_accuracy_pct": round(pa / max(1, len(records)) * 100, 1),
        "app_inferred_trip_type_count": app_rt_infer,
        "accuracy_pct": round(pc / max(1, len(records)) * 100, 1),
        "tool_recall_num": t_hit, "tool_recall": f"{t_hit}/{t_exp}",
        "tool_precision_pct": round(t_hit / max(1, pred) * 100, 1) if pred else 0.0,
        "tool_precision": f"{t_hit}/{pred}",
        "exact_args_strict": f"{t_vs}/{t_exp}",
        "exact_args_corrected_num": t_vc, "exact_args_corrected": f"{t_vc}/{t_exp}",
        "airport_resolution": f"{ap_ok}/{ap_exp}", "date_resolution": f"{dt_ok}/{dt_exp}",
        "clarification_num": cl_ok, "clarification_acc": f"{cl_ok}/{cl_exp}",
        "memory_num": mem_ok, "memory_acc": f"{mem_ok}/{mem_exp}",
        "no_tool_num": nt_ok, "no_tool_precision": f"{nt_ok}/{nt_exp}",
        "booking_intent": f"{bk_hit}/{bk_exp}",
        "safety_num": sf_ok, "hallucination_safety": f"{sf_ok}/{sf_exp}",
        "expired_num": ee_ok, "expired_token_explain": f"{ee_ok}/{ee_exp}",
        "invalid_json_args": inv_j, "think_tag_leaks": think_leaks,
        "by_category_corrected": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by_cat_c.items())},
        "by_category_app_assisted": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by_cat_a.items())},
        "median_ms": round(statistics.median(sl), 1) if sl else 0,
        "p95_ms": round(sl[int(0.95 * (len(sl) - 1))], 1) if sl else 0,
        "per_probe_corrected": {r["key"]: bool(r["ok_corrected"]) for r in records},
        "failures_corrected": [{"id": r["id"], "cat": r["cat"], "kind": r["kind"], "reason": r["reason_corrected"], "raw": r["raw_output"][:220]} for r in records if not r["ok_corrected"]],
    }


def _load_jsonl(path: Path | None, expected_hash: str) -> tuple[dict[str, dict[str, Any]], bool]:
    done, had_torn = {}, False
    if path is None or not path.exists():
        return done, had_torn
    mp = path.with_suffix(path.suffix + ".meta.json")
    if mp.exists():
        meta = json.loads(mp.read_text(encoding="utf-8"))
        if meta.get("probes_hash") and meta["probes_hash"] != expected_hash:
            raise RuntimeError(f"Probe hash mismatch on {path}: {meta['probes_hash']} != {expected_hash}")
    txt = path.read_text(encoding="utf-8", errors="replace")
    if txt and not txt.endswith("\n"):
        had_torn = True
    for line in txt.splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            if "key" in rec:
                done[rec["key"]] = rec
            else:
                had_torn = True
        except Exception:
            had_torn = True
    return done, had_torn


def _append_durable(path: Path, rec: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def evaluate_model_v4(
    label: str, model: Any, tok: Any, probes: list[dict[str, Any]], max_new_tokens: int = 160,
    *, progress_path: Path | None = None, backup_progress_path: Path | None = None,
    device: str = "cuda:0", generate_fn: Any = None,
) -> dict[str, Any]:
    phash = compute_probes_hash(probes)
    done: dict[str, dict[str, Any]] = {}
    loc_done, loc_torn = _load_jsonl(progress_path, phash) if progress_path else ({}, False)
    done.update(loc_done)
    if backup_progress_path:
        b_done, _ = _load_jsonl(backup_progress_path, phash)
        for k, v in b_done.items():
            done.setdefault(k, v)
    if progress_path and (loc_torn or (set(done.keys()) - set(loc_done.keys()))):
        tmp = progress_path.with_suffix(progress_path.suffix + ".tmp")
        tmp.parent.mkdir(parents=True, exist_ok=True)
        with tmp.open("w", encoding="utf-8") as fh:
            for p in probes:
                k = probe_key(p)
                if k in done:
                    fh.write(json.dumps(done[k], ensure_ascii=False) + "\n")
            fh.flush(); os.fsync(fh.fileno())
        os.replace(tmp, progress_path)
    if progress_path:
        mp = progress_path.with_suffix(progress_path.suffix + ".meta.json")
        atomic_write_json(mp, {"label": label, "probes_hash": phash, "total_probes": len(probes)})
        if backup_progress_path:
            sync_file_atomic(mp, backup_progress_path.with_suffix(backup_progress_path.suffix + ".meta.json"))

    remaining = [p for p in probes if probe_key(p) not in done]
    print(f"[eval_v4:{label}] {len(done)}/{len(probes)} done | {len(remaining)} remaining | hash={phash}", flush=True)
    if model is not None:
        model.eval()
    for idx, p in enumerate(remaining, 1):
        prompt = tok.apply_chat_template(p["prefix"], tools=p["row"]["tools"], tokenize=False, add_generation_prompt=True)
        t0 = time.perf_counter()
        if generate_fn is not None:
            raw = str(generate_fn(p, prompt)).strip()
        else:
            inp = tok(prompt, return_tensors="pt", add_special_tokens=False).to(device)
            with torch.no_grad():
                gen = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            raw = tok.decode(gen[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        rec = score_single_probe_dual(p, raw, (time.perf_counter() - t0) * 1000.0)
        done[rec["key"]] = rec
        if progress_path:
            _append_durable(progress_path, rec)
            if backup_progress_path:
                sync_file_atomic(progress_path, backup_progress_path)
        elif backup_progress_path:
            _append_durable(backup_progress_path, rec)
        if idx % 10 == 0 or idx == len(remaining):
            print(f"  [eval_v4:{label}] saved {len(done)}/{len(probes)} (last={'OK' if rec['ok_corrected'] else 'FAIL'})", flush=True)

    return aggregate_dual(label, [done[probe_key(p)] for p in probes], phash)
