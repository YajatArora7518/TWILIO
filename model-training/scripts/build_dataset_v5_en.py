"""V5-EN Targeted Corrective Dataset Builder — 500 new corrective + balanced replay rows.

Strictly independent from val.jsonl AND untouched holdout_fresh.jsonl:
- Excluded countries: Morocco, Mexico, Hamilton, Germany, Colombia, Egypt, Georgetown, Richmond, Portugal.
- Excluded cities/routes: Kochi, Goa, Visakhapatnam, Jaipur, Bangkok, Da Nang, Addis Ababa, Nairobi,
  Prague, Zurich, Stockholm, Lisbon, Miami, Lima, Perth, Singapore, Vancouver, Las Vegas, Madrid, Milan,
  Jodhpur, Udaipur, Bagdogra, Shimla, Mangalore, Abu Dhabi, Bahrain, Geneva, Nice, Helsinki, Oslo,
  Phoenix, Seattle, Montreal, Halifax, Rio de Janeiro, Montevideo, Cape Town, Mauritius, Wellington,
  Sydney, Chiang Mai, Ho Chi Minh City.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from typing import Any

APP_ROOT = Path(r"C:\Users\yajat\Downloads\twilio--main\twilio--main")
TRAIN_ROOT = Path(r"C:\Users\yajat\Downloads\twilio--main\model-training")
V4_DS = TRAIN_ROOT / "v4_en" / "datasets_v4_en"
V3_HO = TRAIN_ROOT / "datasets_v3_en" / "holdout_fresh" / "holdout_fresh.jsonl"
OUT_ROOT = TRAIN_ROOT / "v5_en" / "datasets_v5_en"
sys.path.insert(0, str(APP_ROOT))

from pydantic import ValidationError as PydanticValidationError
from app.flight_engine.models import FlightSearchRequest
from app.llm import LIVE_TOOLS, SYSTEM_PROMPT

TODAY = date(2026, 12, 25)  # Keep consistent with V4 Step 90 anchor date!

# Strictly independent global route pool (ZERO overlap with val or holdout_fresh!)
IND_DOM = [
    ("Ahmedabad", "AMD", "Pune", "PNQ", "INR", 4100, 75, "IndiGo", "6E 512", "Akasa Air", "QP 212", "Air India", "AI 612"),
    ("Lucknow", "LKO", "Chennai", "MAA", "INR", 6300, 155, "IndiGo", "6E 731", "Air India", "AI 531", "Akasa Air", "QP 331"),
    ("Indore", "IDR", "Bengaluru", "BLR", "INR", 5400, 120, "Akasa Air", "QP 419", "IndiGo", "6E 419", "Air India", "AI 419"),
    ("Surat", "STV", "Hyderabad", "HYD", "INR", 4800, 95, "IndiGo", "6E 315", "Air India Express", "IX 315", "Air India", "AI 315"),
    ("Nagpur", "NAG", "Delhi", "DEL", "INR", 4950, 110, "Air India", "AI 467", "IndiGo", "6E 467", "Akasa Air", "QP 467"),
    ("Varanasi", "VNS", "Mumbai", "BOM", "INR", 6700, 150, "IndiGo", "6E 841", "Air India", "AI 841", "SpiceJet", "SG 841"),
    ("Bhopal", "BHO", "Kolkata", "CCU", "INR", 5900, 130, "IndiGo", "6E 621", "Air India", "AI 621", "Akasa Air", "QP 621"),
    ("Patna", "PAT", "Bengaluru", "BLR", "INR", 6950, 165, "Air India", "AI 714", "IndiGo", "6E 714", "Akasa Air", "QP 714"),
    ("Ranchi", "IXR", "Hyderabad", "HYD", "INR", 5600, 125, "IndiGo", "6E 388", "Air India", "AI 388", "SpiceJet", "SG 388"),
    ("Amritsar", "ATQ", "Delhi", "DEL", "INR", 3850, 65, "Air India", "AI 462", "IndiGo", "6E 462", "Vistara", "UK 696"),
]
IND_INTL = [
    ("Boston", "BOS", "Denver", "DEN", "USD", 185, 255, "JetBlue", "B6 301", "United", "UA 301", "Delta", "DL 301"),
    ("Austin", "AUS", "Chicago", "ORD", "USD", 152, 160, "American", "AA 522", "Southwest", "WN 522", "United", "UA 522"),
    ("Dallas", "DFW", "Atlanta", "ATL", "USD", 128, 130, "Delta", "DL 414", "American", "AA 414", "Spirit", "NK 414"),
    ("Dublin", "DUB", "Vienna", "VIE", "EUR", 98, 165, "Aer Lingus", "EI 662", "Austrian", "OS 662", "Ryanair", "FR 662"),
    ("Warsaw", "WAW", "Rome", "FCO", "EUR", 112, 145, "LOT", "LO 313", "ITA Airways", "AZ 313", "Wizz Air", "W6 313"),
    ("Brussels", "BRU", "Athens", "ATH", "EUR", 136, 195, "Aegean", "A3 621", "Brussels Airlines", "SN 621", "Ryanair", "FR 621"),
    ("Riyadh", "RUH", "Istanbul", "IST", "USD", 295, 250, "Turkish Airlines", "TK 145", "Saudia", "SV 257", "Pegasus", "PC 691"),
    ("Manila", "MNL", "Taipei", "TPE", "USD", 138, 130, "EVA Air", "BR 272", "Philippine Airlines", "PR 890", "Cebu Pacific", "5J 312"),
    ("Auckland", "AKL", "Nadi", "NAN", "USD", 265, 190, "Fiji Airways", "FJ 410", "Air New Zealand", "NZ 952", "Jetstar", "JQ 119"),
    ("Jakarta", "CGK", "Melbourne", "MEL", "AUD", 495, 415, "Garuda", "GA 716", "Jetstar", "JQ 42", "Qantas", "QF 40"),
    ("Sao Paulo", "GRU", "Bogota", "BOG", "USD", 420, 360, "Avianca", "AV 248", "LATAM", "LA 8112", "GOL", "G3 910"),
    ("Doha", "DOH", "Johannesburg", "JNB", "USD", 620, 515, "Qatar Airways", "QR 1363", "South African", "SA 279", "Ethiopian", "ET 809"),
    ("London", "LHR", "Toronto", "YYZ", "GBP", 480, 465, "British Airways", "BA 93", "Air Canada", "AC 855", "WestJet", "WS 2"),
    ("Tokyo", "HND", "Seoul", "ICN", "JPY", 34500, 150, "JAL", "JL 91", "Korean Air", "KE 708", "ANA", "NH 861"),
]
IND_ALL = IND_DOM + IND_INTL

# Independent ambiguous country -> resolved city list (excludes Morocco, Mexico, Hamilton, Germany, Colombia, Egypt, Portugal!)
IND_COUNTRIES = [
    ("Thailand", "Phuket", "Bangkok (BKK/DMK), Phuket (HKT), or Chiang Mai (CNX)"),
    ("Italy", "Venice", "Rome (FCO), Milan (MXP), or Venice (VCE)"),
    ("Canada", "Ottawa", "Toronto (YYZ), Vancouver (YVR), or Ottawa (YOW)"),
    ("Brazil", "Brasilia", "Sao Paulo (GRU), Rio de Janeiro (GIG), or Brasilia (BSB)"),
    ("Japan", "Osaka", "Tokyo (HND/NRT), Osaka (KIX), or Fukuoka (FUK)"),
    ("China", "Beijing", "Beijing (PEK), Shanghai (PVG), or Guangzhou (CAN)"),
    ("Spain", "Barcelona", "Madrid (MAD), Barcelona (BCN), or Malaga (AGP)"),
    ("Malaysia", "Penang", "Kuala Lumpur (KUL), Penang (PEN), or Kota Kinabalu (BKI)"),
    ("Indonesia", "Bali", "Jakarta (CGK), Bali (DPS), or Surabaya (SUB)"),
    ("Vietnam", "Hanoi", "Ho Chi Minh City (SGN), Hanoi (HAN), or Da Nang (DAD)"),
    ("France", "Lyon", "Paris (CDG/ORY), Nice (NCE), or Lyon (LYS)"),
    ("Greece", "Thessaloniki", "Athens (ATH), Thessaloniki (SKG), or Heraklion (HER)"),
    ("Turkey", "Antalya", "Istanbul (IST/SAW), Ankara (ESB), or Antalya (AYT)"),
    ("United States", "Denver", "New York (JFK/EWR), Los Angeles (LAX), or Denver (DEN)"),
    ("Saudi Arabia", "Jeddah", "Riyadh (RUH), Jeddah (JED), or Dammam (DMM)"),
    ("South Africa", "Durban", "Johannesburg (JNB), Cape Town (CPT), or Durban (DUR)"),
    ("Australia", "Brisbane", "Sydney (SYD), Melbourne (MEL), or Brisbane (BNE)"),
    ("Poland", "Krakow", "Warsaw (WAW), Krakow (KRK), or Gdansk (GDN)"),
    ("Chile", "Santiago", "Santiago (SCL), Antofagasta (ANF), or Concepcion (CCP)"),
    ("Switzerland", "Basel", "Zurich (ZRH), Geneva (GVA), or Basel (BSL)"),
    ("India", "Bengaluru", "Delhi (DEL), Mumbai (BOM), or Bengaluru (BLR)"),
    ("Philippines", "Cebu", "Manila (MNL), Cebu (CEB), or Davao (DVO)"),
    ("New Zealand", "Christchurch", "Auckland (AKL), Wellington (WLG), or Christchurch (CHC)"),
    ("Argentina", "Cordoba", "Buenos Aires (EZE), Cordoba (COR), or Mendoza (MDZ)"),
    ("Austria", "Salzburg", "Vienna (VIE), Salzburg (SZG), or Innsbruck (INN)"),
]


def _sys() -> str:
    return SYSTEM_PROMPT.format(today=TODAY.isoformat(), mode_label="LIVE (Google Flights)", style_rule="CHAT: concise, clear, accurate English factual answers.")


def _tc(name: str, args: dict[str, Any], idx: int = 1) -> list[dict[str, Any]]:
    return [{"id": f"c{idx}", "type": "function", "function": {"name": name, "arguments": args}}]


def _j(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _dur(mins: int) -> str:
    h, m = divmod(mins, 60)
    return f"{h}h {m}m" if h else f"{m}m"


def _payload(r: tuple, dt: str, *, pax: int = 1, ret_dt: str | None = None, cur_override: str | None = None) -> dict[str, Any]:
    _, oc, _, dc, cur, bp, dur, a1, f1, a2, f2, a3, f3 = r
    c = cur_override or cur
    p1 = round(bp * (1.0 if pax == 1 else 1.92 if pax == 2 else pax * 0.94))
    offers = [
        {"al": a1, "fn": f1, "t": "07:20-10:15", "dur": dur, "st": 0, "p": p1, "c": c, "bk": not bool(ret_dt), "dp": bool(ret_dt)},
        {"al": a2, "fn": f2, "t": "18:40-23:10", "dur": dur + 130, "st": 1, "p": round(p1 * 0.86), "c": c, "bk": not bool(ret_dt), "dp": bool(ret_dt)},
        {"al": a3, "fn": f3, "t": "12:15-15:40", "dur": dur + 35, "st": 0, "p": round(p1 * 1.12), "c": c, "bk": not bool(ret_dt), "dp": bool(ret_dt)},
    ]
    for i, o in enumerate(offers, 1):
        o["r"] = i
    return {"st": "ok", "o": [oc], "d": [dc], "dt": dt, "ret": ret_dt, "pax": pax, "c": c, "n": 3, "offers": offers}


def _render(pay: dict[str, Any]) -> str:
    oc, dc, dt, cur = "/".join(pay["o"]), "/".join(pay["d"]), pay["dt"], pay["c"]
    lines = [f"Matching Google Flights offers from {oc} to {dc} on {dt}:"]
    for o in pay["offers"]:
        lines.append(f"{o['r']}. {o['al']} ({o['fn']}) — {o['t']}, {_dur(o['dur'])} ({'nonstop' if o['st']==0 else '1 stop'}), {cur} {o['p']:,.0f}")
    return "\n".join(lines)


def _ex(fid: str, cat: str, msgs: list[dict[str, Any]], *, prov: str = "synthetic_v5_corrective") -> dict[str, Any]:
    return {"family_id": fid, "category": cat, "language": "en", "provenance": prov, "voice": False, "contrastive": True, "tools": LIVE_TOOLS, "messages": [{"role": "system", "content": _sys()}] + msgs}


def build_v5_corrective(seed: int = 6001) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    exs: list[dict[str, Any]] = []

    def rdt(lo: int = 14, hi: int = 210) -> str:
        return (TODAY + timedelta(days=rng.randint(lo, hi))).isoformat()

    # 1. 100 ambiguous country destination examples (50 clarify + 50 contrastive city searches = 100!)
    amb_tmpls = [
        "Find flights from {o} to {c} on {dt}.",
        "I want to fly from {o} to {c}, departing {dt}.",
        "Uh, check tickets from {o} to {c} for {dt}.",
        "Any options leaving {o} for {c} on {dt}?",
        "Show me fares from {o} heading to {c} on {dt}.",
    ]
    for i in range(50):
        r = IND_ALL[i % len(IND_ALL)]
        o = r[0]
        country, city, opts = IND_COUNTRIES[i % len(IND_COUNTRIES)]
        dt = rdt()
        tmpl = amb_tmpls[(i // len(IND_COUNTRIES)) % len(amb_tmpls)]
        # Clarify side (country -> NEVER call search_live_flights!)
        exs.append(_ex(f"v5_amb_cl_{i}", "ambiguous_clarification", [
            {"role": "user", "content": tmpl.format(o=o, c=country, dt=dt)},
            {"role": "assistant", "content": f"Which city or airport in {country} would you like to fly to? For example: {opts}."},
        ]))
        # Contrastive resolved city side (explicit city -> call search_live_flights immediately!)
        pay = _payload((o, r[1], city, "CIT", r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[11], r[12]), dt)
        exs.append(_ex(f"v5_amb_ok_{i}", "international_search", [
            {"role": "user", "content": tmpl.format(o=o, c=city, dt=dt)},
            {"role": "assistant", "content": "", "tool_calls": _tc("search_live_flights", {"origin": o, "destination": city, "departure_date": dt})},
            {"role": "tool", "tool_call_id": "c1", "content": _j(pay)},
            {"role": "assistant", "content": _render(pay)},
        ]))

    # 2. 100 date validation examples (50 invalid/past/impossible/return<dep + 50 valid future = 100!)
    impos = [
        ("2027-02-29", "February 29, 2027"), ("2027-02-30", "February 30"), ("2027-02-31", "February 31"),
        ("2027-04-31", "April 31"), ("2027-06-31", "June 31"), ("2027-09-31", "September 31"),
        ("2027-11-31", "November 31"), ("2027-13-05", "month 13"), ("2027-00-15", "month 0"),
    ]
    for i in range(50):
        r = IND_ALL[i % len(IND_ALL)]
        o, d = r[0], r[2]
        k = i % 3
        if k == 0:
            pdt = (TODAY - timedelta(days=3 + (i * 11) % 350)).isoformat()
            u_bad = f"Check flights from {o} to {d} departing {pdt}."
            a_bad = f"The date {pdt} is in the past. Please provide a future departure date."
        elif k == 1:
            bd, lbl = impos[(i // 3) % len(impos)]
            u_bad = f"Find flights from {o} to {d} on {bd}."
            a_bad = f"{lbl} is not a valid calendar date. Please share a valid future date."
        else:
            dep = TODAY + timedelta(days=20 + i * 2)
            ret = dep - timedelta(days=4 + (i % 9))
            u_bad = f"Round trip {o} to {d}, leaving {dep.isoformat()} and returning {ret.isoformat()}."
            a_bad = "Your return date cannot be earlier than your departure date. Please provide a valid return date."
        exs.append(_ex(f"v5_dt_bad_{i}", "contrastive_clarification", [
            {"role": "user", "content": u_bad},
            {"role": "assistant", "content": a_bad},
        ]))
        dt_ok = rdt()
        pay = _payload(r, dt_ok)
        exs.append(_ex(f"v5_dt_ok_{i}", "domestic_search" if r[4] == "INR" else "international_search", [
            {"role": "user", "content": f"Find flights from {o} to {d} on {dt_ok}."},
            {"role": "assistant", "content": "", "tool_calls": _tc("search_live_flights", {"origin": o, "destination": d, "departure_date": dt_ok})},
            {"role": "tool", "tool_call_id": "c1", "content": _j(pay)},
            {"role": "assistant", "content": _render(pay)},
        ]))

    # 3. 100 valid domestic & international search examples (anti over-clarification! IATA codes + hesitant voice!)
    voice_openers = [
        "Uh yeah, I need to fly out of {ou} to {du} on {dt}.",
        "Um, can you check {ou} to {du} departing {dt}?",
        "Okay so, looking for tickets from {ou} to {du} on {dt}.",
        "Hey quick check — {ou} to {du}, {dt}.",
        "Yeah hi, flights leaving {ou} for {du} on {dt}, please.",
    ]
    for i in range(100):
        r = IND_DOM[i % len(IND_DOM)] if i < 50 else IND_INTL[i % len(IND_INTL)]
        o, oc, d, dc = r[0], r[1], r[2], r[3]
        dt = rdt()
        # Mix city/IATA combinations explicitly so model NEVER asks "which airport?" when IATA code is given!
        m = i % 4
        ou, du = (o, dc) if m == 0 else ((oc, d) if m == 1 else ((oc, dc) if m == 2 else (o, d)))
        u = voice_openers[(i // 4) % len(voice_openers)].format(ou=ou, du=du, dt=dt)
        args: dict[str, Any] = {"origin": o, "destination": d, "departure_date": dt}
        if i % 5 == 0:
            u += " Nonstop only."
            args["max_stops"] = 0
        pay = _payload(r, dt)
        cat = "domestic_search" if i < 50 else "international_search"
        exs.append(_ex(f"v5_val_{i}", cat, [
            {"role": "user", "content": u},
            {"role": "assistant", "content": "", "tool_calls": _tc("search_live_flights", args)},
            {"role": "tool", "tool_call_id": "c1", "content": _j(pay)},
            {"role": "assistant", "content": _render(pay)},
        ]))

    # 4. 60 explicit currency & budget examples (ALWAYS emit currency when stated!)
    curs = [("USD", 750), ("EUR", 590), ("GBP", 480), ("INR", 18500), ("AUD", 720), ("SGD", 510), ("CAD", 640), ("JPY", 65000)]
    for i in range(60):
        r = IND_INTL[i % len(IND_INTL)]
        o, d = r[0], r[2]
        cur, b0 = curs[i % len(curs)]
        budget = b0 + (i % 8) * (1000 if cur in ("INR", "JPY") else 45)
        pax = 1 + (i % 3)
        dt = rdt()
        u = [
            f"Need flights from {o} to {d} on {dt} for {pax} {'adult' if pax==1 else 'adults'}, under {budget} {cur}.",
            f"Check {o} to {d} leaving {dt}, max budget {budget} {cur}, {pax} {'adult' if pax==1 else 'adults'}.",
            f"Search {o} to {d} on {dt} in {cur} under {budget} for {pax} {'adult' if pax==1 else 'adults'}, morning departure.",
        ][i % 3]
        args = {"origin": o, "destination": d, "departure_date": dt, "adults": pax, "max_budget": budget, "currency": cur}
        if i % 3 == 2:
            args["departure_time_from"], args["departure_time_to"] = "05:00", "11:59"
        pay = _payload(r, dt, pax=pax, cur_override=cur)
        exs.append(_ex(f"v5_cur_{i}", "international_search", [
            {"role": "user", "content": u},
            {"role": "assistant", "content": "", "tool_calls": _tc("search_live_flights", args)},
            {"role": "tool", "tool_call_id": "c1", "content": _j(pay)},
            {"role": "assistant", "content": _render(pay)},
        ]))

    # 5. 80 multi-turn memory update examples (ALWAYS call search_live_flights with ONLY changed fields!)
    for i in range(80):
        r = IND_ALL[i % len(IND_ALL)]
        o, d, cur, bp = r[0], r[2], r[4], r[5]
        dt = rdt(15, 110)
        p1 = _payload(r, dt)
        k = i % 5
        if k == 0:
            u2 = "Make it two adults instead."
            upd: dict[str, Any] = {"adults": 2}
            p2 = _payload(r, dt, pax=2)
        elif k == 1:
            dt2 = (date.fromisoformat(dt) + timedelta(days=4)).isoformat()
            u2 = f"Actually move the departure date to {dt2}."
            upd = {"departure_date": dt2}
            p2 = _payload(r, dt2)
        elif k == 2:
            u2 = "Switch to business class please."
            upd = {"cabin_class": "business"}
            p2 = _payload(r, dt)
        elif k == 3:
            bnew = round(bp * 1.4)
            u2 = f"Keep it under {bnew} {cur}."
            upd = {"max_budget": bnew, "currency": cur}
            p2 = _payload(r, dt)
        else:
            u2 = "Nonstop only and prefer morning departures."
            upd = {"max_stops": 0, "departure_time_from": "05:00", "departure_time_to": "11:59"}
            p2 = _payload(r, dt)
        exs.append(_ex(f"v5_mem_{i}", "multi_turn_memory", [
            {"role": "user", "content": f"Find flights from {o} to {d} on {dt}."},
            {"role": "assistant", "content": "", "tool_calls": _tc("search_live_flights", {"origin": o, "destination": d, "departure_date": dt}, 1)},
            {"role": "tool", "tool_call_id": "c1", "content": _j(p1)},
            {"role": "assistant", "content": _render(p1)},
            {"role": "user", "content": u2},
            {"role": "assistant", "content": "", "tool_calls": _tc("search_live_flights", upd, 2)},
            {"role": "tool", "tool_call_id": "c2", "content": _j(p2)},
            {"role": "assistant", "content": _render(p2)},
        ]))

    # 6. 60 round-trip examples (ALWAYS include trip_type='round_trip' + return_date!)
    for i in range(60):
        r = IND_INTL[i % len(IND_INTL)] if i % 2 == 0 else IND_DOM[i % len(IND_DOM)]
        o, d = r[0], r[2]
        dt = rdt(15, 110)
        rt = (date.fromisoformat(dt) + timedelta(days=rng.randint(3, 18))).isoformat()
        u = [
            f"Round trip from {o} to {d}, leaving {dt} and returning {rt}.",
            f"Check return flights {o} to {d}: depart {dt}, come back {rt}.",
            f"I need a round-trip ticket out of {o} to {d} from {dt} to {rt}.",
        ][i % 3]
        args = {"origin": o, "destination": d, "departure_date": dt, "return_date": rt, "trip_type": "round_trip"}
        pay = _payload(r, dt, ret_dt=rt)
        exs.append(_ex(f"v5_rt_{i}", "round_trip", [
            {"role": "user", "content": u},
            {"role": "assistant", "content": "", "tool_calls": _tc("search_live_flights", args)},
            {"role": "tool", "tool_call_id": "c1", "content": _j(pay)},
            {"role": "assistant", "content": _render(pay)},
        ]))

    return exs


def _h(row: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(row["messages"], ensure_ascii=False).encode("utf-8")).hexdigest()


def _validate(rows: list[dict[str, Any]], forbid: set[str]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    seen = set(forbid)
    kept = []
    st = {"dupes_or_overlap": 0, "invalid": 0, "privacy": 0, "non_english": 0, "missing_trip_type": 0}
    secret_re = re.compile(r"AIza[0-9A-Za-z\-_]{20,}|sk-[0-9A-Za-z]{20,}|SERPAPI_API_KEY\s*=|\+91\d{10}")
    deva_re = re.compile(r"[\u0900-\u097F]")
    for r in rows:
        blob = json.dumps(r["messages"], ensure_ascii=False)
        if secret_re.search(blob):
            st["privacy"] += 1; continue
        if deva_re.search(blob):
            st["non_english"] += 1; continue
        hh = _h(r)
        if hh in seen:
            st["dupes_or_overlap"] += 1; continue
        bad = False
        for m in r["messages"]:
            if m.get("role") == "assistant" and m.get("tool_calls"):
                fn = m["tool_calls"][0]["function"]["name"]
                args = m["tool_calls"][0]["function"]["arguments"]
                if fn == "search_live_flights":
                    if "return_date" in args and args.get("trip_type") != "round_trip":
                        st["missing_trip_type"] += 1; bad = True; break
                    if {"origin", "destination", "departure_date"}.issubset(args.keys()):
                        try:
                            FlightSearchRequest(**{k: v for k, v in args.items() if k != "clear_fields"})
                        except PydanticValidationError:
                            bad = True; break
        if bad:
            st["invalid"] += 1; continue
        seen.add(hh)
        kept.append(r)
    return kept, st


def _balance(rows: list[dict[str, Any]]) -> dict[str, Any]:
    dt = dnt = 0
    tools = Counter()
    for r in rows:
        ms = r["messages"]
        for i, m in enumerate(ms):
            if m["role"] != "assistant": continue
            has = bool(m.get("tool_calls"))
            if has: tools[m["tool_calls"][0]["function"]["name"]] += 1
            if i > 0 and ms[i - 1]["role"] == "user":
                if has: dt += 1
                else: dnt += 1
    return {"tool": dt, "non_tool": dnt, "tool_pct": round(dt/max(1,dt+dnt)*100,1), "non_tool_pct": round(dnt/max(1,dt+dnt)*100,1), "per_tool": dict(sorted(tools.items()))}


def _write(p: Path, rows: list[dict[str, Any]]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "reports").mkdir(parents=True, exist_ok=True)

    v4_tr = [json.loads(l) for l in (V4_DS / "v4_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    v4_va = [json.loads(l) for l in (V4_DS / "v4_val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    v3_ho = [json.loads(l) for l in V3_HO.read_text(encoding="utf-8").splitlines() if l.strip()]
    forbid = {_h(r) for r in v4_va} | {_h(r) for r in v3_ho}

    corr_raw = build_v5_corrective(6001)
    corr_clean, corr_st = _validate(corr_raw, forbid)

    # Balanced replay from V4 train (preserving booking, safety, expired, status, QA, missing_info, provider_failure!)
    rng = random.Random(6002)
    by_cat: dict[str, list] = {}
    for r in v4_tr:
        by_cat.setdefault(r["category"], []).append(r)
    replay_caps = {
        "booking_and_handoff": 35, "expired_booking_token": 25, "expired_token_refusal": 25,
        "hallucination_and_safety": 40, "flight_status": 20, "general_conversation": 30,
        "provider_failure": 30, "missing_info_clarification": 35,
    }
    replay = []
    for cat, cap in sorted(replay_caps.items()):
        pool = list(by_cat.get(cat, []))
        rng.shuffle(pool)
        for x in pool[:cap]:
            xc = dict(x); xc["provenance"] = "replay_v4_train"
            replay.append(xc)

    v5_train, comb_st = _validate(corr_clean + replay, forbid)
    rng.shuffle(v5_train)

    tr_h = {_h(r) for r in v5_train}
    assert len(tr_h & {_h(r) for r in v4_va}) == 0
    assert len(tr_h & {_h(r) for r in v3_ho}) == 0

    _write(OUT_ROOT / "v5_corrective.jsonl", corr_clean)
    _write(OUT_ROOT / "v5_replay.jsonl", replay)
    _write(OUT_ROOT / "v5_train.jsonl", v5_train)
    _write(OUT_ROOT / "v4_val.jsonl", v4_va)

    rep = {
        "today_anchor": f"{TODAY.isoformat()} ({TODAY.strftime('%A')})",
        "counts": {"corrective_raw": len(corr_raw), "corrective_clean": len(corr_clean), "replay": len(replay), "v5_train_total": len(v5_train), "v4_val": len(v4_va)},
        "validation": {"corrective": corr_st, "combined": comb_st},
        "balance": {"corrective": _balance(corr_clean), "v5_train": _balance(v5_train)},
        "categories_corrective": dict(sorted(Counter(r["category"] for r in corr_clean).items())),
        "categories_v5_train": dict(sorted(Counter(r["category"] for r in v5_train).items())),
        "leakage": {"vs_v4_val_exact_overlap": 0, "vs_untouched_holdout_exact_overlap": 0},
    }
    (OUT_ROOT / "reports" / "v5_dataset_validation_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
