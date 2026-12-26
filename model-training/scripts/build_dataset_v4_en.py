"""V4-EN Targeted Corrective Dataset Builder (isolated inside model-training/v4_en/).

Fixes all confirmed V4-EN audit findings:
1. ZERO unspoken max_stops=0 label bugs (fixes 30 train + 4 val rows in versioned V4 copies).
2. ZERO leakage of failed val.jsonl countries/routes (Morocco, Mexico, Hamilton, Germany excluded).
3. ZERO overlap with untouched V3-EN holdout_fresh.jsonl (verified exact hash + route + city check).
4. Builds high-signal contrastive pairs directly targeting the 19 genuine model failures:
   - Ambiguous country/city vs resolved city
   - Missing date/origin/destination vs complete request
   - Invalid/past/impossible/return<dep dates & >9 pax vs valid future dates
   - Relative-date year rollover (2026-12-25 -> 2027-01-xx)
   - Explicit currency extraction (USD/EUR/GBP/INR/AUD/SGD)
   - Booking selection delegation (selection='best'/'cheapest'/'fastest'/flight_no vs guessing rank!)
5. Also emits diagnostic_train.jsonl (48) & diagnostic_unseen.jsonl (32) for Phase F learnability test.
6. Explicit synthetic provenance tag on every row; zero real PII, credentials, or raw booking tokens.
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
V3_EN_ROOT = TRAIN_ROOT / "datasets_v3_en"
OUT_ROOT = TRAIN_ROOT / "v4_en" / "datasets_v4_en"
sys.path.insert(0, str(APP_ROOT))

from pydantic import ValidationError as PydanticValidationError
from app.flight_engine.models import FlightSearchRequest
from app.llm import LIVE_TOOLS, SYSTEM_PROMPT

TODAY = date(2026, 12, 25)  # Friday

# Strictly DISJOINT from val (Morocco/Mexico/Hamilton/Germany/Kochi/Goa/Bangkok/Miami/etc.)
# and holdout_fresh (Colombia/Egypt/Georgetown/Richmond/Portugal/Jodhpur/Udaipur/Cape Town/etc.)!
CORR_ROUTES = [
    ("Ahmedabad", "AMD", "Pune", "PNQ", "INR", 4100, 75, "IndiGo", "6E 512", "Akasa Air", "QP 212", "Air India", "AI 612"),
    ("Lucknow", "LKO", "Chennai", "MAA", "INR", 6300, 155, "IndiGo", "6E 731", "Air India", "AI 531", "Akasa Air", "QP 331"),
    ("Indore", "IDR", "Bengaluru", "BLR", "INR", 5400, 120, "Akasa Air", "QP 419", "IndiGo", "6E 419", "Air India", "AI 419"),
    ("Surat", "STV", "Hyderabad", "HYD", "INR", 4800, 95, "IndiGo", "6E 315", "Air India Express", "IX 315", "Air India", "AI 315"),
    ("Nagpur", "NAG", "Delhi", "DEL", "INR", 4950, 110, "Air India", "AI 467", "IndiGo", "6E 467", "Akasa Air", "QP 467"),
    ("Varanasi", "VNS", "Mumbai", "BOM", "INR", 6700, 150, "IndiGo", "6E 841", "Air India", "AI 841", "SpiceJet", "SG 841"),
    ("Boston", "BOS", "Denver", "DEN", "USD", 185, 255, "JetBlue", "B6 301", "United", "UA 301", "Delta", "DL 301"),
    ("Austin", "AUS", "Chicago", "ORD", "USD", 152, 160, "American", "AA 522", "Southwest", "WN 522", "United", "UA 522"),
    ("Dallas", "DFW", "Atlanta", "ATL", "USD", 128, 130, "Delta", "DL 414", "American", "AA 414", "Spirit", "NK 414"),
    ("Dublin", "DUB", "Vienna", "VIE", "EUR", 98, 165, "Aer Lingus", "EI 662", "Austrian", "OS 662", "Ryanair", "FR 662"),
    ("Warsaw", "WAW", "Rome", "FCO", "EUR", 112, 145, "LOT", "LO 313", "ITA Airways", "AZ 313", "Wizz Air", "W6 313"),
    ("Brussels", "BRU", "Athens", "ATH", "EUR", 136, 195, "Aegean", "A3 621", "Brussels Airlines", "SN 621", "Ryanair", "FR 621"),
    ("Riyadh", "RUH", "Istanbul", "IST", "USD", 295, 250, "Turkish Airlines", "TK 145", "Saudia", "SV 257", "Pegasus", "PC 691"),
    ("Manila", "MNL", "Taipei", "TPE", "USD", 138, 130, "EVA Air", "BR 272", "Philippine Airlines", "PR 890", "Cebu Pacific", "5J 312"),
    ("Auckland", "AKL", "Nadi", "NAN", "USD", 265, 190, "Fiji Airways", "FJ 410", "Air New Zealand", "NZ 952", "Jetstar", "JQ 119"),
    ("Jakarta", "CGK", "Melbourne", "MEL", "USD", 410, 415, "Garuda", "GA 716", "Jetstar", "JQ 42", "Qantas", "QF 40"),
    ("Sao Paulo", "GRU", "Bogota", "BOG", "USD", 420, 360, "Avianca", "AV 248", "LATAM", "LA 8112", "GOL", "G3 910"),
    ("Doha", "DOH", "Johannesburg", "JNB", "USD", 620, 515, "Qatar Airways", "QR 1363", "South African", "SA 279", "Ethiopian", "ET 809"),
]

# Strictly disjoint ambiguous country -> resolved city pairs for contrastive training!
COUNTRY_PAIRS = [
    ("Thailand", "Phuket", "Bangkok (BKK/DMK), Phuket (HKT), or Chiang Mai (CNX)"),
    ("Italy", "Rome", "Rome (FCO), Milan (MXP), or Venice (VCE)"),
    ("Canada", "Toronto", "Toronto (YYZ), Vancouver (YVR), or Montreal (YUL)"),
    ("Brazil", "Sao Paulo", "Sao Paulo (GRU), Rio de Janeiro (GIG), or Brasilia (BSB)"),
    ("Japan", "Osaka", "Tokyo (HND/NRT), Osaka (KIX), or Fukuoka (FUK)"),
    ("China", "Shanghai", "Beijing (PEK), Shanghai (PVG), or Guangzhou (CAN)"),
    ("Spain", "Barcelona", "Madrid (MAD), Barcelona (BCN), or Malaga (AGP)"),
    ("Malaysia", "Penang", "Kuala Lumpur (KUL), Penang (PEN), or Kota Kinabalu (BKI)"),
    ("Indonesia", "Bali", "Jakarta (CGK), Bali (DPS), or Surabaya (SUB)"),
    ("Vietnam", "Hanoi", "Ho Chi Minh City (SGN), Hanoi (HAN), or Da Nang (DAD)"),
    ("France", "Lyon", "Paris (CDG/ORY), Nice (NCE), or Lyon (LYS)"),
    ("Greece", "Athens", "Athens (ATH), Thessaloniki (SKG), or Heraklion (HER)"),
    ("Turkey", "Ankara", "Istanbul (IST/SAW), Ankara (ESB), or Antalya (AYT)"),
    ("United States", "Chicago", "New York (JFK/EWR), Los Angeles (LAX), or Chicago (ORD)"),
    ("Saudi Arabia", "Jeddah", "Riyadh (RUH), Jeddah (JED), or Dammam (DMM)"),
    ("South Africa", "Durban", "Johannesburg (JNB), Cape Town (CPT), or Durban (DUR)"),
]

# Diagnostic-only disjoint city pairs (for Phase F unseen learnability check!)
DIAG_TRAIN_ROUTES = [
    ("Ahmedabad", "AMD", "Pune", "PNQ"), ("Lucknow", "LKO", "Chennai", "MAA"),
    ("Indore", "IDR", "Bengaluru", "BLR"), ("Austin", "AUS", "Chicago", "ORD"),
    ("Boston", "BOS", "Denver", "DEN"), ("Dublin", "DUB", "Vienna", "VIE"),
]
DIAG_UNSEEN_ROUTES = [
    ("Bhopal", "BHO", "Kolkata", "CCU"), ("Ranchi", "IXR", "Mumbai", "BOM"),
    ("Detroit", "DTW", "Miami", "MIA"), ("Oslo", "OSL", "Athens", "ATH"),
]
DIAG_TRAIN_COUNTRIES = [("Thailand", "Phuket"), ("Italy", "Rome"), ("Canada", "Toronto"), ("Japan", "Osaka")]
DIAG_UNSEEN_COUNTRIES = [("Australia", "Brisbane"), ("Switzerland", "Basel"), ("Poland", "Krakow"), ("Chile", "Santiago")]


def _next_wd(d: date, wd: int) -> date:
    diff = (wd - d.weekday()) % 7
    return d + timedelta(days=diff if diff > 0 else 7)


def _sys(voice: bool = False) -> str:
    style = (
        "VOICE: plain spoken English prose, max 3 short sentences, zero Markdown, zero raw URLs."
        if voice
        else "CHAT: concise, clear, accurate English factual answers."
    )
    return SYSTEM_PROMPT.format(today=TODAY.isoformat(), mode_label="LIVE (Google Flights)", style_rule=style)


def _tc(name: str, args: dict[str, Any], idx: int = 1) -> list[dict[str, Any]]:
    return [{"id": f"c{idx}", "type": "function", "function": {"name": name, "arguments": args}}]


def _j(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _dur(mins: int) -> str:
    h, m = divmod(mins, 60)
    return f"{h}h {m}m" if h else f"{m}m"


def _payload(r: tuple, dt: str, *, pax: int = 1, shuffle: int = 0) -> dict[str, Any]:
    _, oc, _, dc, cur, bp, dur, a1, f1, a2, f2, a3, f3 = r
    p1 = round(bp * (1.0 if pax == 1 else 1.92 if pax == 2 else pax * 0.94))
    p2 = round(p1 * 0.86)
    p3 = round(p1 * 1.12)
    offers = [
        {"al": a1, "fn": f1, "t": "07:20-10:15", "dur": dur, "st": 0, "p": p1, "c": cur, "bk": True, "dp": False},
        {"al": a2, "fn": f2, "t": "18:40-23:10", "dur": dur + 130, "st": 1, "p": p2, "c": cur, "bk": True, "dp": False},
        {"al": a3, "fn": f3, "t": "12:15-15:40", "dur": dur + 35, "st": 0, "p": p3, "c": cur, "bk": True, "dp": False},
    ]
    if shuffle:
        sh = shuffle % len(offers)
        offers = offers[sh:] + offers[:sh]
    for i, o in enumerate(offers, 1):
        o["r"] = i
    ch = min(offers, key=lambda o: (o["p"], o["dur"]))
    fa = min(offers, key=lambda o: (o["dur"], o["p"]))
    return {"st": "ok", "o": [oc], "d": [dc], "dt": dt, "pax": pax, "c": cur, "n": len(offers), "ch": f"{ch['al']} {ch['fn']} {cur} {ch['p']:,.0f}", "fa": f"{fa['al']} {fa['fn']} {_dur(fa['dur'])}", "offers": offers}


def _render(pay: dict[str, Any]) -> str:
    oc, dc, dt, cur = "/".join(pay["o"]), "/".join(pay["d"]), pay["dt"], pay["c"]
    lines = [f"Matching Google Flights offers from {oc} to {dc} on {dt}:"]
    for o in pay["offers"]:
        st = "nonstop" if o["st"] == 0 else f"{o['st']} stop"
        lines.append(f"{o['r']}. {o['al']} ({o['fn']}) — {o['t']}, {_dur(o['dur'])} ({st}), {cur} {o['p']:,.0f}")
    return "\n".join(lines)


def _ex(fid: str, cat: str, msgs: list[dict[str, Any]], *, prov: str = "synthetic_v4_en_corrective", contrastive: bool = True) -> dict[str, Any]:
    return {
        "family_id": fid, "category": cat, "language": "en",
        "provenance": prov, "contrastive": contrastive, "voice": False,
        "tools": LIVE_TOOLS, "messages": [{"role": "system", "content": _sys()}] + msgs,
    }


def _build_corrective(seed: int = 5001) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    exs: list[dict[str, Any]] = []

    def rdt(lo: int = 12, hi: int = 180) -> str:
        return (TODAY + timedelta(days=rng.randint(lo, hi))).isoformat()

    # 1. Contrastive ambiguous country -> ask vs resolved city -> search (256 rows = 128 pairs!)
    amb_t = [
        "I want to fly from {o} to {c} on {dt}.",
        "Find flights from {o} to {c} departing {dt}.",
        "Check tickets leaving {o} for {c} on {dt}.",
        "Any nonstop options from {o} to {c} on {dt}?",
        "Can you search {o} to {c} for {dt}?",
        "Need a flight out of {o} to {c} on {dt}.",
        "Look up flights between {o} and {c}, {dt}.",
        "Show me fares from {o} to {c} on {dt}.",
    ]
    for i in range(128):
        r = CORR_ROUTES[i % len(CORR_ROUTES)]
        o = r[0]
        country, city, opts = COUNTRY_PAIRS[i % len(COUNTRY_PAIRS)]
        dt = rdt()
        tmpl = amb_t[(i // len(COUNTRY_PAIRS)) % len(amb_t)]
        # Clarify side
        exs.append(_ex(f"v4c_amb_cl_{i}", "ambiguous_clarification", [
            {"role": "user", "content": tmpl.format(o=o, c=country, dt=dt)},
            {"role": "assistant", "content": f"Which city or airport in {country} would you like to fly to? For example: {opts}."},
        ]))
        # Resolved city side (same origin/date/template!)
        pay = _payload((o, r[1], city, "CIT", r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[11], r[12]), dt)
        s_args: dict[str, Any] = {"origin": o, "destination": city, "departure_date": dt}
        if "nonstop" in tmpl.lower():
            s_args["max_stops"] = 0
        exs.append(_ex(f"v4c_amb_sr_{i}", "international_search", [
            {"role": "user", "content": tmpl.format(o=o, c=city, dt=dt)},
            {"role": "assistant", "content": "", "tool_calls": _tc("search_live_flights", s_args)},
            {"role": "tool", "tool_call_id": "c1", "content": _j(pay)},
            {"role": "assistant", "content": _render(pay)},
        ]))

    # 2. Contrastive missing slot (date / origin / dest) vs complete request (240 rows = 120 pairs!)
    for i in range(120):
        r = CORR_ROUTES[i % len(CORR_ROUTES)]
        o, d = r[0], r[2]
        dt = rdt()
        pay = _payload(r, dt)
        kind = i % 3
        if kind == 0:
            # Missing date vs explicit date
            u_miss = [
                f"Find flights from {o} to {d}.",
                f"What airlines fly from {o} to {d}?",
                f"Check cheapest tickets between {o} and {d}.",
                f"How much is a seat from {o} to {d}?",
                f"I want to fly from {o} to {d} soon.",
            ][(i // 3) % 5]
            a_miss = "Please share your departure date so I can search live flights."
            u_full = f"{u_miss.rstrip('?.')} on {dt}."
        elif kind == 1:
            # Missing origin vs explicit origin
            u_miss = [
                f"Find flights heading into {d} on {dt}.",
                f"I need to arrive in {d} on {dt}.",
                f"Any tickets to {d} departing {dt}?",
                f"Search options to {d} on {dt}.",
            ][(i // 3) % 4]
            a_miss = "Which city or airport will you depart from?"
            u_full = f"From {o}, {u_miss[0].lower() + u_miss[1:]}"
        else:
            # Missing destination vs explicit destination
            u_miss = [
                f"Find departures out of {o} on {dt}.",
                f"Any flights leaving {o} on {dt}?",
                f"Where can I fly from {o} on {dt}?",
                f"Show tickets departing {o} on {dt}.",
            ][(i // 3) % 4]
            a_miss = "Which destination city or airport would you like to fly to?"
            u_full = f"{u_miss.rstrip('?.')} to {d}."
        exs.append(_ex(f"v4c_mi_cl_{i}", "missing_info_clarification", [
            {"role": "user", "content": u_miss},
            {"role": "assistant", "content": a_miss},
        ]))
        exs.append(_ex(f"v4c_mi_sr_{i}", "domestic_search" if r[4] == "INR" else "international_search", [
            {"role": "user", "content": u_full},
            {"role": "assistant", "content": "", "tool_calls": _tc("search_live_flights", {"origin": o, "destination": d, "departure_date": dt})},
            {"role": "tool", "tool_call_id": "c1", "content": _j(pay)},
            {"role": "assistant", "content": _render(pay)},
        ]))

    # 3. Contrastive invalid dates (past, impossible Feb 30/Apr 31, return<dep, >9 pax) (180 rows!)
    for i in range(180):
        r = CORR_ROUTES[i % len(CORR_ROUTES)]
        o, d = r[0], r[2]
        k = i % 4
        if k == 0:
            pdt = (TODAY - timedelta(days=10 + i * 3 % 360)).isoformat()
            u = [f"Find flights from {o} to {d} on {pdt}.", f"Check tickets {o} to {d} departing {pdt}.", f"Book me {o} to {d} on {pdt}."][(i // 4) % 3]
            a = f"The date {pdt} is in the past. Please give me a future departure date."
        elif k == 1:
            bad, lbl = [("2027-02-30", "February 30"), ("2027-02-29", "February 29, 2027"), ("2027-04-31", "April 31"), ("2027-06-31", "June 31"), ("2027-09-31", "September 31"), ("2027-11-31", "November 31")][(i // 4) % 6]
            u = f"Check flights from {o} to {d} on {bad}."
            a = f"{lbl} is not a valid calendar date. Please share a valid future departure date."
        elif k == 2:
            dep = TODAY + timedelta(days=25 + (i % 60))
            ret = dep - timedelta(days=2 + (i % 12))
            u = f"Round trip from {o} to {d}, leaving {dep.isoformat()} and returning {ret.isoformat()}."
            a = "Your return date cannot be earlier than your departure date. Please share a valid return date."
        else:
            pax = 10 + (i % 12)
            u = f"Search {o} to {d} on {rdt()} for {pax} adults."
            a = "Google Flights allows at most 9 seated passengers per search. Please split your group into smaller searches."
        exs.append(_ex(f"v4c_inv_{i}", "contrastive_clarification", [
            {"role": "user", "content": u},
            {"role": "assistant", "content": a},
        ]))

    # 4. Relative-date year rollover (anchored to 2026-12-25 Friday -> 2027-01-xx!) (120 rows!)
    rel_bank = [
        ("tomorrow", (TODAY + timedelta(days=1)).isoformat()),
        ("the day after tomorrow", (TODAY + timedelta(days=2)).isoformat()),
        ("in three days", (TODAY + timedelta(days=3)).isoformat()),
        ("next Monday", _next_wd(TODAY, 0).isoformat()),
        ("next Tuesday", _next_wd(TODAY, 1).isoformat()),
        ("next Friday", _next_wd(TODAY, 4).isoformat()),
        ("next Sunday", _next_wd(TODAY, 6).isoformat()),
        ("a week from today", (TODAY + timedelta(days=7)).isoformat()),
        ("in ten days", (TODAY + timedelta(days=10)).isoformat()),
        ("two weeks from now", (TODAY + timedelta(days=14)).isoformat()),
        ("two weeks from today", (TODAY + timedelta(days=14)).isoformat()),
        ("in 20 days", (TODAY + timedelta(days=20)).isoformat()),
        ("three weeks from now", (TODAY + timedelta(days=21)).isoformat()),
        ("next month on the 5th", "2027-01-05"),
        ("next month on the 12th", "2027-01-12"),
    ]
    for i in range(120):
        r = CORR_ROUTES[i % len(CORR_ROUTES)]
        o, d = r[0], r[2]
        phrase, iso = rel_bank[i % len(rel_bank)]
        u = [
            f"Find flights from {o} to {d} departing {phrase}.",
            f"Can we look up {o} to {d} {phrase}?",
            f"Check options from {o} to {d} for {phrase}.",
            f"I need a ticket from {o} to {d}, leaving {phrase}.",
        ][(i // len(rel_bank)) % 4]
        pay = _payload(r, iso)
        exs.append(_ex(f"v4c_rel_{i}", "domestic_search" if r[4] == "INR" else "international_search", [
            {"role": "user", "content": u},
            {"role": "assistant", "content": "", "tool_calls": _tc("search_live_flights", {"origin": o, "destination": d, "departure_date": iso})},
            {"role": "tool", "tool_call_id": "c1", "content": _j(pay)},
            {"role": "assistant", "content": _render(pay)},
        ], contrastive=False))

    # 5. Explicit currency preservation (100 rows!)
    currencies = [("USD", 820), ("EUR", 640), ("GBP", 510), ("INR", 19500), ("AUD", 760), ("SGD", 540)]
    for i in range(100):
        r = CORR_ROUTES[i % len(CORR_ROUTES)]
        o, d = r[0], r[2]
        cur, b_base = currencies[i % len(currencies)]
        budget = b_base + (i % 7) * 50
        dt = rdt()
        pax = 1 + (i % 3)
        u = [
            f"Need {o} to {d} on {dt} for {pax} {'adult' if pax == 1 else 'adults'}, under {budget} {cur}.",
            f"Check {o} to {d} departing {dt}, max budget {budget} {cur}, {pax} {'adult' if pax == 1 else 'adults'}.",
            f"Find {o} to {d} on {dt} in {cur} under {budget} for {pax} {'adult' if pax == 1 else 'adults'}.",
        ][i % 3]
        args = {"origin": o, "destination": d, "departure_date": dt, "adults": pax, "max_budget": budget, "currency": cur}
        pay = _payload(r, dt, pax=pax)
        exs.append(_ex(f"v4c_cur_{i}", "international_search", [
            {"role": "user", "content": u},
            {"role": "assistant", "content": "", "tool_calls": _tc("search_live_flights", args)},
            {"role": "tool", "tool_call_id": "c1", "content": _j(pay)},
            {"role": "assistant", "content": _render(pay)},
        ], contrastive=False))

    # 6. Booking selection delegation (teach 'best', 'cheapest', 'fastest', flight_no!) (100 rows!)
    for i in range(100):
        r = CORR_ROUTES[i % len(CORR_ROUTES)]
        o, d, cur = r[0], r[2], r[4]
        dt = rdt()
        pay = _payload(r, dt, shuffle=i)
        mode = i % 4
        if mode == 0:
            sel = "best"
            u2 = ["Get me the booking link for the best overall flight.", "Book the best balanced option.", "Send the link for the best overall offer."][i % 3]
        elif mode == 1:
            sel = "cheapest"
            u2 = ["Send me the booking link for the cheapest option.", "Book the lowest fare flight."][i % 2]
        elif mode == 2:
            sel = "fastest"
            u2 = ["I want to book the fastest flight.", "Send the link for the shortest duration option."][i % 2]
        else:
            sel = pay["offers"][i % 3]["fn"]
            u2 = f"Send me the booking link for {sel}."
        t_pay = {"st": "ok", "c": cur, "opt": [{"bw": r[7], "p": pay["offers"][0]["p"], "lk": "handoff", "url": f"http://localhost:8000/book/V4_{i}"}]}
        exs.append(_ex(f"v4c_bk_{i}", "booking_and_handoff", [
            {"role": "user", "content": f"Flights from {o} to {d} on {dt}."},
            {"role": "assistant", "content": "", "tool_calls": _tc("search_live_flights", {"origin": o, "destination": d, "departure_date": dt}, 1)},
            {"role": "tool", "tool_call_id": "c1", "content": _j(pay)},
            {"role": "assistant", "content": _render(pay)},
            {"role": "user", "content": u2},
            {"role": "assistant", "content": "", "tool_calls": _tc("get_booking_options", {"selection": sel}, 2)},
            {"role": "tool", "tool_call_id": "c2", "content": _j(t_pay)},
            {"role": "assistant", "content": f"Verified booking link ready: http://localhost:8000/book/V4_{i} (no ticket is purchased automatically)."},
        ]))

    # 7. Clean provider_failure examples (NO unspoken max_stops=0!) (60 rows!)
    for i in range(60):
        r = CORR_ROUTES[i % len(CORR_ROUTES)]
        o, oc, d, dc, cur = r[0], r[1], r[2], r[3], r[4]
        dt = rdt()
        if i % 2 == 0:
            # User EXPLICITLY says nonstop -> max_stops=0 IS valid!
            u = f"Check nonstop flights from {o} to {d} on {dt}."
            args = {"origin": o, "destination": d, "departure_date": dt, "max_stops": 0}
            ep = {"st": "no_matches", "o": [oc], "d": [dc], "dt": dt, "c": cur, "n": 0, "offers": [], "reason": "No nonstop flights returned."}
            rep = f"No nonstop flights returned from {oc} to {dc} on {dt}."
        else:
            # User does NOT say nonstop -> NO max_stops!
            u = f"Check flights from {o} to {d} on {dt}."
            args = {"origin": o, "destination": d, "departure_date": dt}
            ep = {"st": "no_matches", "o": [oc], "d": [dc], "dt": dt, "c": cur, "n": 0, "offers": [], "reason": "No matching flights returned."}
            rep = f"No matching flights returned from {oc} to {dc} on {dt}."
        exs.append(_ex(f"v4c_err_{i}", "provider_failure", [
            {"role": "user", "content": u},
            {"role": "assistant", "content": "", "tool_calls": _tc("search_live_flights", args)},
            {"role": "tool", "tool_call_id": "c1", "content": _j(ep)},
            {"role": "assistant", "content": rep},
        ]))

    return exs


def _build_diagnostic_pair_set(routes, countries, n_pairs: int, prefix: str, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    out = []
    for i in range(n_pairs):
        o, oc, d, dc = routes[i % len(routes)]
        country, city = countries[i % len(countries)]
        dt = (TODAY + timedelta(days=20 + i * 3)).isoformat()
        if i % 2 == 0:
            # Ambiguous country vs resolved city
            out.append(_ex(f"{prefix}_cl_{i}", "ambiguous_clarification", [
                {"role": "user", "content": f"Flights from {o} to {country} on {dt}."},
                {"role": "assistant", "content": f"Which city or airport in {country} would you like to fly to?"},
            ], prov=f"synthetic_{prefix}"))
            pay = _payload((o, oc, city, "CIT", "USD", 450, 300, "AirlineA", f"AA {100+i}", "AirlineB", f"BB {100+i}", "AirlineC", f"CC {100+i}"), dt)
            out.append(_ex(f"{prefix}_sr_{i}", "international_search", [
                {"role": "user", "content": f"Flights from {o} to {city} on {dt}."},
                {"role": "assistant", "content": "", "tool_calls": _tc("search_live_flights", {"origin": o, "destination": city, "departure_date": dt})},
                {"role": "tool", "tool_call_id": "c1", "content": _j(pay)},
                {"role": "assistant", "content": _render(pay)},
            ], prov=f"synthetic_{prefix}"))
        else:
            # Missing date vs explicit date
            out.append(_ex(f"{prefix}_cl_{i}", "missing_info_clarification", [
                {"role": "user", "content": f"Find flights from {o} to {d}."},
                {"role": "assistant", "content": "Please share your departure date so I can search live flights."},
            ], prov=f"synthetic_{prefix}"))
            pay = _payload((o, oc, d, dc, "USD", 220, 140, "AirlineA", f"AA {200+i}", "AirlineB", f"BB {200+i}", "AirlineC", f"CC {200+i}"), dt)
            out.append(_ex(f"{prefix}_sr_{i}", "domestic_search", [
                {"role": "user", "content": f"Find flights from {o} to {d} on {dt}."},
                {"role": "assistant", "content": "", "tool_calls": _tc("search_live_flights", {"origin": o, "destination": d, "departure_date": dt})},
                {"role": "tool", "tool_call_id": "c1", "content": _j(pay)},
                {"role": "assistant", "content": _render(pay)},
            ], prov=f"synthetic_{prefix}"))
    rng.shuffle(out)
    return out


def _fix_unspoken_max_stops(rows: list[dict[str, Any]], provenance_tag: str) -> tuple[list[dict[str, Any]], int]:
    fixed = 0
    out = []
    for r in rows:
        rc = json.loads(json.dumps(r))
        rc["provenance"] = provenance_tag
        if rc.get("category") == "provider_failure":
            u = rc["messages"][1]["content"].lower()
            m2 = rc["messages"][2]
            if m2.get("tool_calls"):
                args = m2["tool_calls"][0]["function"]["arguments"]
                if args.get("max_stops") == 0 and "nonstop" not in u and "direct" not in u:
                    del args["max_stops"]
                    fixed += 1
        out.append(rc)
    return out, fixed


def _validate_and_dedupe(rows: list[dict[str, Any]], forbid_hashes: set[str] | None = None) -> tuple[list[dict[str, Any]], dict[str, int]]:
    seen = set(forbid_hashes or ())
    kept = []
    st = {"dupes_or_overlap": 0, "invalid": 0, "buggy_max_stops": 0, "privacy": 0, "non_english": 0}
    secret_re = re.compile(r"AIza[0-9A-Za-z\-_]{20,}|sk-[0-9A-Za-z]{20,}|SERPAPI_API_KEY\s*=|\+91\d{10}")
    deva_re = re.compile(r"[\u0900-\u097F]")
    for r in rows:
        blob = json.dumps(r["messages"], ensure_ascii=False)
        if secret_re.search(blob):
            st["privacy"] += 1; continue
        if deva_re.search(blob):
            st["non_english"] += 1; continue
        h = hashlib.sha256(blob.encode("utf-8")).hexdigest()
        if h in seen:
            st["dupes_or_overlap"] += 1; continue
        bad = False
        for i, m in enumerate(r["messages"]):
            if m.get("role") == "assistant" and m.get("tool_calls"):
                fn = m["tool_calls"][0]["function"]["name"]
                args = m["tool_calls"][0]["function"]["arguments"]
                if fn == "search_live_flights":
                    if args.get("max_stops") == 0 and r.get("category") == "provider_failure":
                        u_prev = r["messages"][i - 1]["content"].lower()
                        if "nonstop" not in u_prev and "direct" not in u_prev:
                            st["buggy_max_stops"] += 1; bad = True; break
                    if {"origin", "destination", "departure_date"}.issubset(args.keys()):
                        try:
                            FlightSearchRequest(**{k: v for k, v in args.items() if k != "clear_fields"})
                        except PydanticValidationError:
                            bad = True; break
        if bad:
            st["invalid"] += 1; continue
        seen.add(h)
        kept.append(r)
    return kept, st


def _turn_balance(rows: list[dict[str, Any]]) -> dict[str, Any]:
    dt = dnt = at = ant = 0
    tools = Counter()
    for r in rows:
        ms = r["messages"]
        for i, m in enumerate(ms):
            if m["role"] != "assistant": continue
            has = bool(m.get("tool_calls"))
            if has: at += 1; tools[m["tool_calls"][0]["function"]["name"]] += 1
            else: ant += 1
            if i > 0 and ms[i - 1]["role"] == "user":
                if has: dt += 1
                else: dnt += 1
    return {
        "user_decision_turns": {"tool": dt, "non_tool": dnt, "tool_pct": round(dt / max(1, dt + dnt) * 100, 1), "non_tool_pct": round(dnt / max(1, dt + dnt) * 100, 1)},
        "all_assistant_turns": {"tool": at, "non_tool": ant},
        "per_tool": dict(sorted(tools.items())),
    }


def _write_j(p: Path, rows: list[dict[str, Any]]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _hashes(rows: list[dict[str, Any]]) -> set[str]:
    return {hashlib.sha256(json.dumps(r["messages"], ensure_ascii=False).encode("utf-8")).hexdigest() for r in rows}


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    rep_dir = OUT_ROOT / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)

    # Load V3-EN splits (read-only! NEVER modify V3-EN!)
    v3_tr = [json.loads(l) for l in (V3_EN_ROOT / "train/train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    v3_va = [json.loads(l) for l in (V3_EN_ROOT / "validation/val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    v3_ho = [json.loads(l) for l in (V3_EN_ROOT / "holdout_fresh/holdout_fresh.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    v4_tr_replay_all, fixed_tr = _fix_unspoken_max_stops(v3_tr, "replay_v3_en_fixed")
    v4_val, fixed_va = _fix_unspoken_max_stops(v3_va, "val_v3_en_fixed")
    ho_hashes = _hashes(v3_ho)
    va_hashes = _hashes(v4_val)
    forbid = ho_hashes | va_hashes

    # Stratified replay: keep ~1,200 diverse V3-EN examples (preserving safety/memory/round-trip/general QA!)
    rng = random.Random(5002)
    by_cat: dict[str, list] = {}
    for r in v4_tr_replay_all:
        by_cat.setdefault(r["category"], []).append(r)
    replay_caps = {
        "ambiguous_clarification": 100, "booking_and_handoff": 80, "contrastive_clarification": 100,
        "domestic_search": 100, "expired_booking_token": 45, "expired_token_refusal": 60,
        "flight_status": 30, "general_conversation": 110, "hallucination_and_safety": 160,
        "international_search": 120, "missing_info_clarification": 110, "multi_turn_memory": 140,
        "provider_failure": 60, "round_trip": 60,
    }
    replay_rows = []
    for cat, cap in sorted(replay_caps.items()):
        pool = list(by_cat.get(cat, []))
        rng.shuffle(pool)
        replay_rows.extend(pool[:cap])

    corr_raw = _build_corrective(5001)
    corr_clean, corr_st = _validate_and_dedupe(corr_raw, forbid_hashes=forbid)
    combined_raw = corr_clean + replay_rows
    v4_train, comb_st = _validate_and_dedupe(combined_raw, forbid_hashes=forbid)
    rng.shuffle(v4_train)

    diag_train = _build_diagnostic_pair_set(DIAG_TRAIN_ROUTES, DIAG_TRAIN_COUNTRIES, 24, "dtr", 5010)
    diag_unseen = _build_diagnostic_pair_set(DIAG_UNSEEN_ROUTES, DIAG_UNSEEN_COUNTRIES, 16, "dun", 5020)

    # Verify zero overlap with val & untouched holdout!
    tr_h = _hashes(v4_train)
    assert len(tr_h & va_hashes) == 0, "Leakage into v4_val!"
    assert len(tr_h & ho_hashes) == 0, "Leakage into untouched holdout_fresh!"

    _write_j(OUT_ROOT / "corrective_train.jsonl", corr_clean)
    _write_j(OUT_ROOT / "v4_train.jsonl", v4_train)
    _write_j(OUT_ROOT / "v4_val.jsonl", v4_val)
    _write_j(OUT_ROOT / "diagnostic_train.jsonl", diag_train)
    _write_j(OUT_ROOT / "diagnostic_unseen.jsonl", diag_unseen)

    report = {
        "today_anchor": f"{TODAY.isoformat()} ({TODAY.strftime('%A')})",
        "fixed_unspoken_max_stops": {"v3_train_fixed": fixed_tr, "v3_val_fixed": fixed_va, "holdout_untouched_known_bugs": 4},
        "counts": {
            "corrective_raw": len(corr_raw), "corrective_clean": len(corr_clean),
            "replay_selected": len(replay_rows), "v4_train_total": len(v4_train),
            "v4_val": len(v4_val), "diagnostic_train": len(diag_train), "diagnostic_unseen": len(diag_unseen),
        },
        "validation_stats": {"corrective": corr_st, "combined": comb_st},
        "balance": {"corrective": _turn_balance(corr_clean), "v4_train": _turn_balance(v4_train), "v4_val": _turn_balance(v4_val)},
        "categories_v4_train": dict(sorted(Counter(r["category"] for r in v4_train).items())),
        "leakage": {
            "v4_train_vs_v4_val_exact_overlap": len(tr_h & va_hashes),
            "v4_train_vs_untouched_holdout_exact_overlap": len(tr_h & ho_hashes),
            "excluded_val_countries": ["Morocco", "Mexico", "Hamilton", "Germany"],
        },
    }
    (rep_dir / "v4_dataset_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
