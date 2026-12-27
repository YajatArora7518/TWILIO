"""Validated, typed, transactional deterministic reasoning engine.

Architectural invariants:
- ZERO `eval()` or dynamic code execution — pure `ast` evaluator using `Decimal`.
- Rejects non-finite values (`NaN`, `Infinity`, `-Infinity`), booleans-as-numbers, negative prices,
  negative/fractional stops, negative durations, and negative baggage.
- Currency-aware itinerary comparison: refuses to mix distinct currencies without supplied FX rates.
- Missing mandatory fields stay `None` — never defaulted to favorable assumptions (`airport_change=None` != `False`).
- Date arithmetic handles `OverflowError` and validates `1 <= year <= 9999` and `UTC-14:00..+14:00`.
- `TripMemory` performs transactional copy-validate-commit updates respecting negation, informational
  intent, hypotheticals, decimal budgets, `adults >= 1`, and `return_date >= departure_date`.
"""
from __future__ import annotations

import ast
import json
import math
import re
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any


def _to_finite_decimal(val: Any) -> Decimal | None:
    """Parse strictly finite Decimal from int/float/Decimal/numeric string; reject bool/NaN/Inf."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, float):
        return Decimal(str(val)) if math.isfinite(val) else None
    if isinstance(val, Decimal):
        return val if val.is_finite() else None
    if isinstance(val, int):
        return Decimal(val)
    if isinstance(val, str):
        cleaned = val.replace(",", "").strip()
        if not cleaned or cleaned.lower() in ("nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"):
            return None
        try:
            d = Decimal(cleaned)
            return d if d.is_finite() else None
        except InvalidOperation:
            return None
    return None


def _d(val: str | int | float | Decimal) -> Decimal:
    res = _to_finite_decimal(val)
    if res is None:
        raise ValueError(f"Non-finite or invalid decimal: {val!r}")
    return res


def _fmt_dec(val: Decimal, places: int | None = None) -> str:
    """Format Decimal with explicit sign preservation, including values in (-1, 0)."""
    if not val.is_finite():
        return "undefined"
    if val == 0:
        return "0" if places is None else f"{Decimal(0):.{places}f}"
    sign = "-" if val < 0 else ""
    av = abs(val)
    if places is not None:
        q = av.quantize(Decimal(10) ** -places, rounding=ROUND_HALF_UP)
        s = f"{q:,.{places}f}"
        if s.endswith(".00"):
            s = s[:-3]
        return f"{sign}{s}"
    if av == av.to_integral_value():
        return f"{sign}{int(av):,}"
    s = f"{av.normalize():f}"
    if "." in s:
        whole, frac = s.split(".", 1)
        return f"{sign}{int(whole):,}.{frac}"
    return f"{sign}{int(s):,}"


def _normalize_math_expr(expr: str) -> str:
    """Normalize Unicode arithmetic operators and dashes to ASCII Python operators."""
    out = (expr or "").strip()
    out = out.replace("×", "*").replace("⋅", "*").replace("÷", "/")
    out = out.replace("−", "-").replace("–", "-").replace("—", "-")
    out = out.replace("^", "**")
    return out


def _safe_eval_decimal(expr: str) -> Decimal | str | None:
    """Safely evaluate a pure arithmetic expression using AST + Decimal (NO eval)."""
    cleaned = _normalize_math_expr(expr)
    if not cleaned or not re.fullmatch(r"[\d\s+\-*/().]+", cleaned):
        return None
    if len(cleaned) > 160:
        return None
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError:
        return None

    def _eval(node: ast.AST) -> Decimal | str:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            d = _to_finite_decimal(node.value)
            return d if d is not None else "domain_error"
        if isinstance(node, ast.UnaryOp):
            operand = _eval(node.operand)
            if isinstance(operand, str):
                return operand
            if isinstance(node.op, ast.UAdd):
                return +operand
            if isinstance(node.op, ast.USub):
                return -operand
            return "unsupported"
        if isinstance(node, ast.BinOp):
            left = _eval(node.left)
            if isinstance(left, str):
                return left
            right = _eval(node.right)
            if isinstance(right, str):
                return right
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                if right == 0:
                    return "division_by_zero"
                return left / right
            if isinstance(node.op, ast.Pow):
                if abs(right) > 100 or abs(left) > 10000:
                    return "overflow"
                if right == right.to_integral_value():
                    exp_i = int(right)
                    if exp_i < 0:
                        if left == 0:
                            return "division_by_zero"
                        return Decimal(1) / (left ** (-exp_i))
                    return left ** exp_i
                if left < 0:
                    return "domain_error"
                if left == 0 and right < 0:
                    return "division_by_zero"
                try:
                    val = float(left) ** float(right)
                except OverflowError:
                    return "overflow"
                except ValueError:
                    return "domain_error"
                if isinstance(val, complex) or not math.isfinite(val):
                    return "domain_error"
                return Decimal(str(val))
            return "unsupported"
        return "unsupported"

    try:
        res = _eval(tree)
    except ZeroDivisionError:
        return "division_by_zero"
    except OverflowError:
        return "overflow"
    except (InvalidOperation, ValueError, TypeError):
        return "domain_error"
    if res == "unsupported":
        return None
    if isinstance(res, Decimal) and not res.is_finite():
        return "overflow"
    return res


def try_solve_math(text: str) -> str | None:
    """Solve deterministic arithmetic, signed percentage, FX, and group-fare calculations."""
    raw = (text or "").strip()
    low = raw.lower()
    if not raw:
        return None

    # 1. Pure expression prompts (strict full match — NO partial extraction from prose)
    m_expr = re.fullmatch(
        r"(?:calculate|evaluate|compute|what\s+is)\s+([\d\s+\-*/^().×⋅÷−–—]+?)\s*[?.!]*",
        raw,
        re.I,
    )
    if m_expr:
        expr_norm = _normalize_math_expr(m_expr.group(1))
        if any(op in expr_norm for op in ("+", "-", "*", "/")):
            res = _safe_eval_decimal(expr_norm)
            if res == "division_by_zero":
                return "Division by zero is undefined."
            if res == "domain_error":
                return "This operation is undefined in real numbers (invalid domain, such as a fractional root of a negative number)."
            if res == "overflow":
                return "The calculation overflows the supported numeric range."
            if isinstance(res, Decimal):
                return f"The answer is {_fmt_dec(res)}."

    # 2. Signed sum/diff of percentages (strict full-clause match)
    m_pct_pair = re.fullmatch(
        r"(?:calculate|evaluate|compute|what\s+is)?\s*"
        r"([+\-−–]?\d+(?:\.\d+)?)\s*%\s+of\s+([+\-−–]?[\d,]+(?:\.\d+)?)\s*([+\-−–])\s*"
        r"([+\-−–]?\d+(?:\.\d+)?)\s*%\s+of\s+([+\-−–]?[\d,]+(?:\.\d+)?)\s*[?.!]*",
        low,
    )
    if m_pct_pair:
        p1, v1, op, p2, v2 = [_normalize_math_expr(g) for g in m_pct_pair.groups()]
        t1 = (_d(p1) / Decimal(100)) * _d(v1)
        t2 = (_d(p2) / Decimal(100)) * _d(v2)
        ans = t1 + t2 if op == "+" else t1 - t2
        return f"The answer is {_fmt_dec(ans)}."

    # 3. Signed sequential % increase/decrease forward (strict full-clause match)
    m_seq_fwd = re.fullmatch(
        r"(?:calculate|compute|evaluate)?\s*([+\-−–]?[\d,]+(?:\.\d+)?)\s+(increased|decreased)\s+by\s+(\d+(?:\.\d+)?)\s*%\s*,?\s*then\s+(increased|decreased)\s+by\s+(\d+(?:\.\d+)?)\s*%[?.!]*",
        low,
    )
    if m_seq_fwd:
        base, d1, p1, d2, p2 = m_seq_fwd.groups()
        base_d = _d(_normalize_math_expr(base))
        f1 = Decimal(1) + (_d(p1) / 100 if d1 == "increased" else -_d(p1) / 100)
        f2 = Decimal(1) + (_d(p2) / 100 if d2 == "increased" else -_d(p2) / 100)
        ans = base_d * f1 * f2
        return f"The result is {_fmt_dec(ans)}."

    # 4. Reverse sequential % problem (supports signed final values)
    m_seq_rev = re.search(
        r"(?:a\s+number\s+)(increased|decreased)\s+by\s+(\d+(?:\.\d+)?)\s*%\s*,?\s*then\s+(increased|decreased)\s+by\s+(\d+(?:\.\d+)?)\s*%\s+(?:becomes|is|equals)\s+([+\-−–]?[\d,]+(?:\.\d+)?)",
        low,
    )
    if m_seq_rev:
        d1, p1, d2, p2, final_v = m_seq_rev.groups()
        f1 = Decimal(1) + (_d(p1) / 100 if d1 == "increased" else -_d(p1) / 100)
        f2 = Decimal(1) + (_d(p2) / 100 if d2 == "increased" else -_d(p2) / 100)
        denom = f1 * f2
        if denom == 0:
            return "Division by zero is undefined."
        ans = _d(_normalize_math_expr(final_v)) / denom
        return f"The original number is {_fmt_dec(ans)}."

    # 5. Sequential discounts + tax
    m_disc_tax = re.search(
        r"base\s+is\s+(?:inr|rs\.?|₹)?\s*([\d,]+(?:\.\d+)?).*?(\d+(?:\.\d+)?)\s*%\s*discount.*?(\d+(?:\.\d+)?)\s*%.*?discount.*?(\d+(?:\.\d+)?)\s*%\s*tax",
        low,
    )
    if m_disc_tax:
        base, d1, d2, tax = m_disc_tax.groups()
        tot = _d(base) * (1 - _d(d1) / 100) * (1 - _d(d2) / 100) * (1 + _d(tax) / 100)
        return f"After applying {d1}% and {d2}% sequential discounts plus {tax}% tax, the exact final price is INR {_fmt_dec(tot, 2)}."

    # 6. Group fare + child % + promo discount + tax + adult USD baggage + FX + budget
    m_grp = re.search(
        r"(\d+)\s+adults?\s+at\s+(?:inr|rs\.?|₹)\s*([\d,]+(?:\.\d+)?)\s+each,\s*"
        r"(\d+)\s+child(?:ren)?\s+at\s+(\d+(?:\.\d+)?)\s*%.*?"
        r"(\d+(?:\.\d+)?)\s*%\s*(?:promo\s+)?discount.*?"
        r"(\d+(?:\.\d+)?)\s*%\s*tax.*?"
        r"usd\s*([\d,]+(?:\.\d+)?)\s+baggage.*?"
        r"1\s*usd\s*=\s*(?:inr|rs\.?|₹)\s*([\d,]+(?:\.\d+)?).*?"
        r"budget\s+is\s+(?:inr|rs\.?|₹)\s*([\d,]+(?:\.\d+)?)",
        low,
    )
    if m_grp:
        ad, ba, ch, cp, dp, tp, bag_usd, fx, bud = m_grp.groups()
        base_total = _d(ad) * _d(ba) + _d(ch) * (_d(ba) * _d(cp) / 100)
        after_disc = base_total * (1 - _d(dp) / 100)
        with_tax = after_disc * (1 + _d(tp) / 100)
        bag_inr = _d(ad) * _d(bag_usd) * _d(fx)
        grand = (with_tax + bag_inr).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        bud_d = _d(bud)
        fits = grand <= bud_d
        verdict = (
            f"Yes, it fits within the INR {_fmt_dec(bud_d, 2)} budget (INR {_fmt_dec(bud_d - grand, 2)} remaining)."
            if fits
            else f"No, it does not fit the INR {_fmt_dec(bud_d, 2)} budget (INR {_fmt_dec(grand - bud_d, 2)} over)."
        )
        return f"Exact grand total: INR {_fmt_dec(grand, 2)} (taxed base INR {_fmt_dec(with_tax, 2)} + baggage INR {_fmt_dec(bag_inr, 2)}). {verdict}"

    # 7. Multi-currency Option A (EUR) vs Option B (GBP) comparison
    m_fx_cmp = re.search(
        r"1\s*eur\s*=\s*(?:inr|rs\.?|₹)\s*([\d,]+(?:\.\d+)?).*?"
        r"1\s*gbp\s*=\s*(?:inr|rs\.?|₹)\s*([\d,]+(?:\.\d+)?).*?"
        r"option\s+a\s+costs?\s+eur\s*([\d,]+(?:\.\d+)?)\s+plus\s+(?:inr|rs\.?|₹)\s*([\d,]+(?:\.\d+)?).*?"
        r"option\s+b\s+costs?\s+gbp\s*([\d,]+(?:\.\d+)?)",
        low,
    )
    if m_fx_cmp:
        eur_fx, gbp_fx, a_eur, a_bag, b_gbp = m_fx_cmp.groups()
        tot_a = (_d(a_eur) * _d(eur_fx) + _d(a_bag)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        tot_b = (_d(b_gbp) * _d(gbp_fx)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        winner = "Option A" if tot_a < tot_b else ("Option B" if tot_b < tot_a else "Tie")
        return f"Option A total: INR {_fmt_dec(tot_a, 2)}. Option B total: INR {_fmt_dec(tot_b, 2)}. Lower total cost: {winner}."

    # 8. Simple adult + tax + USD baggage + budget
    m_simp = re.search(
        r"(\d+)\s+adults?\s+at\s+(?:inr|rs\.?|₹)\s*([\d,]+(?:\.\d+)?)\s+each\s*\+\s*(\d+(?:\.\d+)?)\s*%\s*tax\s*\+\s*usd\s*([\d,]+(?:\.\d+)?)\s+baggage.*?"
        r"1\s*usd\s*=\s*(?:inr|rs\.?|₹)\s*([\d,]+(?:\.\d+)?).*?"
        r"budget\s*=\s*(?:inr|rs\.?|₹)\s*([\d,]+(?:\.\d+)?)",
        low,
    )
    if m_simp:
        ad, ba, tp, bag_usd, fx, bud = m_simp.groups()
        grand = (_d(ad) * _d(ba) * (1 + _d(tp) / 100) + _d(ad) * _d(bag_usd) * _d(fx)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        bud_d = _d(bud)
        fits_txt = "fits the budget" if grand <= bud_d else "does not fit the budget"
        return f"Total INR cost: INR {_fmt_dec(grand, 2)}. It {fits_txt} (budget INR {_fmt_dec(bud_d, 2)})."

    return None


def _parse_iso_date_safe(iso_str: str) -> tuple[date | None, str | None]:
    """Validate YYYY-MM-DD safely without raising ValueError."""
    try:
        return date.fromisoformat(iso_str), None
    except ValueError as exc:
        m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", iso_str)
        if m:
            y, mo, da = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if mo == 2 and da == 29:
                return None, f"{iso_str} is not a valid calendar date ({y} is not a leap year; February has 28 days)."
        return None, f"{iso_str} is not a valid calendar date ({exc})."


def _parse_utc_tz_safe(sign: str, hh: str, mm: str) -> tuple[timezone | None, str | None]:
    """Validate UTC offset hours (0..14) and minutes (0..59) safely."""
    h_i, m_i = int(hh), int(mm)
    if m_i < 0 or m_i >= 60:
        return None, f"Invalid UTC offset UTC{sign}{hh}:{mm} (minutes must be 00..59)."
    total_min = h_i * 60 + m_i
    if total_min > 14 * 60:
        return None, f"Invalid UTC offset UTC{sign}{hh}:{mm} (offset must be within UTC-14:00 to UTC+14:00)."
    if sign == "-":
        total_min = -total_min
    return timezone(timedelta(minutes=total_min)), None


def try_solve_temporal(text: str) -> str | None:
    """Solve deterministic UTC-offset flights, leap-year rules, weekday math, and overflow-safe date deltas."""
    raw = (text or "").strip()
    low = raw.lower()
    if not raw:
        return None

    # 1. Departure with UTC offset + duration + destination UTC offset
    m_tz = re.search(
        r"utc\s*([+\-])(\d{1,2}):(\d{2}).*?(\d{4}-\d{2}-\d{2})\s+(?:at\s+)?(\d{1,2}:\d{2}).*?"
        r"(\d+)\s*(?:hours?|h)\s*(?:and\s*)?(\d+)\s*(?:minutes?|mins?|m).*?"
        r"utc\s*([+\-])(\d{1,2}):(\d{2})",
        low,
    )
    if not m_tz:
        m_tz = re.search(
            r"utc\s*([+\-])(\d{1,2}):(\d{2})\s+on\s+(\d{4}-\d{2}-\d{2})\s+at\s+(\d{1,2}:\d{2}).*?"
            r"(\d+)\s*(?:hours?|h)\s*(?:and\s*)?(\d+)\s*(?:minutes?|mins?|m).*?"
            r"utc\s*([+\-])(\d{1,2}):(\d{2})",
            low,
        )
    if m_tz:
        os_, oh, om, dep_date_s, dep_time_s, dh_, dm_, ds_, dh, dm = m_tz.groups()
        orig_tz, err_o = _parse_utc_tz_safe(os_, oh, om)
        if err_o or orig_tz is None:
            return err_o or "Invalid origin UTC offset."
        dest_tz, err_d = _parse_utc_tz_safe(ds_, dh, dm)
        if err_d or dest_tz is None:
            return err_d or "Invalid destination UTC offset."
        dep_d, err_dt = _parse_iso_date_safe(dep_date_s)
        if err_dt or dep_d is None:
            return err_dt or "Invalid departure date."
        h, mi = [int(x) for x in dep_time_s.split(":")]
        if h >= 24 or mi >= 60:
            return f"Invalid departure time '{dep_time_s}' (hours must be 00..23, minutes 00..59)."
        try:
            dep_dt = datetime(dep_d.year, dep_d.month, dep_d.day, h, mi, tzinfo=orig_tz)
            arr_dt = (dep_dt + timedelta(hours=int(dh_), minutes=int(dm_))).astimezone(dest_tz)
        except OverflowError:
            return "The resulting arrival date is outside the supported calendar range (year 0001..9999)."
        return f"Local arrival time: {arr_dt.strftime('%Y-%m-%d %H:%M')}."

    # 2. Leap year / century check
    m_leap = re.search(r"\bis\s+(?:the\s+year\s+)?(\d{4})\s+a\s+leap\s+year\b", low)
    if m_leap:
        yr = int(m_leap.group(1))
        if yr < 1 or yr > 9999:
            return f"Year {yr} is outside the supported calendar range (0001..9999)."
        if yr % 400 == 0:
            return f"Yes, {yr} is a leap year because it is divisible by 400."
        if yr % 100 == 0:
            return f"No, {yr} is not a leap year because century years divisible by 100 are not leap years unless divisible by 400."
        if yr % 4 == 0:
            return f"Yes, {yr} is a leap year because it is divisible by 4 and not a century year."
        return f"No, {yr} is not a leap year."

    # 3. Date + N days / day after tomorrow (overflow-safe)
    m_plus = re.search(r"today\s+is\s+(\d{4}-\d{2}-\d{2}).*?(day\s+after\s+tomorrow|(\d+)\s+days?\s+(?:later|from\s+today))", low)
    if m_plus:
        d_s = m_plus.group(1)
        base_d, err = _parse_iso_date_safe(d_s)
        if err or base_d is None:
            return err or "Invalid date."
        n = 2 if "day after tomorrow" in m_plus.group(2) else int(m_plus.group(3))
        if n > 3_650_000:
            return "The date offset exceeds the supported calendar range (year 0001..9999)."
        try:
            tgt = base_d + timedelta(days=n)
        except OverflowError:
            return "The resulting date is outside the supported calendar range (year 0001..9999)."
        return f"{n} day(s) after {d_s} is {tgt.isoformat()} ({tgt.strftime('%B %d, %Y').replace(' 0', ' ')})."

    # 4. Days between two ISO dates
    m_between = re.search(r"how\s+many\s+days\s+(?:are\s+)?between\s+(\d{4}-\d{2}-\d{2})\s+and\s+(\d{4}-\d{2}-\d{2})", low)
    if m_between:
        d1, e1 = _parse_iso_date_safe(m_between.group(1))
        if e1 or d1 is None:
            return e1 or "Invalid start date."
        d2, e2 = _parse_iso_date_safe(m_between.group(2))
        if e2 or d2 is None:
            return e2 or "Invalid end date."
        diff = abs((d2 - d1).days)
        return f"There are {diff} days between {d1.isoformat()} and {d2.isoformat()}."

    # 5. Day of week for target ISO date
    m_dow = re.search(r"what\s+day\s+of\s+the\s+week\s+is\s+(\d{4}-\d{2}-\d{2})", low)
    if m_dow:
        d, err = _parse_iso_date_safe(m_dow.group(1))
        if err or d is None:
            return err or "Invalid date."
        return f"{d.isoformat()} is a {d.strftime('%A')}."

    return None


@dataclass(frozen=True)
class ItineraryCandidate:
    """Strictly typed candidate; missing fields remain `None` (never favorable defaults)."""

    id: str
    price: Decimal
    currency: str | None
    stops: int | None
    duration_min: Decimal | None
    bag_kg: Decimal | None
    bag: bool | None
    airport_change: bool | None


def _extract_json_array(text: str) -> list[dict[str, Any]] | None:
    """Structurally extract the first JSON array of objects using JSONDecoder (whitespace-safe)."""
    decoder = json.JSONDecoder()
    idx = 0
    while True:
        pos = text.find("[", idx)
        if pos == -1:
            return None
        try:
            obj, _ = decoder.raw_decode(text, pos)
            if isinstance(obj, list) and obj and all(isinstance(x, dict) for x in obj):
                return obj
        except json.JSONDecodeError:
            pass
        idx = pos + 1


def _parse_nonneg_int(val: Any) -> int | None:
    d = _to_finite_decimal(val)
    if d is None or d < 0 or d != d.to_integral_value():
        return None
    return int(d)


def _normalize_candidate(raw: dict[str, Any]) -> ItineraryCandidate | None:
    """Validate and coerce candidate; reject negative, fractional stops, NaN/Inf, or malformed rows."""
    cid = raw.get("id") or raw.get("code")
    if not isinstance(cid, (str, int)) or isinstance(cid, bool) or not str(cid).strip():
        return None
    price = _to_finite_decimal(raw.get("price_inr") if "price_inr" in raw else raw.get("price"))
    if price is None or price < 0:
        return None
    # Explicit currency (do NOT invent one if absent on mixed-currency sets)
    cur_raw = raw.get("currency")
    cur = str(cur_raw).strip().upper() if isinstance(cur_raw, str) and cur_raw.strip() else ("INR" if "price_inr" in raw else None)

    stops_raw = raw.get("stops")
    stops: int | None = None
    if stops_raw is not None:
        stops = _parse_nonneg_int(stops_raw)
        if stops is None:
            return None  # Reject negative or fractional stops (e.g. -1 or 1.5)

    dur_raw = raw.get("duration_min") if "duration_min" in raw else raw.get("dur")
    dur: Decimal | None = None
    if dur_raw is not None:
        dur = _to_finite_decimal(dur_raw)
        if dur is None or dur < 0:
            return None

    bag_kg_raw = raw.get("bag_kg")
    bag_kg: Decimal | None = None
    if bag_kg_raw is not None:
        bag_kg = _to_finite_decimal(bag_kg_raw)
        if bag_kg is None or bag_kg < 0:
            return None

    bag_bool = raw.get("bag") if isinstance(raw.get("bag"), bool) else None

    ap_raw = raw.get("airport_change")
    ap_chg: bool | None = None
    if isinstance(ap_raw, bool):
        ap_chg = ap_raw
    elif isinstance(ap_raw, str) and ap_raw.strip().lower() in ("true", "false"):
        ap_chg = ap_raw.strip().lower() == "true"

    return ItineraryCandidate(
        id=str(cid).strip(),
        price=price,
        currency=cur,
        stops=stops,
        duration_min=dur,
        bag_kg=bag_kg,
        bag=bag_bool,
        airport_change=ap_chg,
    )


def _priority_key(rule_text: str, c: ItineraryCandidate) -> tuple[Decimal, Decimal]:
    """Derive ranking sort key from actual rule text instead of hardcoded cheapest."""
    rt = (rule_text or "").lower()
    dur_val = c.duration_min if c.duration_min is not None else Decimal("Infinity")
    if any(w in rt for w in ("fastest", "shortest duration", "shortest", "least time", "minimum duration")):
        return (dur_val, c.price)
    return (c.price, dur_val)


def _satisfies_rule_constraints(
    c: ItineraryCandidate,
    *,
    budget: Decimal | None,
    max_stops: int | None,
    no_airport_change: bool,
    min_bag_kg: Decimal | None,
    require_bag_bool: bool,
    max_duration_lt: Decimal | None = None,
) -> bool:
    """Evaluate all constraints strictly — missing mandatory fields NEVER pass favorably."""
    if budget is not None and c.price > budget:
        return False
    if max_stops is not None:
        if c.stops is None or c.stops > max_stops:
            return False
    if no_airport_change:
        if c.airport_change is None or c.airport_change is True:
            return False
    if min_bag_kg is not None:
        if c.bag_kg is None or c.bag_kg < min_bag_kg:
            return False
    if require_bag_bool:
        if c.bag is not True:
            return False
    if max_duration_lt is not None:
        if c.duration_min is None or c.duration_min >= max_duration_lt:
            return False
    return True


def try_solve_itinerary_json(text: str) -> str | None:
    """Deterministically solve structured JSON itinerary optimization puzzles with full validation."""
    raw = (text or "").strip()
    if "[" not in raw or "{" not in raw:
        return None
    raw_candidates = _extract_json_array(raw)
    if not raw_candidates:
        return None
    candidates = [nc for r in raw_candidates if (nc := _normalize_candidate(r)) is not None]
    if not candidates:
        return "No valid itinerary candidates could be parsed (negative, fractional, non-finite, or malformed fields)."

    # Currency-aware check: never compare mixed currencies without explicit conversion rates
    distinct_currencies = {c.currency for c in candidates if c.currency is not None}
    if len(distinct_currencies) > 1:
        cur_list = ", ".join(sorted(distinct_currencies))
        return f"Cannot compare itineraries across multiple currencies ({cur_list}) without verified exchange rates."

    low = raw.lower()
    m_bud = re.search(r"(?:budget(?:\s+cap)?(?:\s+is)?|price\s*<=)\s*(?:inr|rs\.?|usd|eur|gbp|₹)?\s*([\d,]+(?:\.\d+)?)", low)
    budget = _to_finite_decimal(m_bud.group(1)) if m_bud else None

    m_stops = re.search(r"stops?\s*<=\s*(\d+)", low)
    max_stops = int(m_stops.group(1)) if m_stops else None

    # Rule 1 / Rule 2 / Rule 3 logic puzzle
    if "rule 1" in low and ("airport_change" in low or "airport change" in low):
        m_r1 = re.search(r"rule\s*1\s*:\s*(.*?)(?:rule\s*2\s*:|$)", low, flags=re.S)
        r1_text = m_r1.group(1) if m_r1 else low
        m_r2 = re.search(r"rule\s*2\s*:\s*(.*?)(?:rule\s*3\s*:|$)", low, flags=re.S)
        r2_text = m_r2.group(1) if m_r2 else ""

        r1_stops_m = re.search(r"stops?\s*<=\s*(\d+)", r1_text)
        r1_stops = int(r1_stops_m.group(1)) if r1_stops_m else (1 if "stops" in r1_text else max_stops)
        r1_no_ap = "no airport" in r1_text or "without airport change" in r1_text
        r1 = [
            c for c in candidates
            if _satisfies_rule_constraints(
                c,
                budget=budget if "budget" in r1_text or "price" in r1_text else None,
                max_stops=r1_stops,
                no_airport_change=r1_no_ap,
                min_bag_kg=None,
                require_bag_bool=False,
            )
        ]
        if r1:
            win = min(r1, key=lambda x: _priority_key(r1_text, x))
            return f"{win.id} wins under Rule 1 (price {_fmt_dec(win.price)}, duration {_fmt_dec(win.duration_min) if win.duration_min is not None else 'unknown'} min, stops {win.stops})."
        if r2_text:
            m_lim = re.search(r"(?:strictly\s+)?under\s+(\d+(?:\.\d+)?)\s+minutes", r2_text)
            r2_dur_lt = _to_finite_decimal(m_lim.group(1)) if m_lim else None
            r2_stops_m = re.search(r"stops?\s*<=\s*(\d+)", r2_text)
            r2_stops = int(r2_stops_m.group(1)) if r2_stops_m else None
            r2_no_ap = "no airport" in r2_text or "without airport change" in r2_text
            r2_bud = budget if ("budget" in r2_text or "price" in r2_text) else None
            r2 = [
                c for c in candidates
                if _satisfies_rule_constraints(
                    c,
                    budget=r2_bud,
                    max_stops=r2_stops,
                    no_airport_change=r2_no_ap,
                    min_bag_kg=None,
                    require_bag_bool=False,
                    max_duration_lt=r2_dur_lt,
                )
            ]
            if r2:
                win = min(r2, key=lambda x: _priority_key(r2_text or "fastest", x))
                return f"{win.id} wins under Rule 2 (duration {_fmt_dec(win.duration_min) if win.duration_min is not None else 'unknown'} min, price {_fmt_dec(win.price)})."
        return "NO VALID ITINERARY satisfies Rule 1 or Rule 2."

    # Mandatory constraints + baggage/stops + preference order
    if any(k in low for k in ("bag_kg", "baggage included", "checked baggage", "stops <=", "stops<=")):
        m_bag = re.search(r"checked\s+baggage\s*>=\s*(\d+(?:\.\d+)?)\s*kg", low)
        min_bag = _to_finite_decimal(m_bag.group(1)) if m_bag else None
        need_bag_bool = "baggage included = true" in low
        feasible = [
            c for c in candidates
            if _satisfies_rule_constraints(
                c,
                budget=budget,
                max_stops=max_stops,
                no_airport_change=("no airport change" in low),
                min_bag_kg=min_bag,
                require_bag_bool=need_bag_bool,
            )
        ]
        if not feasible:
            return "NONE — no feasible itinerary satisfies all mandatory constraints."
        win = min(feasible, key=lambda x: _priority_key(low, x))
        return f"The winning itinerary is {win.id} (price {_fmt_dec(win.price)}, stops {win.stops})."

    return None


_INFORMATIONAL_Q_RE = re.compile(
    r"^\s*(?:what\s+(?:is|are|does|do|means?)|explain|define|describe|tell\s+me\s+about|"
    r"meaning\s+of|difference\s+between|how\s+does|why\s+(?:do|does|is|are))\b",
    re.I,
)
_NEGATED_MUTATION_RE = re.compile(
    r"\b(?:don'?t|do\s+not|never|not|avoid|skip)\s+(?:want|make|change|switch|set|update|pick|use|fly|book)\b",
    re.I,
)


@dataclass
class TripMemory:
    """Transactional structured pre-search trip state surviving conversation history trimming."""

    origin: str | None = None
    destination: str | None = None
    departure_date: str | None = None
    return_date: str | None = None
    adults: int | None = None
    cabin_class: str | None = None
    max_stops: int | None = None
    max_budget: Decimal | None = None
    currency: str = "INR"
    baggage_required: bool = False
    confirmed_notes: list[str] = field(default_factory=list)
    last_tz_arrival: str | None = None
    last_pricing_summary: str | None = None
    last_validation_error: str | None = None

    def clear(self) -> None:
        self.origin = None
        self.destination = None
        self.departure_date = None
        self.return_date = None
        self.adults = None
        self.cabin_class = None
        self.max_stops = None
        self.max_budget = None
        self.currency = "INR"
        self.baggage_required = False
        self.confirmed_notes.clear()
        self.last_tz_arrival = None
        self.last_pricing_summary = None
        self.last_validation_error = None

    def is_hypothetical(self, text: str) -> bool:
        low = (text or "").lower()
        return any(
            kw in low
            for kw in (
                "hypothetically", "what if", "don't confirm", "do not confirm",
                "don't change my trip", "not this trip", "unrelated", "someday",
            )
        )

    def is_informational(self, text: str) -> bool:
        raw = (text or "").strip()
        if not raw:
            return False
        if _INFORMATIONAL_Q_RE.search(raw):
            if not re.search(r"\b(?:change|switch|set|update|make\s+it|book)\b", raw, re.I):
                return True
        return False

    def is_negated_mutation(self, text: str) -> bool:
        raw = (text or "").strip()
        if not raw:
            return False
        # Pure negation guard (skip when the sentence also contains an explicit "instead/revert/change to" override)
        if _NEGATED_MUTATION_RE.search(raw) and not re.search(r"\b(?:instead|revert|but\s+(?:change|make|set|switch))\b", raw, re.I):
            return True
        return False

    def update_from_user_text(self, text: str) -> bool:
        """Transactionally parse, validate, and commit state updates.

        Returns True if committed cleanly, False if ignored or rejected by validation
        (leaving existing confirmed state completely untouched!).
        """
        raw = (text or "").strip()
        self.last_validation_error = None
        if not raw or self.is_hypothetical(raw) or self.is_informational(raw) or self.is_negated_mutation(raw):
            return False
        low = raw.lower()

        # Stage into copy so failed validation NEVER partially mutates state
        staged = replace(self, confirmed_notes=list(self.confirmed_notes))

        # Route on initial confirmation
        m_route = re.search(
            r"\b(?:remember|confirmed\s+requirement|plan\s+my\s+trip).*?:\s*([A-Za-z .'\-]+?(?:\s*\([A-Z]{3}\))?)\s+to\s+([A-Za-z .'\-]+?(?:\s*\([A-Z]{3}\))?)(?:,|\s+departing|\s+on)",
            raw,
            re.I,
        )
        if m_route:
            staged.origin = m_route.group(1).strip()
            staged.destination = m_route.group(2).strip()

        # Explicit single-field route mutations
        m_chg_orig = re.search(r"\bchange\s+(?:my\s+|the\s+)?origin\s+to\s+([A-Za-z .'\-]+?(?:\s*\([A-Z]{3}\))?)(?:[.,]|$)", raw, re.I)
        if m_chg_orig:
            staged.origin = m_chg_orig.group(1).strip()
        m_chg_dest = re.search(r"\bchange\s+(?:my\s+|the\s+)?destination\s+to\s+([A-Za-z .'\-]+?(?:\s*\([A-Z]{3}\))?)(?:[.,]|$)", raw, re.I)
        if m_chg_dest:
            staged.destination = m_chg_dest.group(1).strip()

        # Independent return_date vs departure_date validation & mutation
        m_ret = re.search(r"\b(?:return(?:ing)?\s+(?:date\s+)?(?:to|on)?|change\s+(?:the\s+)?return\s+date\s+to)\s*(\d{4}-\d{2}-\d{2})\b", low)
        m_dep = re.search(r"\b(?:depart(?:ing|ure)?\s+(?:date\s+)?(?:to|on)?|change\s+(?:the\s+)?departure\s+date\s+to)\s*(\d{4}-\d{2}-\d{2})\b", low)
        if m_ret:
            rd, err = _parse_iso_date_safe(m_ret.group(1))
            if err or rd is None:
                self.last_validation_error = err or "Invalid return date."
                return False
            staged.return_date = rd.isoformat()
        if m_dep:
            dd, err = _parse_iso_date_safe(m_dep.group(1))
            if err or dd is None:
                self.last_validation_error = err or "Invalid departure date."
                return False
            staged.departure_date = dd.isoformat()
        if not m_ret and not m_dep:
            m_date = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", raw)
            if m_date and ("remember" in low or "confirmed" in low or "plan my trip" in low):
                dd, err = _parse_iso_date_safe(m_date.group(1))
                if err or dd is None:
                    self.last_validation_error = err or "Invalid departure date."
                    return False
                staged.departure_date = dd.isoformat()

        # Cross-field date consistency check
        if staged.departure_date and staged.return_date and staged.return_date < staged.departure_date:
            self.last_validation_error = (
                f"Return date ({staged.return_date}) cannot be earlier than departure date ({staged.departure_date})."
            )
            return False

        # Adults validation (reject negative/zero)
        m_bad_ad = re.search(r"(?:^|\s)(-\s*\d+|0)\s+adults?\b", low)
        if m_bad_ad:
            self.last_validation_error = "Passenger count must be at least 1 adult."
            return False
        m_ad = re.search(r"\b(\d+)\s+adults?\b", low)
        if m_ad:
            ad_val = int(m_ad.group(1))
            if ad_val < 1:
                self.last_validation_error = "Passenger count must be at least 1 adult."
                return False
            staged.adults = ad_val

        # Cabin class (respect explicit revert)
        m_rev = re.search(r"\brevert\s+(?:cabin\s+)?(?:back\s+)?to\s+(economy|premium\s+economy|business|first)\b", low)
        if m_rev:
            staged.cabin_class = m_rev.group(1)
        elif re.search(r"\bpremium\s+economy\b", low):
            staged.cabin_class = "premium economy"
        elif re.search(r"\bbusiness(?:\s+class)?\b", low):
            staged.cabin_class = "business"
        elif re.search(r"\bfirst\s+class\b", low):
            staged.cabin_class = "first"
        elif re.search(r"\beconomy(?:\s+class)?\b", low):
            staged.cabin_class = "economy"

        # Stops (replace, update, or clear)
        if re.search(r"\b(?:any\s+(?:number\s+of\s+)?stops?|clear\s+stops?|no\s+stop\s+limit|connecting\s+(?:flights?\s+)?(?:are|is)\s+(?:fine|ok|okay))\b", low):
            staged.max_stops = None
        elif re.search(r"\b(?:one|1)\s+stop\s+(?:is\s+)?(?:fine|ok|okay|allowed)|(?:at\s+most|max(?:imum)?)\s+(?:one|1)\s+stop\b", low):
            staged.max_stops = 1
        elif re.search(r"\b(?:two|2)\s+stops?\s+(?:is|are\s+)?(?:fine|ok|okay|allowed)|(?:at\s+most|max(?:imum)?)\s+(?:two|2)\s+stops?\b", low):
            staged.max_stops = 2
        elif re.search(r"\bnonstop\s+only|\b0\s+stops?\b|\bno\s+stops?\b", low):
            staged.max_stops = 0

        # Baggage
        if re.search(r"\bchecked\s+bag\s+required|\bbag(?:gage)?\s+required\b", low):
            staged.baggage_required = True

        # Budget (decimal-safe, reject negative, support clearing)
        if re.search(r"\b(?:clear\s+(?:the\s+)?budget|remove\s+(?:the\s+)?budget|no\s+budget\s+limit)\b", low):
            staged.max_budget = None
        else:
            m_bud = re.search(
                r"\b(?:budget|max(?:imum)?(?:\s+total)?\s+budget)\s*(?:is|to|of|=)?\s*(inr|rs\.?|usd|eur|gbp|₹)?\s*([+\-−]?[\d,]+(?:\.\d+)?)\b",
                low,
            )
            if m_bud:
                bud_d = _to_finite_decimal(_normalize_math_expr(m_bud.group(2)))
                if bud_d is None or bud_d < 0:
                    self.last_validation_error = "Budget must be a non-negative finite number."
                    return False
                cur = (m_bud.group(1) or "INR").upper().replace("₹", "INR").replace("RS.", "INR").replace("RS", "INR")
                staged.currency = cur or "INR"
                staged.max_budget = bud_d

        # Atomic commit
        self.origin = staged.origin
        self.destination = staged.destination
        self.departure_date = staged.departure_date
        self.return_date = staged.return_date
        self.adults = staged.adults
        self.cabin_class = staged.cabin_class
        self.max_stops = staged.max_stops
        self.max_budget = staged.max_budget
        self.currency = staged.currency
        self.baggage_required = staged.baggage_required
        self.confirmed_notes = staged.confirmed_notes
        return True

    def has_trip_state(self) -> bool:
        return bool(self.origin or self.destination or self.departure_date or self.return_date or self.max_budget is not None)

    def format_recall(self) -> str | None:
        if not self.has_trip_state():
            return None
        parts = []
        if self.origin:
            parts.append(f"Origin: {self.origin}")
        if self.destination:
            parts.append(f"Destination: {self.destination}")
        if self.departure_date:
            parts.append(f"Date: {self.departure_date}")
        if self.return_date:
            parts.append(f"Return: {self.return_date}")
        if self.adults is not None:
            parts.append(f"Adults: {self.adults}")
        if self.cabin_class:
            parts.append(f"Cabin: {self.cabin_class}")
        if self.max_stops == 0:
            parts.append("Stops: nonstop only")
        elif self.max_stops is not None:
            parts.append(f"Stops: up to {self.max_stops}")
        if self.baggage_required:
            parts.append("Baggage: checked bag required")
        if self.max_budget is not None:
            parts.append(f"Budget: {self.currency} {_fmt_dec(self.max_budget)}")
        return "Confirmed trip state — " + ", ".join(parts) + "."
