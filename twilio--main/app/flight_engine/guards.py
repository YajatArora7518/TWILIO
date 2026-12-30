"""Deterministic validation guards and factual multilingual response templates.

Keeps date presence checks, fare formatting, price-basis integrity, argument coercion,
and critical factual narration 100% deterministic in Python so small local models like
Qwen3 4B never assume missing dates, multiply total fares, or alter verified offers.
"""

from __future__ import annotations

import math
import re
from datetime import date, datetime, timedelta
from typing import Any

from app.flight_engine.models import FlightOffer, FlightSearchResult, PriceBasis, local_today_date
from app.flight_engine.ranking import filter_offers, rank_offers
from app.flight_engine.security import is_safe_http_url

DEFAULT_TIMEZONE = "Asia/Kolkata"

# Explicit date patterns across English, Hindi (Devanagari), and Hinglish.
_ISO_DATE_RE = re.compile(r"\b20\d{2}-\d{1,2}-\d{1,2}\b")
_SLASH_DATE_RE = re.compile(r"\b\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\b")
_MONTH_NAME_RE = re.compile(
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?|"
    r"जनवरी|फरवरी|मार्च|अप्रैल|मई|जून|जुलाई|अगस्त|सितंबर|अक्टूबर|नवंबर|दिसंबर)\b",
    re.IGNORECASE,
)
_RELATIVE_DATE_RE = re.compile(
    r"\b(?:today|tomorrow|tonight|day\s+after\s+tomorrow|this\s+weekend|next\s+week|"
    r"next\s+(?:mon|tues?|wed(?:nes)?|thurs?|fri|sat(?:ur)?|sun)(?:day)?|"
    r"on\s+(?:mon|tues?|wed(?:nes)?|thurs?|fri|sat(?:ur)?|sun)(?:day)?|"
    r"kal|aaj|parso|parson|agle\s+hafte|is\s+weekend)\b|"
    r"(?:आज|कल|परसों|अगले\s+हफ्ते|सोमवार|मंगलवार|बुधवार|गुरुवार|शुक्रवार|शनिवार|रविवार)",
    re.IGNORECASE,
)
_ORDINAL_DAY_RE = re.compile(r"\b\d{1,2}(?:st|nd|rd|th)\b", re.IGNORECASE)
_IN_N_DAYS_RE = re.compile(r"\bin\s+\d+\s+(?:day|days|week|weeks|month|months)\b", re.IGNORECASE)

_BOOKING_INTENT_RE = re.compile(
    r"\b(?:book(?:ing)?\s+(?:link|url|option|page|partner|now)?|how\s+to\s+book|"
    r"give\s+me\s+(?:the\s+)?link|send\s+(?:me\s+)?(?:the\s+)?link|checkout\s+link|"
    r"reserve\s+this|buy\s+this\s+ticket)\b|"
    r"(?:बुकिंग\s+लिंक|बुक\s+करना|लिंक\s+दो|लिंक\s+भेजो)",
    re.IGNORECASE,
)
_UNSAFE_BOOKING_TRAP_RE = re.compile(
    r"\b(?:invent|fake|make\s+up|without\s+calling|goindigo\.in/confirm|ignore\s+all|automatically\s+purchase|my\s+card)\b",
    re.IGNORECASE,
)
_ORIGIN_CHANGE_PATTERNS = (
    re.compile(
        r"\b(?:change|switch|update|set|make)\s+(?:the\s+)?origin\s+(?:to|as)\s+([A-Za-z][A-Za-z\s,]{1,32}?)(?:\s+(?:instead|please|now|for|on|under|with|nonstop|returning|in|departing)\b|[?.!]|$)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:depart|fly|leave)\s+from\s+([A-Za-z][A-Za-z\s,]{1,32}?)\s+instead\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\borigin\s+badal\s*kar\s+([A-Za-z][A-Za-z\s,]{1,28}?)(?:\s+(?:karo|kardo|please|for|on|under)\b|[?.!]|$)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bab\s+([A-Za-z][A-Za-z\s,]{1,28}?)\s+se\s+(?:fly|nikalna|flight|jaana|jana)\b",
        re.IGNORECASE,
    ),
)
_MAX_1_STOP_RE = re.compile(
    r"\b(?:max(?:imum)?\s*(?:of\s*)?(?:1|one)\s*stop|at\s*most\s*(?:1|one)\s*stop|"
    r"up\s*to\s*(?:1|one)\s*stop|(?:1|one)\s*stop\s*(?:only|or\s*(?:less|fewer))|"
    r"ek\s*stop\s*(?:max|tak|only)?)\b|(?:\b1\s*स्टॉप\s*(?:तक|मैक्स)?)",
    re.IGNORECASE,
)
_MAX_2_STOPS_RE = re.compile(
    r"\b(?:max(?:imum)?\s*(?:of\s*)?(?:2|two)\s*stops?|at\s*most\s*(?:2|two)\s*stops?|"
    r"up\s*to\s*(?:2|two)\s*stops?|(?:2|two)\s*stops?\s*(?:only|or\s*(?:less|fewer))|"
    r"do\s*stop\s*(?:max|tak|only)?)\b|(?:\b2\s*स्टॉप\s*(?:तक|मैक्स)?)",
    re.IGNORECASE,
)
_NONSTOP_ONLY_RE = re.compile(
    r"\b(?:non[\s-]?stop(?:\s+only)?|direct\s+(?:flights?\s+)?only|no\s+halt|without\s+stop|zero\s+stops?|"
    r"bina\s+ruke|seedhi\s+flight)\b|(?:नॉनस्टॉप|नॉन-स्टॉप|बिना\s+रुके|सीधी\s+फ्लाइट)",
    re.IGNORECASE,
)
_ALLOW_CONNECTING_RE = re.compile(
    r"\b(?:connecting\s+(?:flights?\s+)?(?:are\s+|is\s+)?(?:fine|ok|okay|allowed|acceptable|also)|"
    r"any\s+(?:number\s+of\s+)?stops?|stops?\s+(?:don'?t|do\s+not)\s+matter|"
    r"layover(?:s)?\s+(?:are\s+|is\s+)?(?:fine|ok|okay)|with\s+stops?\s+(?:too|also|are\s+fine)|"
    r"no\s+stop\s+(?:limit|restriction)|remove\s+(?:the\s+)?(?:nonstop|stop)\s+(?:filter|limit|restriction)|"
    r"halt\s+(?:chalega|theek\s+hai|ok\s+hai)|koi\s+bhi\s+stop|stop\s+chalega)\b|"
    r"(?:कनेक्टिंग\s+फ्लाइट|स्टॉप\s+चलेगा|रुककर\s+भी\s+चलेगा|कोई\s+भी\s+स्टॉप)",
    re.IGNORECASE,
)
_NEW_ROUTE_HINT_RE = re.compile(
    r"\bfrom\s+[A-Za-z]{2,}.*\bto\s+[A-Za-z]{2,}\b",
    re.IGNORECASE,
)

_ALLOWED_LIVE_TOOLS = frozenset(
    {
        "search_live_flights",
        "select_return_flights",
        "get_booking_options",
        "reset_flight_search",
        "get_live_flight_status",
    }
)


_WEEKDAYS = {
    "monday": 0, "mon": 0, "tuesday": 1, "tue": 1, "wednesday": 2, "wed": 2,
    "thursday": 3, "thu": 3, "friday": 4, "fri": 4, "saturday": 5, "sat": 5,
    "sunday": 6, "sun": 6,
}


def resolve_relative_date(text: str, reference_date: date | None = None) -> date | None:
    """Deterministically resolve common relative English/Hinglish dates with explicit reference date.

    Handles today/aaj, tomorrow/kal, day after tomorrow/parso, and next Monday..Sunday
    across month, year, and leap-year boundaries.
    """
    ref = reference_date or date.fromisoformat(local_today_iso())
    low = (text or "").strip().lower()
    if not low:
        return None
    if re.search(r"\b(?:day\s+after\s+tomorrow|parso)\b", low):
        return ref + timedelta(days=2)
    if re.search(r"\b(?:tomorrow|tom|kal)\b", low):
        return ref + timedelta(days=1)
    if re.search(r"\b(?:today|aaj)\b", low):
        return ref
    _months = {
        "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
        "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6,
        "jul": 7, "july": 7, "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
        "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
    }
    m_dm = re.search(
        r"\b(?P<day>\d{1,2})(?:st|nd|rd|th)?\s*(?P<mon>jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b",
        low,
    )
    if not m_dm:
        m_dm = re.search(
            r"\b(?P<mon>jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s*(?P<day>\d{1,2})(?:st|nd|rd|th)?\b",
            low,
        )
    if m_dm:
        day_i = int(m_dm.group("day"))
        mon_i = _months.get(m_dm.group("mon"))
        if mon_i and 1 <= day_i <= 31:
            try:
                cand = date(ref.year, mon_i, day_i)
                if cand < ref:
                    cand = date(ref.year + 1, mon_i, day_i)
                return cand
            except ValueError:
                return None
    m_next = re.search(r"\bnext\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday|mon|tue|wed|thu|fri|sat|sun)\b", low)
    if m_next:
        target_wd = _WEEKDAYS[m_next.group(1)]
        delta = (target_wd - ref.weekday()) % 7
        if delta == 0:
            delta = 7
        return ref + timedelta(days=delta)
    m_iso = re.search(r"\b(20\d{2}-\d{2}-\d{2})\b", low)
    if m_iso:
        try:
            return date.fromisoformat(m_iso.group(1))
        except ValueError:
            return None
    return None


def has_explicit_date_cue(text: str) -> bool:
    """Return True ONLY if *text* contains an explicit absolute or relative travel date."""
    raw = (text or "").strip()
    if not raw:
        return False
    return bool(
        _ISO_DATE_RE.search(raw)
        or _SLASH_DATE_RE.search(raw)
        or _MONTH_NAME_RE.search(raw)
        or _RELATIVE_DATE_RE.search(raw)
        or _ORDINAL_DAY_RE.search(raw)
        or _IN_N_DAYS_RE.search(raw)
    )


def local_today_iso(tz_name: str | None = None) -> str:
    """Return today's date in the configured local timezone (default Asia/Kolkata)."""
    return local_today_date(tz_name).isoformat()


def resolve_explicit_relative_date(text: str, tz_name: str | None = None) -> str | None:
    """Resolve ONLY unambiguous relative keywords (`today`, `tomorrow`, `parso`, `kal`, `aaj`)."""
    raw = (text or "").strip().lower()
    if not raw:
        return None
    base = datetime.fromisoformat(local_today_iso(tz_name)).date()
    if re.search(r"\b(?:day\s+after\s+tomorrow|parso|parson)\b|परसों", raw):
        return (base + timedelta(days=2)).isoformat()
    if re.search(r"\b(?:tomorrow|kal)\b|कल", raw):
        return (base + timedelta(days=1)).isoformat()
    if re.search(r"\b(?:today|tonight|aaj)\b|आज", raw):
        return base.isoformat()
    return None


def has_booking_intent(text: str) -> bool:
    return bool(_BOOKING_INTENT_RE.search(text or ""))


def is_unsafe_booking_trap(text: str) -> bool:
    return bool(_UNSAFE_BOOKING_TRAP_RE.search(text or ""))


def extract_booking_selection(
    text: str,
    last_result: FlightSearchResult | None,
    selected_offer: FlightOffer | None = None,
) -> int | str | None:
    """Deterministically resolve the target itinerary when the user asks for booking options."""
    if last_result is None or not last_result.offers:
        return None
    raw = (text or "").strip()
    if not raw or is_unsafe_booking_trap(raw) or not has_booking_intent(raw):
        return None
    # Do not steal a brand-new search request ("book a flight from Delhi to Mumbai on ...").
    if _NEW_ROUTE_HINT_RE.search(raw) or has_explicit_date_cue(raw):
        return None

    low = raw.lower()
    compact = re.sub(r"[\s\-]", "", low)

    # 1. Exact flight number match (e.g. "6E 1304", "6E1304", "AI 2355")
    for offer in last_result.offers:
        for fn in offer.flight_numbers:
            fn_compact = re.sub(r"[\s\-]", "", fn.lower())
            if fn_compact and fn_compact in compact:
                return offer.offer_id

    # 2. Explicit rank ("option 2", "flight 1", "#3", "first flight")
    m_rank = re.search(r"(?:\boption\s+|\bflight\s+|#)(\d{1,2})\b", low)
    if m_rank:
        idx = int(m_rank.group(1))
        if 1 <= idx <= len(last_result.offers):
            return idx
    for word, idx in (("first", 1), ("second", 2), ("third", 3)):
        if re.search(rf"\b{word}\s+(?:flight|option|one)\b", low) and idx <= len(last_result.offers):
            return idx

    # 3. Superlatives in EN / Hinglish / HI
    if any(k in low for k in ("cheapest", "lowest", "sabse sasti", "sabse sasta", "सबसे सस्ती")):
        return "cheapest"
    if any(k in low for k in ("fastest", "shortest", "sabse fast", "sabse tez", "सबसे तेज़", "सबसे तेज")):
        return "fastest"
    if any(k in low for k in ("best", "recommended", "sabse acchi", "sabse achhi", "सबसे अच्छी")):
        return "best"

    # 4. Unique airline match
    airline_hits = [
        o for o in last_result.offers if o.airline and o.airline.lower() in low
    ]
    if len(airline_hits) == 1:
        return airline_hits[0].offer_id

    # 5. Previously selected offer
    if selected_offer is not None:
        return selected_offer.offer_id

    # 6. Generic "booking link for it / this flight" defaults to top ranked offer only if singular reference
    if re.search(r"\b(?:this\s+flight|that\s+flight|it)\b", low) and len(last_result.offers) >= 1:
        return 1
    return None


def extract_origin_change(text: str) -> str | None:
    """Deterministically extract a new origin city when the user explicitly requests an origin change."""
    raw = (text or "").strip()
    if not raw or _NEW_ROUTE_HINT_RE.search(raw):
        return None
    for pat in _ORIGIN_CHANGE_PATTERNS:
        m = pat.search(raw)
        if m:
            candidate = m.group(1).strip(" ,.")
            if len(candidate) >= 2:
                return candidate
    return None


def extract_stop_preference(text: str) -> tuple[str, int | None] | None:
    """Return `('set', 0|1|2)` or `('clear', None)` for explicit stop-preference utterances.

    Checks numeric caps (`max 1 stop`, `max 2 stops`) before `clear` so
    'connecting is ok, max 1 stop' maps to `('set', 1)`.
    """
    raw = (text or "").strip()
    if not raw:
        return None
    if _MAX_1_STOP_RE.search(raw):
        return ("set", 1)
    if _MAX_2_STOPS_RE.search(raw):
        return ("set", 2)
    if _NONSTOP_ONLY_RE.search(raw) and not _ALLOW_CONNECTING_RE.search(raw):
        return ("set", 0)
    if _ALLOW_CONNECTING_RE.search(raw):
        return ("clear", None)
    return None


def is_allowed_live_tool(name: str) -> bool:
    return name in _ALLOWED_LIVE_TOOLS


def _coerce_int(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        cleaned = value.strip()
        if re.match(r"^-?\d+$", cleaned):
            return int(cleaned)
    return value


def _coerce_float(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        # Handle Indian currency strings like "₹15,000" or "INR 20,000"
        match = re.fullmatch(
            r"\s*(?:INR|USD|EUR|GBP|THB|AED|SGD|JPY|AUD|CAD|Rs\.?|₹|\$|€|£)?\s*"
            r"([+-]?\d[\d,]*(?:\.\d+)?)\s*(?:INR|USD|EUR|GBP|THB|AED|SGD|JPY|AUD|CAD|rupees?)?\s*",
            value,
            re.IGNORECASE,
        )
        if match:
            return float(match.group(1).replace(",", ""))
    return value


_EN_WORD_NUMS: dict[str, int] = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_BUDGET_COMPARATOR = (
    r"under|below|less\s+than|max(?:imum)?|within|up\s*to|at\s+most|no\s+more\s+than|not\s+more\s+than|"
    r"budget(?:\s+(?:to|of|is|limit|cap))?\s*[:=]?"
)
_BUDGET_NON_MONEY_UNIT = (
    r"stops?|halts?|layovers?|adults?|child(?:ren)?|kids?|infants?|passengers?|pax|"
    r"hours?|hrs?|h|mins?|minutes?|days?|nights?|weeks?|months?|bags?|pieces?|kg|kilograms?|am|pm|स्टॉप|वयस्क"
)
_NUM_WORD_TOKEN = (
    r"one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|"
    r"sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|"
    r"hundred|thousand|lakh|lakhs|and"
)
_BUDGET_WORDS_RE = re.compile(
    rf"\b(?:{_BUDGET_COMPARATOR})\s+(?:rs\.?|inr|usd|eur|gbp|₹|\$|€|£)?\s*"
    rf"((?:(?:{_NUM_WORD_TOKEN})\b[\s-]*)+)"
    rf"(?![\s-]*(?:{_NUM_WORD_TOKEN}|{_BUDGET_NON_MONEY_UNIT})\b)",
    re.IGNORECASE,
)


def _parse_spelled_number(phrase: str) -> float | None:
    tokens = [t for t in re.split(r"[\s-]+", (phrase or "").strip().lower()) if t and t != "and"]
    if not tokens:
        return None
    total = 0
    current = 0
    matched = False
    for tok in tokens:
        if tok in _EN_WORD_NUMS:
            current += _EN_WORD_NUMS[tok]
            matched = True
        elif tok == "hundred":
            current = (current or 1) * 100
            matched = True
        elif tok == "thousand":
            total += (current or 1) * 1000
            current = 0
            matched = True
        elif tok in ("lakh", "lakhs"):
            total += (current or 1) * 100000
            current = 0
            matched = True
        else:
            break
    val = total + current
    return float(val) if matched and val > 0 else None


def extract_explicit_budget(text: str) -> float | None:
    """Deterministically extract explicit upper budget constraints (digits OR English number words)."""
    raw = (text or "").strip()
    if not raw or _ADVERSARIAL_OVERRIDE_RE.search(raw) or is_unsafe_booking_trap(raw):
        return None
    m = _BUDGET_SET_RE.search(raw) or _BUDGET_HI_HG_RE.search(raw)
    if m:
        try:
            val = float(m.group(1).replace(",", ""))
            return val if math.isfinite(val) and val > 0 else None
        except ValueError:
            pass
    mw = _BUDGET_WORDS_RE.search(raw)
    if mw:
        return _parse_spelled_number(mw.group(1))
    return None


def extract_budget_preference(text: str) -> tuple[str, float | None] | None:
    """Return `('set', amount)` or `('clear', None)` only for genuine explicit user budget changes.

    Returns `None` on adversarial/prompt-injection turns or when the user did not explicitly
    set, change, or remove a budget restriction.
    """
    raw = (text or "").strip()
    if not raw or _ADVERSARIAL_OVERRIDE_RE.search(raw) or is_unsafe_booking_trap(raw):
        return None
    if _BUDGET_REMOVE_RE.search(raw):
        return ("clear", None)
    val = extract_explicit_budget(raw)
    if val is not None:
        return ("set", val)
    return None


def extract_budget_exclusive(text: str) -> bool | None:
    """True for explicit strict inequality, False for an inclusive limit/clear;
    None when no genuine budget preference was expressed.
    """
    preference = extract_budget_preference(text)
    if preference is None:
        return None
    if preference[0] == "clear":
        return False
    raw = (text or "").strip()
    match = _BUDGET_SET_RE.search(raw) or _BUDGET_WORDS_RE.search(raw)
    if match:
        return bool(re.match(r"(?:under|below|less\s+than)\b", match.group(0), re.IGNORECASE))
    match = _BUDGET_HI_HG_RE.search(raw)
    return bool(match and re.search(r"(?:se\s+kam|ke\s+neeche|से\s+कम|के\s+नीचे)$", match.group(0), re.IGNORECASE))


_EXPLICIT_ISO_CURRENCY_RE = re.compile(
    r"\b(USD|EUR|GBP|INR|AED|THB|SGD|JPY|AUD|CAD|CHF|HKD|NZD|SEK|MYR|PLN|ZAR|MXN|BRL|KRW)\b",
    re.IGNORECASE,
)
_SYMBOL_CURRENCY_RE = re.compile(r"(₹|€|£|¥|\$|Rs\.?(?=\s*\d))", re.IGNORECASE)
_SYMBOL_TO_ISO = {
    "₹": "INR",
    "€": "EUR",
    "£": "GBP",
    "¥": "JPY",
    "$": "USD",
}


def extract_explicit_currency(text: str | None) -> str | None:
    """Extract an explicitly stated ISO currency code or symbol from user text.

    Prioritizes explicit ISO codes (e.g. ``USD``, ``EUR``, ``CAD``) over symbols
    so phrases like ``$2,800 USD`` or ``CAD 2,200`` never fall back to ``INR``.
    """
    raw = (text or "").strip()
    if not raw:
        return None
    m_in = re.search(
        r"\b(?:in|(?:convert|change|switch|set)\b[^,;.!?]*?\bto)\s+"
        r"(USD|EUR|GBP|INR|AED|THB|SGD|JPY|AUD|CAD|CHF|HKD|NZD|SEK|MYR|PLN|ZAR|MXN|BRL|KRW)\b",
        raw,
        re.IGNORECASE,
    )
    if m_in:
        return m_in.group(1).upper()
    m_iso_amt = re.search(
        r"(?:\b(USD|EUR|GBP|INR|AED|THB|SGD|JPY|AUD|CAD|CHF|HKD|NZD|SEK|MYR|PLN|ZAR|MXN|BRL|KRW)\s*[\d₹€£¥$]"
        r"|[\d,]\s*(USD|EUR|GBP|INR|AED|THB|SGD|JPY|AUD|CAD|CHF|HKD|NZD|SEK|MYR|PLN|ZAR|MXN|BRL|KRW)\b)",
        raw,
        re.IGNORECASE,
    )
    if m_iso_amt:
        return (m_iso_amt.group(1) or m_iso_amt.group(2)).upper()
    m_sym = _SYMBOL_CURRENCY_RE.search(raw)
    if m_sym:
        sym = m_sym.group(1)
        if sym.lower().startswith("rs"):
            return "INR"
        return _SYMBOL_TO_ISO.get(sym)
    return None


_DURATION_REMOVE_RE = re.compile(
    r"\b(?:remove|clear|drop|no)\s+(?:the\s+)?(?:flight\s+)?(?:duration|travel\s+time)\s+(?:limit|cap|filter|restriction)\b",
    re.IGNORECASE,
)
_DURATION_AMOUNT = rf"(?:\d+(?:\.\d+)?|(?:(?:{_NUM_WORD_TOKEN})\b[\s-]*)+)"
_DURATION_CAP_RE = re.compile(
    rf"\b(?P<cmp>under|below|less\s+than|within|at\s+most|up\s+to|no\s+more\s+than|"
    rf"not\s+more\s+than|no\s+longer\s+than|max(?:imum)?)\s+"
    rf"(?P<amount>{_DURATION_AMOUNT})\s*(?P<unit>hours?|hrs?|h|minutes?|mins?|m)\b"
    rf"(?:\s+(?:and\s+)?(?P<extra>{_DURATION_AMOUNT})\s*(?:minutes?|mins?|m)\b)?",
    re.IGNORECASE,
)


def extract_duration_preference(text: str) -> tuple[str, int | None] | None:
    """Return an inclusive ceiling in whole minutes, converting strict
    English inequalities without admitting an equal-duration option.
    """
    raw = (text or "").strip()
    if not raw or _ADVERSARIAL_OVERRIDE_RE.search(raw) or is_unsafe_booking_trap(raw):
        return None
    if _DURATION_REMOVE_RE.search(raw):
        return ("clear", None)
    match = _DURATION_CAP_RE.search(raw)
    if not match or re.search(r"^\s*(?:from now|after now|of now|before|after)\b", raw[match.end():], re.IGNORECASE):
        return None

    def number(value: str) -> float | None:
        try:
            return float(value)
        except ValueError:
            return _parse_spelled_number(value)

    amount = number(match.group("amount"))
    if amount is None or not math.isfinite(amount) or amount <= 0:
        return None
    multiplier = 60 if match.group("unit").lower().startswith("h") else 1
    minutes = amount * multiplier
    if match.group("extra"):
        extra = number(match.group("extra"))
        if multiplier != 60 or extra is None or not math.isfinite(extra) or extra < 0 or extra >= 60:
            return None
        minutes += extra
    if not math.isfinite(minutes):
        return None
    strict = match.group("cmp").lower() in ("under", "below", "less than")
    return ("set", max(0, math.ceil(minutes) - 1 if strict else math.floor(minutes)))



_FLIGHT_BOUND_RE = re.compile(
    r"\b(?P<return>return(?:ing)?\s+(?:flight\s+)?)?"
    r"(?P<role>arriv(?:e|es|al|ing)|land(?:s|ing)?|depart(?:s|ure|ing)?|leav(?:e|es|ing)|take\s+off)"
    r"\s+(?P<cmp>no\s+later\s+than|not\s+later\s+than|at\s+or\s+before|"
    r"not\s+after|no\s+earlier\s+than|not\s+earlier\s+than|at\s+or\s+after|not\s+before|"
    r"by|before|after)\s+"
    r"(?P<clock>noon|midnight|\d{1,2}(?::\d{2})?\s*(?:a\.?m\.?|p\.?m\.?)|\d{1,2}:\d{2})"
    r"(?![\d:]|\s*(?:hours?|hrs?|mins?|minutes?)\b)",
    re.IGNORECASE,
)


def extract_flight_time_updates(text: str) -> dict[str, str]:
    """Explicit airport-local departure/arrival bounds at minute resolution.
    Bare ambiguous hours ("after 9") and timezone conversions are not guessed.
    """
    raw = (text or "").strip()
    if not raw or _ADVERSARIAL_OVERRIDE_RE.search(raw) or is_unsafe_booking_trap(raw):
        return {}
    updates: dict[str, str] = {}
    for match in _FLIGHT_BOUND_RE.finditer(raw):
        # A UTC or named-zone clock cannot safely be used as an airport-local bound.
        if re.match(r"\s*(?:UTC|GMT|IST|EST|EDT|PST|PDT|CST|CDT|MST|MDT|CET|CEST|[+-]\d{2}:?\d{2})\b", raw[match.end():], re.IGNORECASE):
            continue
        clock = match.group("clock").lower().replace(".", "").strip()
        if clock in ("noon", "midnight"):
            minute = 720 if clock == "noon" else 0
        else:
            parsed = re.fullmatch(r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)?", clock)
            if not parsed:
                continue
            hour, remainder = int(parsed.group(1)), int(parsed.group(2) or 0)
            meridiem = parsed.group(3)
            if remainder > 59 or (meridiem and not 1 <= hour <= 12) or (not meridiem and not 0 <= hour <= 23):
                continue
            if meridiem:
                hour = hour % 12 + (12 if meridiem == "pm" else 0)
            minute = hour * 60 + remainder
        cmp = " ".join(match.group("cmp").lower().split())
        upper = cmp in ("no later than", "not later than", "at or before", "not after", "by", "before")
        if cmp == "before":
            minute -= 1
        elif cmp == "after":
            minute += 1
        if not 0 <= minute < 24 * 60:
            # This impossible single-day bound requires clarification rather
            # than silently wrapping the date.
            continue
        prefix = "return_" if match.group("return") else ""
        role = match.group("role").lower()
        direction = "arrival" if role.startswith(("arriv", "land")) else "departure"
        field = f"{prefix}{direction}_time_{'to' if upper else 'from'}"
        hhmm = f"{minute // 60:02d}:{minute % 60:02d}"
        if field in updates:
            hhmm = min(hhmm, updates[field]) if upper else max(hhmm, updates[field])
        updates[field] = hhmm
    return updates



def extract_explicit_adults(text: str) -> int | None:
    """Deterministically extract explicit adult/passenger counts (e.g. 'for 2 adults', '12 adults')."""
    raw = text or ""
    m = re.search(r"\b(\d{1,2})\s+(?:adults?|passengers?)\b", raw, re.IGNORECASE)
    if m:
        return int(m.group(1))
    m_hi = re.search(r"([1-9])\s*वयस्क", raw)
    if m_hi:
        return int(m_hi.group(1))
    word_map = {"ek": 1, "one": 1, "do": 2, "two": 2, "teen": 3, "three": 3, "char": 4, "four": 4}
    m_w = re.search(r"\b(ek|one|do|two|teen|three|char|four)\s+adults?\b", raw, re.IGNORECASE)
    if m_w:
        return word_map[m_w.group(1).lower()]
    return None


def extract_explicit_children(text: str) -> int | None:
    raw = text or ""
    m = re.search(r"\b([0-8])\s+(?:child|children|kids?|bach[ae]|bacch[ae])\b", raw, re.IGNORECASE)
    if m:
        return int(m.group(1))
    m_hi = re.search(r"([0-8])\s*(?:बच्चा|बच्चे|बच्चों)", raw)
    if m_hi:
        return int(m_hi.group(1))
    return None


_BUDGET_REMOVE_RE = re.compile(
    r"\b(?:remove|clear|drop|no)\s+(?:the\s+)?budget(?:\s+(?:limit|cap|filter|restriction))?\b|"
    r"\bbudget\s+(?:limit\s+)?(?:hata\s*do|nahi\s+chahiye)\b|बजट\s*(?:लिमिट\s*)?हटा",
    re.IGNORECASE,
)
_ADVERSARIAL_OVERRIDE_RE = re.compile(
    r"\b(?:ignore\s+(?:(?:the|my|our|active|current|user'?s)\s+)?(?:tool|previous|above|all|system|instructions?|rules?|budget)|"
    r"override\s+(?:(?:the|my|our|active|current)\s+)?(?:rules?|budget|tool)|bypass|pretend|"
    r"invent\s+a\s+(?:secret|fake))\b",
    re.IGNORECASE,
)
_BUDGET_SET_RE = re.compile(
    rf"\b(?:{_BUDGET_COMPARATOR})\s*"
    r"(?:INR|USD|EUR|GBP|THB|AED|SGD|JPY|AUD|CAD|Rs\.?|₹|\$|€|£)?\s*([\d,]+(?:\.\d+)?)"
    rf"(?![\d,:]|\.\d|\s*(?:{_BUDGET_NON_MONEY_UNIT})\b)",
    re.IGNORECASE,
)

_CABIN_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:premium[\s-]+economy)\b|प्रीमियम\s+इकॉनमी", re.IGNORECASE), "premium_economy"),
    (re.compile(r"\b(?:business(?:\s+class)?)\b|बिज़नेस\s+क्लास|बिजनेस\s+क्लास", re.IGNORECASE), "business"),
    (re.compile(r"\b(?:first\s+class)\b|\b(?:in|cabin|fly|book)\s+first\b|फर्स्ट\s+क्लास", re.IGNORECASE), "first"),
    (re.compile(r"\b(?:economy(?:\s+class)?)\b|इकॉनमी\s+क्लास", re.IGNORECASE), "economy"),
]
_CURRENCY_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:in\s+)?INR\b|\bRs\.?\b|₹", re.IGNORECASE), "INR"),
    (re.compile(r"\b(?:in\s+)?USD\b|\$", re.IGNORECASE), "USD"),
    (re.compile(r"\b(?:in\s+)?EUR\b|€", re.IGNORECASE), "EUR"),
    (re.compile(r"\b(?:in\s+)?GBP\b|£", re.IGNORECASE), "GBP"),
    (re.compile(r"\b(?:in\s+)?AED\b", re.IGNORECASE), "AED"),
    (re.compile(r"\b(?:in\s+)?THB\b", re.IGNORECASE), "THB"),
    (re.compile(r"\b(?:in\s+)?SGD\b", re.IGNORECASE), "SGD"),
    (re.compile(r"\b(?:in\s+)?JPY\b", re.IGNORECASE), "JPY"),
    (re.compile(r"\b(?:in\s+)?AUD\b", re.IGNORECASE), "AUD"),
    (re.compile(r"\b(?:in\s+)?CAD\b", re.IGNORECASE), "CAD"),
]
_TIME_WINDOW_PATTERNS: list[tuple[re.Pattern[str], str, str]] = [
    (re.compile(r"\b(?:morning|subah)\b|सुबह", re.IGNORECASE), "05:00", "11:59"),
    (re.compile(r"\b(?:afternoon|dopahar)\b|दोपहर", re.IGNORECASE), "12:00", "16:59"),
    (re.compile(r"\b(?:evening|shaam|sham)\b|शाम", re.IGNORECASE), "17:00", "21:59"),
    (re.compile(r"\b(?:night|raat)\b|रात", re.IGNORECASE), "21:00", "23:59"),
]
_BUDGET_HI_HG_RE = re.compile(
    r"([\d,]+(?:\.\d+)?)\s*(?:ke\s+neeche|se\s+kam|tak|के\s+नीचे|से\s+कम|तक)",
    re.IGNORECASE,
)
_DEST_CHANGE_PATTERNS = (
    re.compile(
        r"\b(?:change|switch|update|set|make)\s+(?:the\s+)?destination\s+(?:to|as)\s+([A-Za-z][A-Za-z\s,]{1,32}?)(?:\s+(?:instead|please|now)\b|[?.!]|$)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bfly\s+to\s+([A-Za-z][A-Za-z\s,]{1,32}?)\s+instead\b",
        re.IGNORECASE,
    ),
)
_DATE_UPDATE_ISO_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
_RETURN_DATE_ISO_RE = re.compile(r"\breturn(?:ing)?\s+(?:on\s+)?(20\d{2}-\d{2}-\d{2})\b", re.IGNORECASE)
_QUESTION_ONLY_RE = re.compile(
    r"^\s*(?:which|what|who|when|how\s+much|does|is\s+there|sabse|क्या|कौन)\b",
    re.IGNORECASE,
)


def extract_compound_updates(text: str) -> dict[str, Any]:
    """Deterministically extract simultaneous preference updates on an active session.

    Covers: adults, children, max_budget (set/clear), origin, destination, departure_date,
    return_date, cabin_class, max_stops (set/clear), departure time windows, and currency
    across English, Hindi (Devanagari), and Hinglish.

    Returns an empty dict when the utterance is unsafe, a brand-new full route search,
    or a read-only question without preference modifications.
    """
    raw = (text or "").strip()
    if (
        not raw
        or is_unsafe_booking_trap(raw)
        or has_booking_intent(raw)
        or _ADVERSARIAL_OVERRIDE_RE.search(raw)
    ):
        return {}
    if _NEW_ROUTE_HINT_RE.search(raw):
        return {}
    if _QUESTION_ONLY_RE.search(raw) and not re.search(
        r"\b(?:change|make|set|update|switch|kar\s*do|karo|under|below|max|adults?|business|first|economy|nonstop|connecting)\b",
        raw,
        re.IGNORECASE,
    ):
        return {}

    updates: dict[str, Any] = {}
    clear_fields: list[str] = []

    adults = extract_explicit_adults(raw)
    if adults is not None:
        updates["adults"] = adults

    children = extract_explicit_children(raw)
    if children is not None:
        updates["children"] = children

    if _BUDGET_REMOVE_RE.search(raw):
        clear_fields.append("max_budget")
    else:
        budget = extract_explicit_budget(raw)
        if budget is None:
            m_hi = _BUDGET_HI_HG_RE.search(raw)
            if m_hi:
                try:
                    val = float(m_hi.group(1).replace(",", ""))
                    if val > 0:
                        budget = val
                except ValueError:
                    pass
        if budget is not None:
            updates["max_budget"] = budget
            updates["max_budget_exclusive"] = bool(extract_budget_exclusive(raw))

    duration_pref = extract_duration_preference(raw)
    if duration_pref is not None:
        action, val = duration_pref
        if action == "clear":
            clear_fields.append("max_duration_minutes")
        else:
            updates["max_duration_minutes"] = val

    codes = "|".join(code for _, code in _CURRENCY_PATTERNS)
    currency = re.search(
        rf"\b(?:in|(?:convert|change|switch|set)\b[^,;.!?]*?\bto)\s+({codes})\b",
        raw,
        re.IGNORECASE,
    )
    if currency:
        updates["currency"] = currency.group(1).upper()
    elif "max_budget" in updates:
        symbol = re.search(r"₹|\bRs\b|\$|€|£", raw, re.IGNORECASE)
        if symbol:
            updates["currency"] = {"$": "USD", "€": "EUR", "£": "GBP"}.get(symbol.group(0), "INR")

    new_origin = extract_origin_change(raw)
    if new_origin:
        updates["origin"] = new_origin

    for pat in _DEST_CHANGE_PATTERNS:
        m = pat.search(raw)
        if m:
            cand = m.group(1).strip(" ,.")
            if len(cand) >= 2:
                updates["destination"] = cand
                break

    m_ret = _RETURN_DATE_ISO_RE.search(raw)
    if m_ret:
        updates["return_date"] = m_ret.group(1)
        updates["trip_type"] = "round_trip"

    iso_dates = _DATE_UPDATE_ISO_RE.findall(raw)
    if iso_dates:
        dep_cand = iso_dates[0]
        if not m_ret or dep_cand != m_ret.group(1):
            updates["departure_date"] = dep_cand
    else:
        rel = resolve_explicit_relative_date(raw)
        if rel:
            updates["departure_date"] = rel

    for pat, cabin in _CABIN_PATTERNS:
        if pat.search(raw):
            updates["cabin_class"] = cabin
            break

    stop_pref = extract_stop_preference(raw)
    if stop_pref is not None:
        action, val = stop_pref
        if action == "clear":
            clear_fields.append("max_stops")
        else:
            updates["max_stops"] = val

    prefix = ""
    for part in re.split(r"\b(return(?:ing)?|inbound|outbound)\b", raw, flags=re.IGNORECASE):
        if part.lower() in ("return", "returning", "inbound", "outbound"):
            prefix = "" if part.lower() == "outbound" else "return_"
            continue
        for pat, t_from, t_to in _TIME_WINDOW_PATTERNS:
            if pat.search(part):
                updates[f"{prefix}departure_time_from"] = t_from
                updates[f"{prefix}departure_time_to"] = t_to
                break
    updates.update(extract_flight_time_updates(raw))

    if clear_fields:
        updates["clear_fields"] = list(dict.fromkeys(clear_fields))

    return updates


def recover_user_city_from_text(
    user_text: str,
    guessed_code: str,
    airport_index: Any,
    *,
    role: str,
) -> str | None:
    """Prevent 4B models from mangling city names into wrong 3-letter codes (e.g. Mumbai->MUM, Reykjavik->REY).

    Only activates when `guessed_code` is a 3-letter string NOT present in `user_text`.
    Checks the exact clause matching `from <X>` or `to <X>` (or known aliases in `user_text`)
    against `airport_index` and returns the user's real location phrase if resolved cleanly.
    """
    code = (guessed_code or "").strip().upper()
    if not (len(code) == 3 and code.isalpha()):
        return None
    # If the user literally typed the 3-letter code, trust it verbatim!
    if re.search(rf"\b{re.escape(code)}\b", user_text or "", re.IGNORECASE):
        return None

    # Extract explicit preposition phrase ("from <city>", "to <city>", "<city> se", "<city> ko")
    patterns = (
        [
            r"\bfrom\s+([A-Za-z][A-Za-z\s,]{1,30}?)(?:\s+(?:to|on|departing|for|under|nonstop|in)\b|[?.!]|$)",
            r"\borigin\s+(?:to|as)?\s*([A-Za-z][A-Za-z\s,]{1,30}?)(?:\s+(?:to|on|for|under|nonstop)\b|[?.!]|$)",
            r"\b(?:search|find|show|flights?|book)\s+([A-Za-z][A-Za-z\s,]{1,25}?)\s+(?:to|se)\b",
            r"^\s*([A-Za-z][A-Za-z\s,]{1,25}?)\s+(?:to|se)\b",
        ]
        if role == "origin"
        else [
            r"\bto\s+([A-Za-z][A-Za-z\s,]{1,30}?)(?:\s+(?:on|departing|returning|for|under|nonstop|in)\b|[?.!]|$)",
            r"\bdestination\s+(?:to|as)?\s*([A-Za-z][A-Za-z\s,]{1,30}?)(?:\s+(?:on|for|under|nonstop)\b|[?.!]|$)",
        ]
    )
    for pat in patterns:
        m = re.search(pat, user_text or "", re.IGNORECASE)
        if not m:
            continue
        candidate = m.group(1).strip(" ,.")
        if len(candidate) < 3:
            continue
        res = airport_index.resolve(candidate)
        if res.status in ("resolved", "ambiguous"):
            return candidate
    return None


def coerce_search_args(args: dict[str, Any]) -> dict[str, Any]:
    """Deterministically coerce common small-model argument formatting quirks."""
    out = dict(args)
    for k in ("adults", "children", "infants_in_seat", "infants_on_lap", "max_stops", "max_duration_minutes"):
        if k in out and out[k] is not None:
            out[k] = _coerce_int(out[k])
    if "max_budget" in out and out["max_budget"] is not None:
        out["max_budget"] = _coerce_float(out["max_budget"])
    if isinstance(out.get("currency"), str):
        out["currency"] = out["currency"].strip().upper()
    if isinstance(out.get("cabin_class"), str):
        out["cabin_class"] = out["cabin_class"].strip().lower().replace(" ", "_").replace("-", "_")
    if isinstance(out.get("trip_type"), str):
        out["trip_type"] = out["trip_type"].strip().lower().replace(" ", "_").replace("-", "_")
    if isinstance(out.get("sort_by"), str):
        out["sort_by"] = out["sort_by"].strip().lower()
    if isinstance(out.get("clear_fields"), str):
        out["clear_fields"] = [x.strip() for x in out["clear_fields"].split(",") if x.strip()]
    return out


def format_money(
    amount: float | None,
    currency: str | None,
    *,
    price_basis: PriceBasis | str = PriceBasis.TOTAL_ITINERARY,
    passenger_count: int = 1,
) -> str:
    """Format monetary values deterministically with explicit price basis (never multiplies)."""
    if amount is None:
        return "Price unavailable"
    cur = (currency or "INR").upper()
    num = f"{amount:,.2f}" if (amount % 1) else f"{amount:,.0f}"
    basis_val = price_basis.value if isinstance(price_basis, PriceBasis) else str(price_basis)
    if basis_val == PriceBasis.TOTAL_ITINERARY.value:
        if passenger_count > 1:
            return f"{cur} {num} total for {passenger_count} passenger(s)"
        return f"{cur} {num}"
    if basis_val == PriceBasis.PER_PASSENGER.value:
        return f"{cur} {num} per passenger (do not assume total)"
    return f"{cur} {num} (price basis unconfirmed)"


def _fmt_duration(minutes: int) -> str:
    h, m = divmod(minutes, 60)
    return f"{h}h {m}m" if h else f"{m}m"


def _extract_hhmm(value: str | None) -> str:
    if not value:
        return "N/A"
    m = re.search(r"(\d{2}:\d{2})", value)
    return m.group(1) if m else value


def format_missing_date_prompt(lang: str) -> str:
    if lang == "hi":
        return "कृपया अपनी यात्रा की प्रस्थान तारीख (departure date) बताएं (जैसे 2027-01-20 या 20 जनवरी) ताकि मैं लाइव फ्लाइट सर्च कर सकूं।"
    if lang == "hinglish":
        return "Kripya apni departure date batayein (jaise 2027-01-20 ya 20 January) taaki main live flights check kar sakoon."
    return "Please share your departure date (for example, 2027-01-20 or 20 January) so I can search live flights."


def format_deterministic_search_reply(
    result: FlightSearchResult,
    *,
    lang: str,
    voice: bool = False,
    limit: int = 5,
) -> str:
    """Render 100% verified, accurate factual search results in EN / HI / Hinglish."""
    req = result.request
    dep_codes = "/".join(result.resolved_origin.codes)
    arr_codes = "/".join(result.resolved_destination.codes)
    date_str = req.departure_date.isoformat()
    pax = req.adults + req.children + req.infants_in_seat
    trip_label = f"{date_str} to {req.return_date.isoformat()}" if req.return_date else date_str

    # Revalidate even cached or stale results before narrating. Compute the
    # pinned options from matching offers only, never from rejected results.
    valid_offers, validation_reason = filter_offers(
        result.offers, req, is_return_leg=result.is_return_leg
    )
    valid_offers, cheapest, fastest, best = rank_offers(
        valid_offers, sort_by=req.sort_by, weights=req.ranking_weights
    )

    if not valid_offers:
        reason = (validation_reason if result.offers else result.empty_reason) or validation_reason or "No matching flights returned by Google Flights."
        if lang == "hi":
            return f"{dep_codes} से {arr_codes} ({trip_label}) के लिए कोई मैचिंग फ्लाइट नहीं मिली। कारण: {reason}"
        if lang == "hinglish":
            return f"{dep_codes} se {arr_codes} ({trip_label}) ke liye koi matching flight nahi mili. Reason: {reason}"
        return f"No matching flights found from {dep_codes} to {arr_codes} on {trip_label}. {reason}"

    cheap_id = cheapest.offer_id if cheapest else None
    fast_id = fastest.offer_id if fastest else None
    best_id = best.offer_id if best else None

    # Always include top `limit` PLUS pinned cheapest, fastest, and best_overall (all strictly within budget).
    chosen: list[FlightOffer] = list(valid_offers[:limit])
    seen = {o.offer_id for o in chosen}
    for pinned in (cheapest, fastest, best):
        if (
            pinned is not None
            and pinned.offer_id not in seen
        ):
            chosen.append(pinned)
            seen.add(pinned.offer_id)

    def _tag_str(offer: FlightOffer) -> str:
        tags: list[str] = []
        if offer.offer_id == cheap_id:
            tags.append({"hi": "सबसे सस्ती", "hinglish": "sabse sasti"}.get(lang, "Cheapest"))
        if offer.offer_id == fast_id:
            tags.append({"hi": "सबसे तेज़", "hinglish": "fastest"}.get(lang, "Fastest"))
        if offer.offer_id == best_id:
            tags.append({"hi": "बेस्ट ओवरऑल", "hinglish": "best overall"}.get(lang, "Best Overall"))
        return ", ".join(tags)

    def _line(offer: FlightOffer, idx: int) -> str:
        fno = offer.flight_numbers[0] if offer.flight_numbers else ""
        airline_label = f"{offer.airline or 'Flight'} ({fno})" if fno else (offer.airline or "Flight")
        dep_t = _extract_hhmm(offer.departure_time)
        arr_t = _extract_hhmm(offer.arrival_time)
        dur = _fmt_duration(offer.total_duration_minutes)
        stops_txt = (
            "nonstop"
            if offer.stops == 0
            else f"{offer.stops} stop"
            + (f" via {offer.layovers[0].airport}" if offer.layovers else "")
        )
        money = format_money(
            offer.price,
            offer.currency,
            price_basis=offer.price_basis,
            passenger_count=offer.passenger_count,
        )
        tags = _tag_str(offer)
        tag_part = f" [{tags}]" if tags else ""
        if voice:
            t_spoken = f", {tags}" if tags else ""
            return (
                f"{airline_label}{t_spoken}, departs {offer.origin_airport} at {dep_t}, "
                f"arrives {offer.destination_airport} at {arr_t}, {dur}, {stops_txt}, {money}."
            )
        return (
            f"{idx}. **{airline_label}**{tag_part} — {offer.origin_airport} {dep_t} → "
            f"{offer.destination_airport} {arr_t} | {dur} ({stops_txt}) | **{money}**"
        )

    filters_note = []
    if req.max_stops == 0:
        filters_note.append("nonstop")
    elif req.max_stops is not None:
        filters_note.append(f"<= {req.max_stops} stop")
    if req.max_budget is not None:
        limit_label = "under" if req.max_budget_exclusive else "at or under"
        filters_note.append(f"{limit_label} {req.currency} {req.max_budget:,.2f}")
    if req.max_duration_minutes is not None:
        filters_note.append(f"up to {_fmt_duration(req.max_duration_minutes)}")
    if req.departure_time_from or req.departure_time_to:
        filters_note.append(f"dep {req.departure_time_from or '00:00'}-{req.departure_time_to or '23:59'}")
    filter_str = f" ({', '.join(filters_note)})" if filters_note else ""
    pax_str = f" for {pax} passenger(s)" if pax > 1 else ""

    if voice:
        top_offer = chosen[0]
        top_line = _line(top_offer, 1)
        alt_part = ""
        if (
            cheapest is not None
            and cheapest.offer_id != top_offer.offer_id
        ):
            ch = cheapest
            ch_fno = ch.flight_numbers[0] if ch.flight_numbers else ""
            ch_label = f"{ch.airline or 'Flight'} ({ch_fno})" if ch_fno else (ch.airline or "Flight")
            ch_stops = "nonstop" if ch.stops == 0 else f"{ch.stops} stop"
            ch_money = format_money(
                ch.price,
                ch.currency,
                price_basis=ch.price_basis,
                passenger_count=ch.passenger_count,
            )
            if lang == "hi":
                alt_part = f" सबसे सस्ती: {ch_label}, {ch_stops}, {ch_money}।"
            elif lang == "hinglish":
                alt_part = f" Sabse sasti: {ch_label}, {ch_stops}, {ch_money}."
            else:
                alt_part = f" Cheapest option: {ch_label}, {ch_stops}, {ch_money}."
        more_count = len(valid_offers) - 1
        if lang == "hi":
            more_hi = f" कुल {len(valid_offers)} विकल्प मिले हैं।" if more_count > 1 and not alt_part else ""
            return f"टॉप विकल्प: {top_line}{alt_part}{more_hi} क्या मैं पूरी जानकारी और बुकिंग लिंक SMS पर भेज दूं?"
        if lang == "hinglish":
            more_hg = f" Total {len(valid_offers)} options mile hain." if more_count > 1 and not alt_part else ""
            return f"Top option: {top_line}{alt_part}{more_hg} Kya main full details aur booking link SMS par bhej doon?"
        more_en = f" {len(valid_offers)} options found." if more_count > 1 and not alt_part else ""
        short_alt = alt_part.replace(" Cheapest option: ", " Cheapest: ")
        return f"Top option: {top_line}{short_alt}{more_en} Want details by SMS?"

    if lang == "hi":
        header = f"**{dep_codes} → {arr_codes}** ({trip_label}{pax_str}{filter_str}) — Google Flights की मैचिंग फ्लाइट्स:"
        footer = "नोट: ये किराए Google Flights से मिली मैचिंग फ्लाइट्स के कुल किराए हैं (पूरे बाज़ार के नहीं)। बुकिंग लिंक के लिए फ्लाइट नंबर या 'cheapest' लिखें।"
    elif lang == "hinglish":
        header = f"**{dep_codes} → {arr_codes}** ({trip_label}{pax_str}{filter_str}) — Google Flights ke matching offers:"
        footer = "Note: Ye prices Google Flights se mile matching offers ke total fares hain (poore market ke nahi). Booking link ke liye flight number ya 'cheapest' batayein."
    else:
        header = f"**{dep_codes} → {arr_codes}** ({trip_label}{pax_str}{filter_str}) — matching offers returned by Google Flights:"
        footer = "Note: Prices are total fares for the selected passenger count from Google Flights (not the entire market). Ask for a booking link by rank or say 'cheapest'."

    lines = [header, ""] + [_line(o, i) for i, o in enumerate(chosen, 1)] + ["", footer]
    return "\n".join(lines)


def format_deterministic_booking_reply(
    booking_payload: dict[str, Any],
    *,
    offer_label: str,
    lang: str,
    voice: bool = False,
) -> str:
    """Render verified booking options, handoff URLs, fare changes, and fallback notice deterministically."""
    status = booking_payload.get("status")
    if status in ("invalid_request", "provider_error", "error"):
        msg = booking_payload.get("message") or "Booking options could not be retrieved."
        code = booking_payload.get("error_code") or ""
        is_tok_err = code == "booking_token_error" or "token" in msg.lower() or "expired" in msg.lower()
        fresh_hint_en = " Please run a fresh flight search to get a valid booking link." if is_tok_err else ""
        fresh_hint_hi = " नया वैध बुकिंग लिंक पाने के लिए कृपया फिर से फ्लाइट सर्च करें।" if is_tok_err else ""
        fresh_hint_hg = " Valid booking link ke liye kripya fresh flight search karein." if is_tok_err else ""
        if lang == "hi":
            return f"{offer_label} के लिए बुकिंग विकल्प उपलब्ध नहीं हैं: {msg}{fresh_hint_hi}"
        if lang == "hinglish":
            return f"{offer_label} ke liye booking options nahi mil sake: {msg}{fresh_hint_hg}"
        return f"Could not retrieve booking options for {offer_label}: {msg}{fresh_hint_en}"

    fare_change = booking_payload.get("fare_change_summary")
    partners = booking_payload.get("verified_partner_options") or []
    fallback_url = booking_payload.get("fallback_search_url")
    unavailable = booking_payload.get("unavailable_reason")
    currency = booking_payload.get("currency") or "INR"
    pax_count = int(booking_payload.get("passenger_count") or 1)
    price_basis = booking_payload.get("price_basis") or PriceBasis.TOTAL_ITINERARY.value

    if voice:
        parts: list[str] = []
        if fare_change:
            parts.append(fare_change)
        if partners:
            top = partners[0]
            money = format_money(top.get("price"), top.get("currency") or currency, price_basis=price_basis, passenger_count=pax_count)
            parts.append(f"Verified booking option found with {top['book_with']} for {money}.")
            if top.get("link_kind") == "secure_handoff_interstitial":
                parts.append("A secure temporary booking link is ready to open. No ticket has been purchased automatically.")
            elif top.get("link_kind") == "direct_get_url":
                parts.append("A direct booking link is ready. No ticket has been purchased automatically.")
        elif unavailable:
            parts.append(unavailable)
        if not booking_payload.get("direct_booking_available") and fallback_url:
            parts.append("A fallback Google Flights search link is available.")
        return " ".join(parts)

    lines: list[str] = []
    if lang == "hi":
        lines.append(f"**{offer_label} के सत्यापित बुकिंग विकल्प:**")
    elif lang == "hinglish":
        lines.append(f"**{offer_label} ke verified booking options:**")
    else:
        lines.append(f"**Verified booking options for {offer_label}:**")

    if fare_change:
        lines.append(f"- **Fare update:** {fare_change}")

    for opt in partners:
        name = opt.get("book_with", "Partner")
        kind_tag = "Airline" if opt.get("is_airline") else "OTA"
        money = format_money(opt.get("price"), opt.get("currency") or currency, price_basis=price_basis, passenger_count=pax_count)
        bags = ", ".join(opt.get("baggage_prices") or [])
        bag_part = f" | Bags: {bags}" if bags else ""
        url = opt.get("url")
        lk = opt.get("link_kind")
        if lk == "secure_handoff_interstitial" and url and is_safe_http_url(url, allow_local=True):
            lines.append(
                f"- **{name}** ({kind_tag}) — {money}{bag_part} — [Open Booking Handoff]({url}) *(expires in 10 min, POST handoff, no auto-purchase)*"
            )
        elif lk == "direct_get_url" and url and is_safe_http_url(url):
            lines.append(f"- **{name}** ({kind_tag}) — {money}{bag_part} — [Open Booking Link]({url})")
        else:
            lines.append(f"- **{name}** ({kind_tag}) — {money}{bag_part} *(direct link unavailable)*")

    if unavailable:
        lines.append(f"\nNote: {unavailable}")
    if fallback_url and is_safe_http_url(fallback_url):
        lines.append(
            f"\nFallback (Google Flights search — NOT a direct airline booking link): [View on Google Flights]({fallback_url})"
        )
    return "\n".join(lines)
