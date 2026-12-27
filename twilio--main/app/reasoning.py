"""Bounded deterministic arithmetic and travel calculations.

Recognize explicitly requested, unambiguous computations; otherwise return
None and leave the turn to normal conversation routing. No expression is
executed as Python, and no live data is accessed or inferred.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, DecimalException, localcontext


@dataclass(frozen=True)
class DepartureDeadline:
    """A calculated hypothetical departure, in local wall time."""

    departure_minute: int
    travel_minutes: int
    cutoff_minutes: int


@dataclass
class ReasoningState:
    """Private per-conversation state for an explicitly referenced scenario."""

    deadline: DepartureDeadline | None = None

    def reset(self) -> None:
        self.deadline = None


_NUM = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_TOKEN = re.compile(rf"\s*(?P<number>{_NUM})|\s*(?P<op>[+\-*/()])")
_MAX = Decimal("1000000000000000000")


class _InvalidCalculation(ValueError):
    pass


def _bounded(value: Decimal) -> Decimal:
    if not value.is_finite() or abs(value) > _MAX:
        raise _InvalidCalculation("Value outside supported bounds")
    return value


def _decimal(value: str) -> Decimal:
    normalized = value.replace(",", "")
    if len(normalized) > 24:
        raise _InvalidCalculation("Numeric literal too long")
    return _bounded(Decimal(normalized))


class _Parser:
    """Bounded recursive descent parser, with conventional precedence."""

    def __init__(self, source: str) -> None:
        self.tokens: list[str] = []
        pos = 0
        while pos < len(source):
            m = _TOKEN.match(source, pos)
            if m is None:
                if not source[pos:].strip():
                    break
                raise _InvalidCalculation("Unsupported token")
            self.tokens.append(m.group("number") or m.group("op"))
            pos = m.end()
            if len(self.tokens) > 48:
                raise _InvalidCalculation("Too many tokens")
        self.pos = 0

    def peek(self) -> str | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def take(self) -> str:
        value = self.peek()
        if value is None:
            raise _InvalidCalculation("Incomplete expression")
        self.pos += 1
        return value

    def expr(self, depth: int = 0) -> Decimal:
        v = self.term(depth)
        while self.peek() in {"+", "-"}:
            op, right = self.take(), self.term(depth)
            v = _bounded(v + right if op == "+" else v - right)
        return v

    def term(self, depth: int) -> Decimal:
        v = self.factor(depth)
        while self.peek() in {"*", "/"}:
            op, right = self.take(), self.factor(depth)
            if op == "/" and right == 0:
                raise ZeroDivisionError
            v = _bounded(v * right if op == "*" else v / right)
        return v

    def factor(self, depth: int) -> Decimal:
        if depth > 12:
            raise _InvalidCalculation("Excessive nesting")
        token = self.take()
        if token in {"+", "-"}:
            v = self.factor(depth + 1)
            return v if token == "+" else _bounded(-v)
        if token == "(":
            v = self.expr(depth + 1)
            if self.take() != ")":
                raise _InvalidCalculation("Unclosed parentheses")
            return v
        if re.fullmatch(_NUM, token):
            return _decimal(token)
        raise _InvalidCalculation("Expected number or parentheses")

    def parse(self) -> Decimal:
        result = self.expr()
        if self.peek() is not None:
            raise _InvalidCalculation("Extra tokens")
        return result


def _display(value: Decimal, grouped: bool = False) -> tuple[str, bool]:
    """Keep at most 12 fractional places, explicitly flag rounding."""
    with localcontext() as ctx:
        ctx.prec = 48
        rounded = value.quantize(Decimal("0.000000000001"))
        if rounded == 0 and value != 0:
            return format(value.normalize(), ".6g"), True
        if rounded == rounded.to_integral():
            rendered = format(int(rounded), "," if grouped else "d")
        else:
            rendered = format(rounded, ",f" if grouped else "f").rstrip("0").rstrip(".")
        return rendered, rounded != value


def _shown(value: Decimal, grouped: bool = False) -> str:
    shown, approximate = _display(value, grouped)
    return ("approximately " if approximate else "") + shown


_ASK_MATH = re.compile(r"^(?:please\s+)?(?:what\s+is|what['’]s|calculate|compute|evaluate|work\s+out)\s+", re.I)
_MATH_SUFFIX = re.compile(
    r"(?:,?\s+(?:with|using|following)\s+(?:(?:the|normal|standard|usual|correct)\s+)*order\s+of\s+operations)$", re.I
)
_WORD_OPS = ((r"\b(?:multiplied\s+by|times)\b", "*"), (r"\bdivided\s+by\b", "/"), (r"\bplus\b", "+"), (r"\bminus\b", "-"))


def _math_expression(text: str) -> str | None:
    # Only the final explicitly requested math clause is considered. A topic
    # change before it does not change the expression. Other prose is rejected.
    clauses = re.split(r"(?<=[.!?])\s+(?=(?:what\s+is|what['’]s|calculate|compute|evaluate|work\s+out)\b)", text, flags=re.I)
    if len(clauses) > 1:
        # A complete flight command followed by arithmetic is a mixed request,
        # not permission to ignore the flight command.
        if len(clauses) != 2 or not re.fullmatch(
            r"(?:forget\s+(?:the\s+)?[\w ]{1,50}|never\s+mind(?:\s+[\w ]{1,40})?|"
            r"(?:a\s+)?(?:different|new|unrelated)\s+question|switch\s+topics)[.!?]",
            clauses[0].strip(), re.I,
        ):
            return None
    candidate = clauses[-1].strip().rstrip("?!").strip()
    requested = _ASK_MATH.match(candidate)
    if requested:
        candidate = candidate[requested.end():]
    candidate = _MATH_SUFFIX.sub("", candidate).strip().rstrip(".").strip()
    if not candidate or len(candidate) > 180:
        return None

    # Percentage-of, possibly followed by explicit + or - term(s), is only
    # recognized when the operand itself is a literal. Parentheses preserve
    # its precedence when multiple percentage terms occur.
    pattern = rf"(?<![\w.])({_NUM})\s*(?:percent|%)\s+of\s+({_NUM})(?![\w.])"
    candidate = re.sub(pattern, lambda m: f"({m.group(1)} / 100 * {m.group(2)})", candidate, flags=re.I)
    src = candidate.lower().replace("×", "*").replace("÷", "/").replace("−", "-")
    for pattern, op in _WORD_OPS:
        src = re.sub(pattern, op, src)
    if not re.fullmatch(r"[\d.,+\-*/()\s]+", src) or not re.search(r"[+*/-]", src):
        return None
    # Dates, ranges, and similar identifiers aren't calculations.
    if re.search(r"\b\d{1,4}[-/]\d{1,2}[-/]\d{1,4}\b", src):
        return None
    if not requested and not re.search(r"[+*/]", src) and " - " not in src:
        return None
    return src


def _try_percent_changes(text: str) -> str | None:
    """Recognize a literal starting value followed by explicit percent changes.

    Reverse calculations require a stated final number and explicit 'then'
    changes; percentages are applied successively, never added together.
    """
    t = text.strip().rstrip("?!").rstrip(".")
    # Example natural grammars: calculate 200 increased by 10% then decreased
    # by 15%; a number increased by ... becomes 156. Original number?
    part = rf"(?:increased|decreased|increases|decreases)\s+by\s+{_NUM}\s*(?:%|percent)"
    chain = rf"{part}(?:\s*,?\s+then\s+{part}){{0,5}}"
    fwd = re.fullmatch(rf"(?:calculate|compute|what\s+is|what['’]s)\s+(?P<value>{_NUM})\s+(?P<chain>{chain})", t, re.I)
    if fwd is None:
        fwd = re.fullmatch(
            rf"(?:a\s+number\s+of\s+|a\s+value\s+of\s+)?(?P<value>{_NUM})\s+(?P<chain>{chain})[.,]\s*"
            rf"(?:what\s+(?:is|will\s+be)\s+the\s+)?(?:final\s+(?:number|value|amount|result)|result)",
            t, re.I,
        )
    rev = re.fullmatch(
        rf"(?:a\s+)?number\s+(?P<chain>{chain})\s+(?:becomes|equals|is)\s+(?P<value>{_NUM})[.,]\s*(?:(?:what\s+(?:was|is)\s+the\s+)?original\s+number)", t, re.I
    )
    match = fwd or rev
    if not match:
        return None
    factor = Decimal(1)
    for m in re.finditer(rf"(increased|decreased|increases|decreases)\s+by\s+({_NUM})\s*(?:%|percent)", match.group("chain"), re.I):
        pct = _decimal(m.group(2)) / 100
        if m.group(1).lower().startswith("decrease"):
            if pct > 1:
                return None
            factor = _bounded(factor * (1 - pct))
        else:
            factor = _bounded(factor * (1 + pct))
    original = _decimal(match.group("value"))
    if rev and factor == 0:
        return None
    result = _bounded(original / factor if rev else original * factor)
    return f"The {'original number' if rev else 'result'} is {_shown(result)}."


def _try_arithmetic(text: str) -> str | None:
    try:
        with localcontext() as ctx:
            ctx.prec = 40
            percent = _try_percent_changes(text)
            if percent is not None:
                return percent
            expression = _math_expression(text)
            if expression is None:
                return None
            value = _Parser(expression).parse()
        return f"The answer is {_shown(value)}."
    except ZeroDivisionError:
        return "Division by zero is undefined."
    except (DecimalException, _InvalidCalculation, ValueError):
        return None


# Deadline calculation requires explicit local departure and two labeled
# durations. Extra durations/times and timezone conversion are declined.
_CLOCK = r"(?<![\w:])(?:(?:0?[1-9]|1[0-2])(?::[0-5]\d)?\s*(?:a\.?m\.?|p\.?m\.?)|(?:[01]?\d|2[0-3]):[0-5]\d(?!\s*[ap]\.?m\.?\b))(?![\w:])"
_DUR = (
    r"(?<![\w.\-−+])(?:"
    r"\d{1,2}\s*-?\s*(?:hours?|hrs?|h)(?!\w)(?:\s*(?:and\s+)?\d{1,3}\s*-?\s*(?:minutes?|mins?|m)(?!\w))?"
    r"|\d{1,3}\s*-?\s*(?:minutes?|mins?|m)(?!\w))"
)
_CLOCK_RE, _DUR_RE = re.compile(_CLOCK, re.I), re.compile(_DUR, re.I)
_NOUN = r"(?:shuttle|taxi|bus|drive|ride|journey|transfer|commute)"
_DEPARTURE = (
    rf"(?P<time>{_CLOCK})\s+(?:flight\s+)?departure\b",
    rf"\b(?:flight|plane)\s+(?:departs|leaves|takes\s+off)\s+(?:at\s+)?(?P<time>{_CLOCK})",
    rf"\bdeparture(?:\s+time)?\s+(?:(?:is\s+)?at|is|of)\s+(?P<time>{_CLOCK})",
    rf"\b(?:my|the|a)\s+flight\s+is\s+at\s+(?P<time>{_CLOCK})",
)
_TRAVEL = (
    rf"\b{_NOUN}\s+(?:takes|needs|lasts|requires)\s+(?P<duration>{_DUR})",
    rf"(?P<duration>{_DUR})\s+{_NOUN}\b",
    rf"\btravel\s+time(?:\s+to\s+the\s+airport)?\s+(?:is|of)\s+(?P<duration>{_DUR})",
    rf"\b(?:it\s+)?takes\s+(?P<duration>{_DUR})\s+to\s+(?:get\s+to|reach|travel\s+to)\s+(?:the\s+)?(?:airport|terminal)\b",
    rf"\b(?:airport|terminal)\s+is\s+(?P<duration>{_DUR})\s+away\b",
)
_CUTOFF = (
    rf"\b(?:boarding(?:\s+gate)?|gate)\s+(?:closes|ends|shuts|cuts\s+off)\s+(?P<duration>{_DUR})\s+(?:before|prior\s+to)\s+(?:(?:the|a|my|your)\s+)?(?:{_CLOCK}\s+)?(?:flight\s+)?(?:departure|takeoff)\b",
    rf"\b(?:boarding|gate)(?:\s+cutoff|\s+closing\s+time)\s+(?:is|will\s+be)\s+(?P<duration>{_DUR})\s+before\s+(?:(?:the|a|my|your)\s+)?(?:{_CLOCK}\s+)?(?:flight\s+)?(?:departure|takeoff)\b",
)
_DEADLINE_ASK = re.compile(
    r"\b(?:(?:when|how\s+early)\s+(?:should|must|do|can)\s+i\s+(?:need\s+to\s+)?(?:leave|depart|set\s+off|head\s+out)"
    r"|what\s+(?:is\s+the\s+)?(?:latest\s+)?time\s+(?:should|must|do|can)\s+i\s+(?:need\s+to\s+)?(?:leave|depart|set\s+off|head\s+out)"
    r"|latest\s+(?:(?:time\s+(?:to\s+|i\s+can\s+)?)?(?:leave|start)|departure(?:\s+time)?\s+from\s+home)"
    r"|how\s+late\s+can\s+i\s+leave)\b", re.I,
)
_REUSE = re.compile(
    r"\b(?:same|original|previous|unchanged)\s+(?:shuttle|taxi|bus|ride|travel|boarding|gate|cutoff|timings?|duration)"
    r"|\b(?:everything\s+else|other\s+(?:times|timings|details))\s+(?:stays\s+)?(?:the\s+same|unchanged)\b", re.I,
)
_UPDATE = (
    rf"\bdeparture(?:\s+time)?\s+(?:became|changes?\s+to|changed\s+to|shifts?\s+to|moves?\s+to|is\s+now|was\s+moved\s+to|were\s+at)\s+(?P<time>{_CLOCK})",
    rf"\bdeparture(?:\s+time)?\s+(?:changed\s+from\s+{_CLOCK}\s+to|from\s+{_CLOCK}\s+to)\s+(?P<time>{_CLOCK})",
    rf"\b(?:flight|plane)\s+(?:is\s+now(?:\s+at)?|now\s+(?:departs|leaves)(?:\s+at)?|was\s+moved\s+to)\s+(?P<time>{_CLOCK})",
)
_UNSUPPORTED_DEADLINE = re.compile(
    r"\b(?:time\s*zones?|utc|gmt|local\s+time\s+(?:in|at)|daylight\s+saving|different\s+time)\b"
    r"|\b(?:find|search|book|reserve|purchase|compare|show|list)\b.{0,45}\b(?:flights?|tickets?|fares?)\b", re.I,
)


def _clock(value: str) -> int:
    value = re.sub(r"[.\s]", "", value.lower())
    m = re.fullmatch(r"(\d{1,2})(?::(\d{2}))?(am|pm)", value)
    if m:
        hour, minute = int(m.group(1)), int(m.group(2) or "0")
        if not 1 <= hour <= 12 or not 0 <= minute <= 59:
            raise _InvalidCalculation("Invalid clock")
        return (hour % 12 + (12 if m.group(3) == "pm" else 0)) * 60 + minute
    m = re.fullmatch(r"(\d{1,2}):(\d{2})", value)
    if not m or not (0 <= int(m.group(1)) <= 23 and 0 <= int(m.group(2)) <= 59):
        raise _InvalidCalculation("Invalid clock")
    return int(m.group(1)) * 60 + int(m.group(2))


def _duration(value: str) -> int:
    hour = re.search(r"(\d{1,2})\s*-?\s*(?:hours?|hrs?|h)\b", value, re.I)
    minute = re.search(r"(\d{1,3})\s*-?\s*(?:minutes?|mins?|m)\b", value, re.I)
    if not hour and not minute:
        raise _InvalidCalculation("No duration")
    h, m = int(hour.group(1)) if hour else 0, int(minute.group(1)) if minute else 0
    if hour and minute and m >= 60:
        raise _InvalidCalculation("Ambiguous duration")
    return h * 60 + m


def _extract(patterns: tuple[str, ...], text: str, key: str, convert) -> int | None:
    values = {convert(m.group(key)) for p in patterns for m in re.finditer(p, text, re.I)}
    return next(iter(values)) if len(values) == 1 else None


def _clock_display(total: int) -> str:
    day, time = divmod(total, 24 * 60)
    hour, minute = divmod(time, 60)
    result = f"{hour % 12 or 12}:{minute:02d} {'AM' if hour < 12 else 'PM'}"
    if day == -1:
        result += " the previous day"
    elif day < -1:
        result += f" {abs(day)} days before departure day"
    return result


def _deadline_answer(s: DepartureDeadline) -> str:
    latest = s.departure_minute - s.travel_minutes - s.cutoff_minutes
    return (
        f"Leave by {_clock_display(latest)}. "
        f"That accounts for the {s.travel_minutes}-minute journey and boarding closing "
        f"{s.cutoff_minutes} minutes before departure, assuming the same local time zone."
    )


def _try_deadline(text: str, state: ReasoningState) -> str | None:
    if _UNSUPPORTED_DEADLINE.search(text):
        return None
    try:
        ask = _DEADLINE_ASK.search(text)
        if ask:
            dep = _extract(_DEPARTURE, text, "time", _clock)
            travel = _extract(_TRAVEL, text, "duration", _duration)
            cutoff = _extract(_CUTOFF, text, "duration", _duration)
            if dep is not None and travel is not None and cutoff is not None:
                # Do not silently omit an additional buffer or other time.
                durations = [_duration(m.group()) for m in _DUR_RE.finditer(text)]
                clocks = {_clock(m.group()) for m in _CLOCK_RE.finditer(text)}
                if sorted(durations) == sorted([travel, cutoff]) and clocks == {dep} and 0 <= travel <= 1440 and 0 <= cutoff <= 1440:
                    state.deadline = DepartureDeadline(dep, travel, cutoff)
                    return _deadline_answer(state.deadline)
        # Updates require explicit prior timing reference or another deadline
        # question. Unrelated flight searches cannot silently reuse this state.
        current = state.deadline
        if current is None or not (_REUSE.search(text) or ask) or _DUR_RE.search(text):
            return None
        dep = _extract(_UPDATE, text, "time", _clock)
        if dep is None and _REUSE.search(text):
            dep = _extract(_DEPARTURE, text, "time", _clock)
        if dep is None:
            return None
        clocks = {_clock(m.group()) for m in _CLOCK_RE.finditer(text)}
        if not clocks or not clocks.issubset({current.departure_minute, dep}):
            return None
        state.deadline = DepartureDeadline(dep, current.travel_minutes, current.cutoff_minutes)
        return _deadline_answer(state.deadline)
    except (DecimalException, _InvalidCalculation, ValueError):
        return None


# Exact connection feasibility from a supplied minimum and airport-local
# times; no route, itinerary, airport rules, or minimum is inferred.
_CONNECTION_ARRIVAL = (
    rf"\b(?:first|inbound|incoming)\s+flight\s+(?:lands|arrives)\s+at\s+(?P<time>{_CLOCK})",
    rf"\b(?:first|inbound|incoming)\s+flight\s+(?:arrival(?:\s+time)?\s+is\s+at)\s+(?P<time>{_CLOCK})",
)
_CONNECTION_DEPARTURE = (
    rf"\b(?:second|next|connecting|outbound)\s+(?:flight\s+)?(?:leaves|departs)\s+at\s+(?P<time>{_CLOCK})",
    rf"\b(?:second|next|connecting|outbound)\s+flight\s+departure(?:\s+time)?\s+is\s+at\s+(?P<time>{_CLOCK})",
)
_CONNECTION_MINIMUM = (
    rf"\b(?:minimum|required)\s+(?:connection|transfer)(?:\s+time)?\s+(?:is|of)\s+(?P<duration>{_DUR})",
    rf"\b(?:connection|transfer)\s+requires\s+(?:at\s+least\s+)?(?P<duration>{_DUR})",
)
_CONNECTION_ASK = re.compile(
    r"\b(?:is\s+(?:this|the)\s+(?:connection|transfer)\s+(?:feasible|possible|long\s+enough|sufficient)"
    r"|do\s+i\s+have\s+enough\s+time\s+(?:to\s+connect|for\s+the\s+connection)"
    r"|does\s+(?:this|the)\s+(?:connection|transfer)\s+meet\s+(?:the\s+)?minimum)\b", re.I
)


def _try_connection(text: str) -> str | None:
    if not _CONNECTION_ASK.search(text) or _UNSUPPORTED_DEADLINE.search(text):
        return None
    if re.search(r"\b(?:different\s+airports?|airport\s+change|terminal\s+change|additional|extra\s+buffer|separate\s+tickets|maybe|around|approximately|if\s+delayed)\b", text, re.I):
        return None
    try:
        arrival = _extract(_CONNECTION_ARRIVAL, text, "time", _clock)
        departure = _extract(_CONNECTION_DEPARTURE, text, "time", _clock)
        minimum = _extract(_CONNECTION_MINIMUM, text, "duration", _duration)
        if arrival is None or departure is None or minimum is None or minimum <= 0:
            return None
        if len(list(_CLOCK_RE.finditer(text))) != 2 or len(list(_DUR_RE.finditer(text))) != 1:
            return None
        next_day = bool(re.search(r"\b(?:next|following)\s+day\b", text, re.I))
        if departure < arrival and not next_day:
            return "Does the connecting flight depart the next day? I need that detail to calculate the connection time."
        gap = departure - arrival + (1440 if next_day else 0)
        if gap < 0:
            return None
        verdict = "Yes" if gap >= minimum else "No"
        return (f"{verdict}. The stated connection is {gap} minutes and the minimum is {minimum} minutes. "
                f"It {'meets' if gap >= minimum else 'does not meet'} the stated minimum, assuming the same airport-local time and no delays.")
    except (DecimalException, _InvalidCalculation, ValueError):
        return None


# Strict, explicit total-fare and base/tax/untaxed-fee grammars.
# Do not guess tax bases or currencies, infer unknown fees, or accept quotes.
_CUR = r"(?:INR|USD|EUR|GBP|rupees?|dollars?|euros?|pounds?|₹|\$|€|£)"
_MONEY = rf"(?:{_CUR}\s*{_NUM}|{_NUM}\s*{_CUR})"
_MONEY_RE = re.compile(rf"^(?:({_CUR})\s*({_NUM})|({_NUM})\s*({_CUR}))$", re.I)
_CUR_MAP = {
    "inr": "INR", "rupee": "rupees", "rupees": "rupees", "₹": "rupees",
    "usd": "USD", "dollar": "dollars", "dollars": "dollars", "$": "dollars",
    "eur": "EUR", "euro": "EUR", "euros": "EUR", "€": "EUR",
    "gbp": "GBP", "pound": "pounds", "pounds": "pounds", "£": "pounds",
}


def _money(value: str) -> tuple[Decimal, str]:
    match = _MONEY_RE.fullmatch(value.strip())
    if not match:
        raise _InvalidCalculation("Invalid fare")
    first, a, b, last = match.groups()
    return _decimal(a or b), _CUR_MAP[(first or last).lower()]


_PAX = r"(?:passengers?|travell?ers?|people|persons?)"
_ASK_TOTAL = r"(?:what\s+is\s+(?:the\s+)?|what['’]s\s+(?:the\s+)?|calculate\s+(?:the\s+)?|compute\s+(?:the\s+)?)"
_TOTAL = rf"{_ASK_TOTAL}total(?:\s+(?:fare|cost|price))?"
_FARE_TOTAL = (
    rf"{_ASK_TOTAL}total\s+(?:fare|cost|price)\s+for\s+(?P<count>\d{{1,2}})\s+{_PAX}\s+at\s+(?P<fare>{_MONEY})\s+(?:each|per\s+{_PAX})",
    rf"(?:a\s+)?(?:fare|ticket)\s+costs\s+(?P<fare>{_MONEY})\s+(?:each|per\s+{_PAX})[.,]\s*{_TOTAL}\s+for\s+(?P<count>\d{{1,2}})\s+{_PAX}",
    rf"(?P<count>\d{{1,2}})\s+{_PAX}\s+(?:each\s+pay|pay\s+each)\s+(?P<fare>{_MONEY})[.,]\s*{_TOTAL}",
)
_FARE_TAX = (
    rf"{_ASK_TOTAL}total\s+fare\s*:\s*base\s+(?P<base>{_MONEY})\s*,\s*tax\s+(?P<rate>{_NUM})\s*%\s+of\s+(?:the\s+)?base\s*,\s*(?:an?\s+)?untaxed\s+fee\s+(?P<fee>{_MONEY})",
    rf"(?:the\s+)?base\s+fare\s+is\s+(?P<base>{_MONEY})[.,]\s*(?:the\s+)?tax\s+is\s+(?P<rate>{_NUM})\s*%\s+of\s+(?:the\s+)?base[.,]\s*(?:there\s+is\s+)?(?:an?\s+)?untaxed\s+(?P<fee>{_MONEY})\s+fee[.,]\s*{_TOTAL}",
)


def _try_fare_total(text: str) -> str | None:
    candidate = text.strip().rstrip("?!.").strip()
    if len(candidate) > 300:
        return None
    try:
        with localcontext() as ctx:
            ctx.prec = 40
            for pattern in _FARE_TOTAL:
                match = re.fullmatch(pattern, candidate, re.I)
                if match:
                    fare, currency = _money(match.group("fare"))
                    count = int(match.group("count"))
                    if count < 1:
                        return None
                    total = _bounded(fare * count)
                    return (
                        f"The total is {_shown(total, True)} {currency} "
                        f"for {count} passenger{'s' if count != 1 else ''}, "
                        "based on the stated per-person price."
                    )
            for pattern in _FARE_TAX:
                match = re.fullmatch(pattern, candidate, re.I)
                if match:
                    base, currency = _money(match.group("base"))
                    fee, fee_currency = _money(match.group("fee"))
                    if currency != fee_currency:
                        return None
                    tax = _bounded(base * _decimal(match.group("rate")) / 100)
                    total = _bounded(base + tax + fee)
                    return (
                        f"The total is {_shown(total, True)} {currency}, "
                        f"including {_shown(tax, True)} {currency} tax on the stated base and the untaxed fee."
                    )
    except (DecimalException, _InvalidCalculation, ValueError):
        return None
    return None


# Verify explicit additive affordability questions without asking the model
# to produce a yes/no verdict independently of the arithmetic.
_COST_ITEM = re.compile(
    rf"\b(?:an?\s+|the\s+)?(?P<item>[a-z][a-z -]{{0,45}}?)\s+costs?\s+(?P<amount>{_MONEY})(?!\w|\.\d)", re.I
)
_AVAILABLE = re.compile(
    rf"\b(?:i\s+have|my\s+budget\s+is|i\s+can\s+spend)\s+(?P<amount>{_MONEY})(?!\w|\.\d)", re.I
)
_AFFORD_ASK = re.compile(r"\bcan\s+i\s+afford\s+(?:both|all(?:\s+of\s+them)?)\s*\?", re.I)
_MONEY_SCAN = re.compile(rf"(?<![\w.]){_MONEY}(?!\w|\.\d)", re.I)


def _try_affordability(text: str) -> str | None:
    if not _AFFORD_ASK.search(text) or re.search(
        r"\b(?:discount|coupon|refund|exchange\s+rate|each|per\s+person|might|unless|"
        r"excluding|plus\s+tax|not\s+cost|doesn['’]t\s+cost|do\s+not\s+cost|or\s+less|per\b|daily|weekly|estimated|"
        r"find|search|book|buy\s+now)\b|%", text, re.I
    ):
        return None
    items = list(_COST_ITEM.finditer(text))
    budgets = list(_AVAILABLE.finditer(text))
    prices = list(_MONEY_SCAN.finditer(text))
    if len(items) < 2 or len(items) > 4 or len(budgets) != 1 or len(prices) != len(items) + 1:
        return None
    if re.search(r"\bafford\s+both\b", text, re.I) and len(items) != 2:
        return None
    try:
        budget, currency = _money(budgets[0].group("amount"))
        costs = [_money(m.group("amount")) for m in items]
        if any(c != currency for _, c in costs):
            return None
        total = _bounded(sum((v for v, _ in costs), Decimal(0)))
        verdict = "Yes" if total <= budget else "No"
        balance = budget - total
        def money_display(amount: Decimal) -> str:
            unit = {"dollars": "dollar", "rupees": "rupee", "pounds": "pound"}.get(currency, currency) if amount == 1 else currency
            return f"{_shown(amount, True)} {unit}"
        difference = (f"You would have {money_display(balance)} left."
                      if balance >= 0 else f"You are short by {money_display(-balance)}.")
        return f"{verdict}. The stated costs total {money_display(total)}. {difference}"
    except (DecimalException, _InvalidCalculation, ValueError):
        return None


def try_reasoning_reply(user_text: str, state: ReasoningState) -> str | None:
    """Return a locally verified reply, or None without speculative parsing."""
    text = user_text.strip()
    if not text or len(text) > 1200:
        return None
    return _try_deadline(text, state) or _try_connection(text) or _try_affordability(text) or _try_fare_total(text) or _try_arithmetic(text)
