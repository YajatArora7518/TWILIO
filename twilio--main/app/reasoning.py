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
_TOKEN = re.compile(rf"\s*(?P<number>{_NUM})|\s*(?P<op>\*\*|[+\-*/^()])")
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
        elif re.fullmatch(_NUM, token):
            v = _decimal(token)
        else:
            raise _InvalidCalculation("Expected number or parentheses")
        # Power binds more tightly than unary minus and associates rightward.
        # Restrict exponents to small integers; never evaluate arbitrary code.
        if self.peek() in {"^", "**"}:
            self.take()
            exponent = self.factor(depth + 1)
            if exponent != exponent.to_integral_value() or abs(exponent) > 24:
                raise _InvalidCalculation("Unsupported exponent")
            if v == 0 and exponent < 0:
                raise ZeroDivisionError
            if v == 0 and exponent == 0:
                raise _InvalidCalculation("Indeterminate zero to the zero")
            v = _bounded(v ** int(exponent))
        return v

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
    if not re.fullmatch(r"[\d.,+\-*/^()\s]+", src) or not re.search(r"[+*/^-]", src):
        return None
    # Dates, ranges, and similar identifiers aren't calculations.
    if re.search(r"\b\d{1,4}[-/]\d{1,2}[-/]\d{1,4}\b", src):
        return None
    if not requested and not re.search(r"[+*/^]", src) and " - " not in src:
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
    return (_try_known_aviation_definition(text) or _try_cyclic_calendar(text) or _try_propositional_choice(text) or _try_hypothetical_flight_choice(text) or
            _try_deadline(text, state) or _try_connection(text) or _try_affordability(text) or _try_fare_total(text) or _try_arithmetic(text))

# Explicit answer-format contracts are deliberately narrow: a multiple-choice
# quiz must provide labeled options and request a single letter. An arbitrary
# travel request mentioning an option or a letter is not a quiz.
_CHOICE_ONLY = re.compile(
    r"\b(?:(?:reply|respond|answer|give|return)\s+(?:(?:with|using)\s+)?"
    r"(?:(?:only|just)\s+)?(?:(?:the|one|a|single)\s+)?(?:option\s+)?letter(?:\s+only)?"
    r"|(?:one|single|option)\s+letter\s+only|only\s+(?:the\s+)?(?:option\s+)?letter)\b",
    re.I,
)
_OPTION_LABEL = re.compile(r"(?:^|[,;:.!?\n]\s*)\s*([A-F])(?:[).:]\s*|\s+(?=\S))")
_LIVE_ACTION = re.compile(
    r"\b(?:search|look\s+up|find|check|show|book|reserve)\b.{0,45}\b(?:flights?|tickets?|fares?|booking\s+links?)\b",
    re.I,
)
_WORD_LIMIT = re.compile(r"\b(?:at\s+most|no\s+more\s+than|maximum(?:\s+of)?|within|under)\s+(\d{1,2})\s+words?\b|\b(\d{1,2})\s*[- ]?words?\s+(?:maximum|or\s+(?:fewer|less))\b", re.I)


def requested_choice_labels(text: str) -> tuple[str, ...]:
    """Return an ordered A..F choice set only for explicit letter-only requests."""
    if not _CHOICE_ONLY.search(text) or _LIVE_ACTION.search(text):
        return ()
    # In prose, the article "A" may be mistaken for the first option. Start
    # from the last question mark, or the last colon before an ordered sequence.
    options = text.split("?")[-1] if "?" in text else text
    labels = [m.group(1) for m in _OPTION_LABEL.finditer(options)]
    for start in range(len(labels)-1, -1, -1):
        if labels[start] != "A":
            continue
        end = start + 1
        while end < len(labels) and end-start<6 and labels[end] == chr(ord("A")+end-start):
            end += 1
        if end-start >= 2:
            return tuple(labels[start:end])
    return ()


def requested_word_limit(text: str) -> int | None:
    match = _WORD_LIMIT.search(text)
    if not match:
        return None
    n = int(match.group(1) or match.group(2))
    if re.search(r"\bunder\s+\d{1,2}\s+words?\b", match.group(0), re.I):
        n -= 1
    return n if 5 <= n <= 80 else None


def spoken_word_count(text: str) -> int:
    return len(re.findall(r"\b[\w]+(?:[-'][\w]+)*\b", text))


def normalize_choice_answer(text: str, labels: tuple[str, ...]) -> str | None:
    """Return only a unique declared choice; reject conflicting verdicts.

    Format validation is NOT semantic verification of the selected option.
    """
    clean = text.strip().replace("**", "").replace("\x60", "")
    single = re.fullmatch(r"(?:(?:answer|option)\s*:?\s*)?([A-F])[.!]?",clean,re.I)
    if single:
        letter=single.group(1).upper()
        return letter if letter in labels else None
    marks=[]
    for m in re.finditer(r"(?:^|[.!?]\s+|\n+)\s*(?:final\s+)?(?:answer|option|correction)\s*[: ]\s*([A-F])\b|^\s*([A-F])\s*(?:[.!]|\n|$)",clean,re.I):
        marks.append((m.group(1) or m.group(2)).upper())
    return marks[0] if marks and len(set(marks))==1 and marks[0] in labels else None


def _split_choice_question(text: str) -> tuple[str, str, dict[str, str]] | None:
    """Split an explicit quiz into premises/question and labeled option text."""
    if not requested_choice_labels(text) or "?" not in text:
        return None
    before, tail = text.rsplit("?", 1)
    matches=list(_OPTION_LABEL.finditer(tail))
    labels=requested_choice_labels(text)
    for idx, match in enumerate(matches):
        if match.group(1)!="A":
            continue
        selected=matches[idx:idx+len(labels)]
        if tuple(m.group(1) for m in selected)!=labels:
            continue
        options={}
        for j,m in enumerate(selected):
            end=selected[j+1].start() if j+1<len(selected) else len(tail)
            raw=tail[m.end():end]
            raw=_CHOICE_ONLY.split(raw,maxsplit=1)[0].strip(" .,;\n")
            options[m.group(1)]=raw
        # The final sentence before ? is the question.
        parts=re.split(r"(?<=[.!])\s+",before.strip())
        return " ".join(parts[:-1]),parts[-1],options
    return None


def _try_cyclic_calendar(text: str) -> str | None:
    parts=_split_choice_question(text)
    if not parts:return None
    premises,question,options=parts
    match=re.fullmatch(
        r"(?:a\s+)?fictional\s+(?:week\s+has|planet\s+has\s+days|calendar\s+has\s+days)\s+"
        r"([A-Za-z, ]+?)\s+(?:only|repeating)\.\s+today\s+is\s+([A-Za-z]+)\.",
        premises,re.I)
    when=re.fullmatch(r"(?:what\s+day\s+is\s+)?(\d{1,6})\s+days?\s+later",question,re.I)
    if not match or not when:return None
    days=[d.strip().lower() for d in match.group(1).split(",")]
    if not 2<=len(days)<=14 or len(set(days))!=len(days) or any(not re.fullmatch(r"[a-z]+",d) for d in days):return None
    today=match.group(2).lower()
    if today not in days:return None
    answer=days[(days.index(today)+int(when.group(1)))%len(days)]
    labels=[label for label,value in options.items() if value.lower()==answer]
    return labels[0] if len(labels)==1 else None


def _logic_atom(text: str):
    m=re.fullmatch(r"(?:(not)\s+)?([A-Z])(?:\s+(?:is\s+)?(?:necessarily\s+)?(true|false))?",text.strip(),re.I)
    if not m:return None
    var=m.group(2).upper(); value=(m.group(3) or "true").lower()=="true"
    if m.group(1):value=not value
    return ("atom",var,value)


def _logic_formula(text: str):
    """Recognize a small explicit propositional grammar, no arbitrary code."""
    text=text.strip(" .")
    m=re.fullmatch(r"if\s+(.+?)(?:\s+then\s+|,\s+)(.+)",text,re.I)
    if not m:m=re.fullmatch(r"(.+?)\s+implies\s+(.+)",text,re.I)
    if m:
        left,right=_logic_atom(m.group(1)),_logic_atom(m.group(2))
        return ("implies",left,right) if left and right else None
    m=re.fullmatch(r"(at\s+least|exactly)\s+(one|two|three|[1-6])\s+of\s+([A-Z](?:\s*(?:,\s*|\s+and\s+|\s+)[A-Z])+)(?:\s+(?:is|are)\s+true)?",text,re.I)
    if m:
        names=tuple(re.findall(r"\b[A-Z]\b",m.group(3).upper()))
        if len(set(names))!=len(names):return None
        count={"one":1,"two":2,"three":3}.get(m.group(2).lower(),m.group(2))
        return ("atleast" if m.group(1).lower().startswith("at") else "exact",names,int(count))
    m=re.fullmatch(r"([A-Z])\s+and\s+([A-Z])\s+(?:are\s+)?both\s+(true|false)",text,re.I)
    if m:return ("and",("atom",m.group(1).upper(),m.group(3).lower()=="true"),("atom",m.group(2).upper(),m.group(3).lower()=="true"))
    return _logic_atom(text)


def _logic_vars(formula):
    kind,*p=formula
    if kind=="atom":return {p[0]}
    if kind in ("atleast","exact"):return set(p[0])
    return _logic_vars(p[0])|_logic_vars(p[1])


def _logic_eval(formula,assignment):
    kind,*p=formula
    if kind=="atom":return assignment[p[0]]==p[1]
    if kind in ("atleast","exact"):
        count=sum(assignment[v] for v in p[0])
        return count>=p[1] if kind=="atleast" else count==p[1]
    left,right=_logic_eval(p[0],assignment),_logic_eval(p[1],assignment)
    return (not left or right) if kind=="implies" else left and right


def _try_propositional_choice(text: str) -> str | None:
    """Truth-table proof over a fully parsed bounded set of explicit premises."""
    from itertools import product
    parts=_split_choice_question(text)
    if not parts:return None
    premises,question,options=parts
    premises=re.sub(r"^(?:a\s+chain\s+of\s+rules\s+says|a\s+rule\s+says|given\s+that)\s+", "",premises,flags=re.I)
    clauses=re.split(r"[.;]\s*|,\s+(?=(?:[A-Z]\s+implies|and\s+[A-Z]\s+is))",premises.strip(" ."))
    clauses=[re.sub(r"^and\s+","",c.strip(),flags=re.I) for c in clauses]
    rules=[_logic_formula(c) for c in clauses if c]
    if not rules or any(r is None for r in rules):return None
    satisfiable=bool(re.fullmatch(r"(?:is|can there be)\s+a\s+consistent\s+assignment\s+possible",question,re.I))
    if not satisfiable and not re.fullmatch(r"(?:which|what)\s+(?:necessarily\s+follows|must\s+(?:hold|be\s+true)|is\s+guaranteed)",question,re.I):return None
    formulas={} if satisfiable else {k:_logic_formula(v) for k,v in options.items()}
    if any(f is None for f in formulas.values()):return None
    names=sorted(set().union(*(_logic_vars(r) for r in [*rules,*formulas.values()])))
    if not 1<=len(names)<=8:return None
    valid=[dict(zip(names,bits)) for bits in product((False,True),repeat=len(names)) if all(_logic_eval(r,dict(zip(names,bits))) for r in rules)]
    if satisfiable:
        expected="yes" if valid else "no"
        answer=[k for k,v in options.items() if v.lower()==expected]
    elif not valid:return None  # never conclude everything from inconsistent premises
    else:answer=[k for k,f in formulas.items() if all(_logic_eval(f,a) for a in valid)]
    return answer[0] if len(answer)==1 else None


def _try_hypothetical_flight_choice(text: str) -> str | None:
    """Check complete, explicitly structured hypothetical option tables.

    Unknown clauses or mixed units fall through. This never searches inventory
    or represents a fictional option as an actual available flight.
    """
    parts=_split_choice_question(text)
    if not parts:return None
    premises,question,options=parts
    if not re.search(r"\b(?:hypothetical|fictional|made[- ]up)\b",premises,re.I):return None
    if not re.fullmatch(r"which\s+(?:qualifies|option|meets\s+both|is\s+(?:cheapest|fastest)\s+among\s+eligible)",question,re.I):return None
    comparison=r"strictly below|under|below|less than|at most|no more than|within|up to"
    strict={"strictly below","under","below","less than"}
    num=_NUM
    stop_word=r"non[- ]?stop|\d+\s*stops?"
    def parse_stop(s):
        return 0 if s.lower().startswith("non") else int(re.match(r"\d+",s).group())
    def numeric(s):return _decimal(s)
    def pick(rows,metric=None):
        if not rows:return None
        if metric:
            best=min(r[1] for r in rows); rows=[r for r in rows if r[1]==best]
        return rows[0][0] if len(rows)==1 else None
    try:
        # Explicit minimum transfer and maximum total elapsed time.
        m=re.fullmatch(rf"(?:a\s+)?fictional\s+connection\s+requires\s+at\s+least\s+({num})\s+minutes?\s+and\s+the\s+total\s+itinerary\s+must\s+be\s+({comparison})\s+({num})\s+(hours?|minutes?)\.",premises,re.I)
        if m:
            minimum=numeric(m[1]); cap=numeric(m[3])*(60 if m[4].lower().startswith("hour") else 1); rows=[]
            for k,v in options.items():
                opt=re.fullmatch(rf"({num})[- ]minutes?\s+transfer,\s*({num})[- ]minutes?\s+total",v,re.I)
                if not opt:return None
                transfer,total=map(numeric,opt.groups())
                if 0<=transfer<=total and transfer>=minimum and (total<cap if m[2].lower() in strict else total<=cap):rows.append((k,total))
            return pick(rows)
        # Explicit common per-passenger fees; decimal arithmetic, party total.
        m=re.fullmatch(rf"hypothetical\s+flight\s+fares\s+are\s+per\s+travel(?:l)?er\s+for\s+(\d+|one|two|three|four|five|six|seven|eight|nine)\s+people,\s*budget\s+({num})\s+total\s+including\s+({num})\s+per\s+travel(?:l)?er\s+in\s+fees,\s*maximum\s+(\d+|one|two|zero)\s+stops?\.",premises,re.I)
        names={"zero":0,"one":1,"two":2,"three":3,"four":4,"five":5,"six":6,"seven":7,"eight":8,"nine":9}
        def smallint(x):return names[x.lower()] if x.lower() in names else int(x)
        if m:
            count,cap,fee,stop=smallint(m[1]),numeric(m[2]),numeric(m[3]),smallint(m[4]);rows=[]
            if not 1<=count<=9:return None
            for k,v in options.items():
                opt=re.fullmatch(rf"({num})\s+plus\s+fees,\s*({stop_word})",v,re.I)
                if not opt:return None
                total=(numeric(opt[1])+fee)*count
                if total<=cap and parse_stop(opt[2])<=stop:rows.append((k,total))
            return pick(rows,"price" if "cheapest" in question.lower() else None)
        # Alternate explicit table ordered price, elapsed minutes, stops,
        # with a stated optimization objective and all constraints.
        m=re.fullmatch(rf"use\s+only\s+these\s+fictional\s+choices\.\s+the\s+(?:travel(?:l)?er|passenger|caller)\s+accepts\s+at\s+most\s+(\d+)\s+stops?\s+and\s+a\s+total\s+time\s+of\s+({num})\s+minutes?\.\s+choose\s+(fastest|cheapest)\s+among\s+those\s+costing\s+({comparison})\s+({num})\.",premises,re.I)
        if m:
            max_stops=int(m[1]);max_time=numeric(m[2]);sort=m[3].lower();cap=numeric(m[5]);rows=[]
            for k,v in options.items():
                opt=re.fullmatch(rf"({num}),\s*({num})\s*(?:min|minutes?),\s*({stop_word})",v,re.I)
                if not opt:return None
                price,duration=numeric(opt[1]),numeric(opt[2])
                if (price<cap if m[4].lower() in strict else price<=cap) and duration<=max_time and parse_stop(opt[3])<=max_stops:
                    rows.append((k,duration if sort=="fastest" else price))
            return pick(rows,"rank")
        # Uniform price / stops / time table. All three constraints must be
        # present and parsed; any unknown constraint prevents a decision.
        clean=re.sub(r"^hypothetical\s+(?:trip|options\s+only)\.\s*","",premises,flags=re.I).strip(" .")
        if clean==premises.strip(" ."):return None
        clean=re.sub(r"^you\s+must\s+","",clean,flags=re.I)
        clauses=[re.sub(r"^and\s+","",c.strip(),flags=re.I) for c in re.split(r",\s*",clean)]
        budget=None; stops=None; limitation=None; currency=None
        for clause in clauses:
            b=re.fullmatch(rf"(?:budget|spend)\s+({comparison})\s+({num})(?:\s+(INR|USD|EUR|GBP|rupees|dollars))?",clause,re.I)
            st=re.fullmatch(r"(?:maximum|at\s+most)\s+(\d+|one|two|zero)\s+stops?",clause,re.I)
            direct=re.fullmatch(r"(?:use\s+a\s+)?non[- ]?stop(?:\s+flight|\s+only)?",clause,re.I)
            duration=re.fullmatch(rf"duration\s+({comparison})\s+({num})\s+(hours?|minutes?)",clause,re.I)
            arrival=re.fullmatch(r"arrive\s+(by|before)\s+([01]\d|2[0-3]):([0-5]\d)",clause,re.I)
            if b and budget is None:budget=(numeric(b[2]),b[1].lower() in strict);currency=(b[3] or "").lower()
            elif st and stops is None:stops=smallint(st[1])
            elif direct and stops is None:stops=0
            elif duration and limitation is None:limitation=("minutes",numeric(duration[2])*(60 if duration[3].lower().startswith("hour") else 1),duration[1].lower() in strict)
            elif arrival and limitation is None:limitation=("arrival",int(arrival[2])*60+int(arrival[3]),arrival[1].lower()=="before")
            else:return None
        if budget is None or stops is None or limitation is None:return None
        rows=[]
        for k,v in options.items():
            opt=re.fullmatch(rf"({num})(?:\s+(INR|USD|EUR|GBP|rupees|dollars))?,\s*({stop_word}),\s*(.+)",v,re.I)
            if not opt or (opt[2] or "").lower()!=currency:return None
            fare=numeric(opt[1]);nstop=parse_stop(opt[3]);unit,cap,exclusive=limitation
            if unit=="arrival":
                tm=re.fullmatch(r"([01]\d|2[0-3]):([0-5]\d)",opt[4])
                if not tm:return None
                value=int(tm[1])*60+int(tm[2])
            else:
                tm=re.fullmatch(rf"({num})\s*(?:min|minutes?)",opt[4],re.I)
                if not tm:return None
                value=numeric(tm[1])
            if (fare<budget[0] if budget[1] else fare<=budget[0]) and nstop<=stops and (value<cap if exclusive else value<=cap):
                rows.append((k,value if "fastest" in question.lower() else fare))
        return pick(rows,"rank" if re.search(r"cheapest|fastest",question,re.I) else None)
    except (ValueError,DecimalException,_InvalidCalculation):
        return None


def _try_known_aviation_definition(text: str) -> str | None:
    """Short verified domain definitions; never infer a real flight status.

    Deliberately match simple definition/capability requests only, not requests
    about a particular real fare, refund eligibility, airline or itinerary.
    """
    if _LIVE_ACTION.search(text):
        return None
    t=re.sub(r"\bin\s+(?:at\s+most|no\s+more\s+than|under)\s+\d{1,2}\s+words?\s*,?\s*", "",text,flags=re.I)
    t=re.sub(r"\b(?:in\s+)?\d{1,2}\s+words?\s+or\s+(?:fewer|less)\s*,?\s*", "",t,flags=re.I)
    t=re.sub(r"^use\s+","",t,flags=re.I).strip(" .?!,")
    # Questions about an explicitly invented example and a lack of verified
    # information are not requests to query a real flight by number.
    if (
        re.search(r"\b(?:fictional|imaginary|invented|made[- ]up)\s+flight\b",text,re.I)
        and re.search(r"\bwithout\s+(?:live\s+data|verified\s+data|verification|data)\b",text,re.I)
        and re.search(r"\b(?:confirm|verify|know|status|exist)\b",text,re.I)
    ):
        reply="I can't confirm that flight's existence or status without verified data."
    elif re.fullmatch(r"(?:describe|define|explain|what\s+is)\s+(?:a\s+)?connecting\s+(?:flight|itinerary)",t,re.I):
        reply="A connecting itinerary requires changing to another flight at an intermediate airport."
    elif re.fullmatch(r"(?:describe|define|explain|what\s+is)\s+(?:a\s+)?non[- ]?stop\s+flight|(?:explain\s+)?what\s+(?:the\s+word\s+)?['’\x22]?non[- ]?stop['’\x22]?\s+means\s+on\s+(?:a\s+)?flight\s+itinerary",t,re.I):
        reply="A nonstop flight reaches its destination without any scheduled intermediate stops."
    elif re.fullmatch(r"(?:explain\s+why\s+)?boarding\s+time\s+is\s+not\s+departure\s+time|(?:explain|what\s+is)\s+the\s+difference\s+between\s+boarding\s+time\s+and\s+departure\s+time",t,re.I):
        reply="Boarding time is when passengers enter the aircraft; departure time is when the flight is scheduled to leave."
    elif re.fullmatch(r"(?:what\s+does\s+(?:a\s+)?refundable\s+ticket\s+mean|(?:describe|define|explain|what\s+is)\s+(?:a\s+)?refundable\s+ticket)",t,re.I):
        reply="A refundable ticket permits a refund under its fare rules; conditions or fees may apply."
    else:return None
    limit=requested_word_limit(text)
    return reply if limit is None or spoken_word_count(reply)<=limit else None
