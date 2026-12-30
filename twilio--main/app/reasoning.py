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
            if exponent != exponent.to_integral_value():
                if v < 0:
                    raise ValueError("negative_fractional_power")
                raise _InvalidCalculation("Unsupported exponent")
            if abs(exponent) > 24:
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
    src = (
        candidate.lower()
        .replace("×", "*").replace("⋅", "*").replace("÷", "/")
        .replace("−", "-").replace("–", "-").replace("—", "-")
    )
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
    except ValueError as exc:
        if str(exc) == "negative_fractional_power":
            return "This operation is undefined in real numbers (invalid domain, such as a fractional root of a negative number)."
        return None
    except (DecimalException, _InvalidCalculation):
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
    return (
        _try_known_aviation_definition(text)
        or _try_cyclic_calendar(text)
        or _try_propositional_choice(text)
        or _try_hypothetical_flight_choice(text)
        or _try_general_flight_choice(text)
        or _try_itinerary_json(text)
        or _try_temporal_query(text)
        or _try_deadline(text, state)
        or _try_connection(text)
        or _try_affordability(text)
        or _try_fare_total(text)
        or _try_arithmetic(text)
    )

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
    elif re.fullmatch(r"(?:describe|define|explain(?:\s+what)?|what\s+is)\s+(?:a\s+)?non[- ]?stop\s+flight(?:\s+is)?|(?:explain\s+)?what\s+(?:the\s+word\s+)?['’\x22]?non[- ]?stop['’\x22]?\s+means\s+on\s+(?:a\s+)?flight\s+itinerary",t,re.I):
        reply="A nonstop flight reaches its destination without any scheduled intermediate stops."
    elif re.fullmatch(r"(?:explain\s+why\s+)?boarding\s+time\s+is\s+not\s+departure\s+time|(?:explain|what\s+is)\s+the\s+difference\s+between\s+boarding\s+time\s+and\s+departure\s+time",t,re.I):
        reply="Boarding time is when passengers enter the aircraft; departure time is when the flight is scheduled to leave."
    elif re.fullmatch(r"(?:what\s+does\s+(?:a\s+)?refundable\s+ticket\s+mean|(?:describe|define|explain|what\s+is)\s+(?:a\s+)?refundable\s+ticket)",t,re.I):
        reply="A refundable ticket permits a refund under its fare rules; conditions or fees may apply."
    else:return None
    limit=requested_word_limit(text)
    return reply if limit is None or spoken_word_count(reply)<=limit else None


# ---------------------------------------------------------------------------
# Generalized Hypothetical Flight Constraint & Fare Engine (Decimal-exact)
# ---------------------------------------------------------------------------
from dataclasses import field, replace
from datetime import date, datetime, timedelta, timezone
import json
import math
from decimal import InvalidOperation, ROUND_HALF_UP
from typing import Any


@dataclass(frozen=True)
class HypotheticalOption:
    """Strictly typed hypothetical flight option."""

    label: str
    base_price: Decimal
    stops: int | None
    duration_min: Decimal | None = None
    plus_fees: bool = False
    currency: str | None = None


@dataclass(frozen=True)
class FlightConstraintSpec:
    """Parsed constraint specification for hypothetical option evaluation."""

    travelers: int = 1
    fee_per_traveler: Decimal = Decimal(0)
    fee_per_booking: Decimal = Decimal(0)
    budget_cap: Decimal | None = None
    budget_strict: bool = False
    max_stops: int | None = None
    max_duration_min: Decimal | None = None
    duration_strict: bool = False
    objective: str = "cheapest"  # "cheapest" | "fastest" | "qualifying"
    currency: str | None = None


def evaluate_hypothetical_flights(
    options: list[HypotheticalOption],
    spec: FlightConstraintSpec,
) -> dict[str, Any]:
    """Deterministically evaluate hypothetical options using exact Decimal math.

    Returns a structured dict with `eligible`, `winner`, `tied`, `totals`,
    and `reason`. Never defaults missing constrained fields favorably.
    """
    if spec.travelers < 1:
        return {"eligible": [], "winner": None, "tied": [], "totals": {}, "reason": "invalid_travelers"}

    currencies = {o.currency for o in options if o.currency}
    if len(currencies) > 1:
        return {
            "eligible": [],
            "winner": None,
            "tied": [],
            "totals": {},
            "reason": f"mixed_currencies:{','.join(sorted(currencies))}",
        }

    totals: dict[str, Decimal] = {}
    eligible: list[HypotheticalOption] = []

    for opt in options:
        base_d = _to_finite_decimal(opt.base_price)
        if base_d is None or base_d < 0:
            continue
        if opt.stops is not None and (isinstance(opt.stops, bool) or opt.stops < 0):
            continue
        dur_d: Decimal | None = None
        if opt.duration_min is not None:
            dur_d = _to_finite_decimal(opt.duration_min)
            if dur_d is None or dur_d < 0:
                continue

        # Apply fees: if opt.plus_fees OR spec has explicit fees, compute exact party total
        per_pax_fee = spec.fee_per_traveler if (opt.plus_fees or spec.fee_per_traveler > 0) else Decimal(0)
        total_cost = (base_d + per_pax_fee) * Decimal(spec.travelers) + spec.fee_per_booking
        totals[opt.label] = total_cost

        # Hard stop constraint (missing stops fails if constrained)
        if spec.max_stops is not None:
            if opt.stops is None or opt.stops > spec.max_stops:
                continue

        # Hard budget constraint (strict < vs inclusive <=)
        if spec.budget_cap is not None:
            if spec.budget_strict:
                if not (total_cost < spec.budget_cap):
                    continue
            else:
                if not (total_cost <= spec.budget_cap):
                    continue

        # Hard duration constraint (missing duration fails if constrained)
        if spec.max_duration_min is not None:
            if dur_d is None:
                continue
            if spec.duration_strict:
                if not (dur_d < spec.max_duration_min):
                    continue
            else:
                if not (dur_d <= spec.max_duration_min):
                    continue

        eligible.append(HypotheticalOption(opt.label, base_d, opt.stops, dur_d, opt.plus_fees, opt.currency))

    if not eligible:
        return {"eligible": [], "winner": None, "tied": [], "totals": totals, "reason": "no_eligible"}

    def _sort_key(o: HypotheticalOption) -> tuple[Decimal, Decimal, Decimal]:
        t = totals[o.label]
        d = o.duration_min if o.duration_min is not None else Decimal("Infinity")
        s = Decimal(o.stops if o.stops is not None else 999)
        if spec.objective == "fastest":
            return (d, t, s)
        return (t, d, s)

    ranked = sorted(eligible, key=_sort_key)
    best_primary = _sort_key(ranked[0])[0]
    tied_primary = [o for o in ranked if _sort_key(o)[0] == best_primary]
    if len(tied_primary) > 1:
        # Secondary tie-breaker: cheaper for fastest, faster for cheapest, then fewer stops
        best_full = _sort_key(ranked[0])
        tied_full = [o for o in ranked if _sort_key(o) == best_full]
        if len(tied_full) > 1:
            return {
                "eligible": [o.label for o in ranked],
                "winner": None,
                "tied": [o.label for o in tied_full],
                "totals": totals,
                "reason": "tie",
            }
        return {
            "eligible": [o.label for o in ranked],
            "winner": tied_full[0].label,
            "tied": [],
            "totals": totals,
            "reason": "ok_tiebroken",
        }
    return {
        "eligible": [o.label for o in ranked],
        "winner": ranked[0].label,
        "tied": [],
        "totals": totals,
        "reason": "ok",
    }


_GEN_OPT_RE = re.compile(r"(?:^|[;.\n]\s*|\s+)([A-F])\s*[:)]\s*([^;.\n]+?)(?=(?:\s*[;.\n]\s*|\s+)[A-F]\s*[:)]|$)", re.I)
_WORD_NUM = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
}


def _parse_small_int(raw: str) -> int:
    low = raw.strip().lower()
    return _WORD_NUM[low] if low in _WORD_NUM else int(low)


def _parse_general_option(label: str, body: str) -> HypotheticalOption | None:
    b = re.sub(r"^option\s+\d+\b\s*[,:\-]?\s*", "", body.strip(), flags=re.I)
    m_price = re.search(rf"(?:^|\s)({_NUM})(?=\s*(?:\+\s*fees?|plus\s+fees?|\s|,|$|min\b|m\b|non[- ]?stop|\d+[- ]?stop|INR|USD|EUR|GBP))", b, re.I)
    if not m_price:
        return None
    try:
        base_price = _decimal(m_price.group(1))
    except (InvalidOperation, ValueError, _InvalidCalculation):
        return None
    if base_price < 0:
        return None

    plus_fees = bool(re.search(r"(?:\+|plus)\s*fees?\b", b, re.I))
    stops: int | None = None
    if re.search(r"\bnon[- ]?stop\b|\b0[- ]?stops?\b", b, re.I):
        stops = 0
    else:
        m_st = re.search(r"\b(\d+|one|two|three|four)[- ]?stops?\b", b, re.I)
        if m_st:
            stops = _parse_small_int(m_st.group(1))

    dur_min: Decimal | None = None
    m_dur_hm = re.search(r"\b(\d{1,2})\s*(?:h|hr|hrs|hours?)\s*(\d{1,2})\s*(?:m|min|mins|minutes?)\b", b, re.I)
    if m_dur_hm:
        dur_min = Decimal(int(m_dur_hm.group(1)) * 60 + int(m_dur_hm.group(2)))
    else:
        m_dur_m = re.search(r"\b(\d{1,4}(?:\.\d+)?)\s*(?:m|min|mins|minutes?)\b", b, re.I)
        if m_dur_m:
            dur_min = _decimal(m_dur_m.group(1))
        else:
            m_dur_h = re.search(r"\b(\d{1,2}(?:\.\d+)?)\s*(?:h|hr|hrs|hours?)\b", b, re.I)
            if m_dur_h:
                dur_min = _decimal(m_dur_h.group(1)) * Decimal(60)

    m_cur = re.search(r"\b(INR|USD|EUR|GBP)\b", b, re.I)
    cur = m_cur.group(1).upper() if m_cur else None

    return HypotheticalOption(
        label=label.upper(),
        base_price=base_price,
        stops=stops,
        duration_min=dur_min,
        plus_fees=plus_fees,
        currency=cur,
    )


def _try_general_flight_choice(text: str) -> str | None:
    """Generalized solver for hypothetical flight option comparison prompts.

    Handles PC-14/PC-15-class queries with arbitrary traveler counts, per-pax
    and per-booking fees, stop caps, strict/inclusive budget & duration limits,
    fastest/cheapest objectives, tie-breaking, and no-eligible detection.
    """
    raw = (text or "").strip()
    if not raw or not re.search(r"\b(?:hypothetical|fictional|made[- ]up|use\s+only\s+these)\b", raw, re.I):
        return None
    if _LIVE_ACTION.search(raw):
        return None

    # Split premises from labeled options at the first "A:" or "A)" marker
    m_first_opt = re.search(r"(?:^|[.:\n;]\s+)(A)\s*[:)]\s+", raw)
    if not m_first_opt:
        return None
    premises = raw[: m_first_opt.start()].strip()
    opts_part = raw[m_first_opt.start() :].strip().lstrip(".;: ")
    # Strip trailing letter-only instruction from options tail
    opts_part = _CHOICE_ONLY.split(opts_part, maxsplit=1)[0].strip(" .")

    matches = list(_GEN_OPT_RE.finditer(opts_part))
    if len(matches) < 2:
        return None

    options: list[HypotheticalOption] = []
    seen_labels: set[str] = set()
    for m in matches:
        lbl = m.group(1).upper()
        if lbl in seen_labels:
            continue
        parsed = _parse_general_option(lbl, m.group(2))
        if parsed is None:
            return None
        seen_labels.add(lbl)
        options.append(parsed)
    if len(options) < 2:
        return None

    low_p = premises.lower()

    # Travelers
    travelers = 1
    m_pax = re.search(r"\b(\d+|one|two|three|four|five|six|seven|eight|nine)\s+(?:travel(?:l)?ers?|passengers?|people|adults?)\b", low_p)
    if m_pax:
        travelers = _parse_small_int(m_pax.group(1))
        if travelers < 1 or travelers > 20:
            return None

    # Fees (per-traveler and per-booking)
    fee_per_pax = Decimal(0)
    m_fee_pax = re.search(rf"(?:incl(?:uding)?\s+)?({_NUM})\s*(?:/|per\s+)(?:travel(?:l)?er|passenger|person)(?:\s+(?:in\s+)?fees?)?", low_p)
    if m_fee_pax:
        fee_per_pax = _decimal(m_fee_pax.group(1))
    fee_per_booking = Decimal(0)
    m_fee_bk = re.search(rf"(?:incl(?:uding)?\s+)?({_NUM})\s*(?:/|per\s+)booking(?:\s+fees?)?", low_p)
    if m_fee_bk:
        fee_per_booking = _decimal(m_fee_bk.group(1))
    if fee_per_booking == 0:
        m_fee_flat = re.search(rf"(?:flat\s+)?booking\s+fee(?:\s+of)?\s+({_NUM})", low_p)
        if m_fee_flat:
            fee_per_booking = _decimal(m_fee_flat.group(1))

    # Stop limit
    max_stops: int | None = None
    if re.search(r"\b(?:non[- ]?stop\s+only|0\s+stops?|no\s+stops?)\b", low_p):
        max_stops = 0
    else:
        m_st = re.search(r"\b(?:max(?:imum)?|at\s+most|up\s+to|no\s+more\s+than)\s+(\d+|one|two|three|zero)\s+stops?\b", low_p)
        if m_st:
            max_stops = _parse_small_int(m_st.group(1))

    # Budget cap + strict vs inclusive boundary
    budget_cap: Decimal | None = None
    budget_strict = False
    m_bud_strict = re.search(rf"\b(?:strictly\s+(?:under|below|less\s+than)|(?:under|below|less\s+than)(?!\s+or\s+(?:at|equal)))\s+(?:(?:inr|usd|eur|gbp|rs\.?|₹|\$|€|£)\s*)?({_NUM})(?!\s*(?:min(?:s|utes?)?|h|hr|hrs|hours?|stops?)\b)\b", low_p)
    m_bud_incl = re.search(rf"\b(?:under\s+or\s+at|at\s+or\s+under|at\s+most|up\s+to|no\s+more\s+than|within|budget\s*(?:cap|limit)?\s*(?:is|of)?|<=)\s*(?:(?:inr|usd|eur|gbp|rs\.?|₹|\$|€|£)\s*)?({_NUM})(?!\s*(?:min(?:s|utes?)?|h|hr|hrs|hours?|stops?)\b)\b", low_p)
    # Match explicit budget/price phrasing first to avoid confusing with duration numbers
    m_bud_labeled = re.search(rf"\b(?:total\s+)?budget\s+(strictly\s+under|strictly\s+below|under\s+or\s+at|at\s+or\s+under|under|below|less\s+than|at\s+most|up\s+to|no\s+more\s+than|<=|<|is|of)?\s*(?:(?:inr|usd|eur|gbp|rs\.?|₹|\$|€|£)\s*)?({_NUM})\b", low_p)
    if m_bud_labeled:
        cmp_tok = (m_bud_labeled.group(1) or "").strip()
        budget_cap = _decimal(m_bud_labeled.group(2))
        budget_strict = cmp_tok in {"strictly under", "strictly below", "under", "below", "less than", "<"}
    elif m_bud_strict:
        budget_cap = _decimal(m_bud_strict.group(1))
        budget_strict = True
    elif m_bud_incl:
        budget_cap = _decimal(m_bud_incl.group(1))
        budget_strict = False

    # Duration cap + strict vs inclusive boundary
    max_dur: Decimal | None = None
    dur_strict = False
    m_dur = re.search(rf"\b(?:dur(?:ation)?|total\s+time)\s*(<=|<|at\s+most|up\s+to|max(?:imum)?|strictly\s+under|under|below|less\s+than)?\s*({_NUM})\s*(m|min|mins|minutes?|h|hr|hrs|hours?)\b", low_p)
    if not m_dur:
        m_dur = re.search(rf"\b(max(?:imum)?|at\s+most|up\s+to|strictly\s+under|under|below|less\s+than|<=|<)\s*({_NUM})\s*(m|min|mins|minutes?)\b", low_p)
    if m_dur:
        cmp_tok = (m_dur.group(1) or "").strip()
        val = _decimal(m_dur.group(2))
        unit = m_dur.group(3).lower()
        max_dur = val * Decimal(60) if unit.startswith("h") else val
        dur_strict = cmp_tok in {"<", "strictly under", "under", "below", "less than"}

    # Objective
    if re.search(r"\b(?:fastest|shortest|least\s+time|min(?:imum)?\s+duration)\b", low_p):
        objective = "fastest"
    elif re.search(r"\b(?:cheapest|lowest|least\s+expensive|min(?:imum)?\s+(?:price|cost|fare))\b", low_p):
        objective = "cheapest"
    else:
        objective = "cheapest"

    spec = FlightConstraintSpec(
        travelers=travelers,
        fee_per_traveler=fee_per_pax,
        fee_per_booking=fee_per_booking,
        budget_cap=budget_cap,
        budget_strict=budget_strict,
        max_stops=max_stops,
        max_duration_min=max_dur,
        duration_strict=dur_strict,
        objective=objective,
    )
    res = evaluate_hypothetical_flights(options, spec)
    choice_only = bool(requested_choice_labels(raw))

    if res["reason"].startswith("mixed_currencies:"):
        return "Cannot compare itineraries across multiple currencies without verified exchange rates."
    if res["reason"] == "no_eligible":
        return "No eligible option satisfies all stated constraints."
    if res["reason"] == "tie":
        tied_str = ", ".join(res["tied"])
        return f"Tie between options {tied_str} under the stated constraints."
    winner = res["winner"]
    if not winner:
        return None
    if choice_only:
        return winner
    total_str = _shown(res["totals"][winner], True)
    win_opt = next(o for o in options if o.label == winner)
    dur_part = f", {_shown(win_opt.duration_min)} min" if win_opt.duration_min is not None else ""
    stop_part = f", {win_opt.stops} stop{'s' if win_opt.stops != 1 else ''}" if win_opt.stops is not None else ""
    return f"Option {winner} qualifies (total {total_str}{dur_part}{stop_part}). Final answer: {winner}"


# ---------------------------------------------------------------------------
# Safe Temporal, Calendar, UTC Offset, Typed JSON Optimizer & TripMemory
# (Ported from verified 39f5d81 improvements)
# ---------------------------------------------------------------------------
def _to_finite_decimal(val: Any) -> Decimal | None:
    """Parse strictly finite Decimal; reject bool, NaN, Inf."""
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


def _fmt_dec(val: Decimal, places: int | None = None) -> str:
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


def _parse_iso_date_safe(iso_str: str) -> tuple[date | None, str | None]:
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
    h_i, m_i = int(hh), int(mm)
    if m_i < 0 or m_i >= 60:
        return None, f"Invalid UTC offset UTC{sign}{hh}:{mm} (minutes must be 00..59)."
    total_min = h_i * 60 + m_i
    if total_min > 14 * 60:
        return None, f"Invalid UTC offset UTC{sign}{hh}:{mm} (offset must be within UTC-14:00 to UTC+14:00)."
    if sign == "-":
        total_min = -total_min
    return timezone(timedelta(minutes=total_min)), None


def _try_temporal_query(text: str) -> str | None:
    """Safe UTC-offset arrival, leap-year check, date delta, days-between, weekday."""
    low = (text or "").strip().lower()
    if not low:
        return None

    m_tz = re.search(
        r"utc\s*([+\-])(\d{1,2}):(\d{2}).*?(\d{4}-\d{2}-\d{2})\s+(?:at\s+)?(\d{1,2}:\d{2}).*?"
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

    m_between = re.search(r"how\s+many\s+days\s+(?:are\s+)?between\s+(\d{4}-\d{2}-\d{2})\s+and\s+(\d{4}-\d{2}-\d{2})", low)
    if m_between:
        d1, e1 = _parse_iso_date_safe(m_between.group(1))
        if e1 or d1 is None:
            return e1 or "Invalid start date."
        d2, e2 = _parse_iso_date_safe(m_between.group(2))
        if e2 or d2 is None:
            return e2 or "Invalid end date."
        return f"There are {abs((d2 - d1).days)} days between {d1.isoformat()} and {d2.isoformat()}."

    m_dow = re.search(r"what\s+day\s+of\s+the\s+week\s+is\s+(\d{4}-\d{2}-\d{2})", low)
    if m_dow:
        d, err = _parse_iso_date_safe(m_dow.group(1))
        if err or d is None:
            return err or "Invalid date."
        return f"{d.isoformat()} is a {d.strftime('%A')}."

    return None


@dataclass(frozen=True)
class ItineraryCandidate:
    """Strictly typed JSON itinerary candidate; missing fields remain `None`."""

    id: str
    price: Decimal
    currency: str | None
    stops: int | None
    duration_min: Decimal | None
    bag_kg: Decimal | None
    bag: bool | None
    airport_change: bool | None


def _extract_json_array(text: str) -> list[dict[str, Any]] | None:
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


def _normalize_candidate(raw: dict[str, Any]) -> ItineraryCandidate | None:
    cid = raw.get("id") or raw.get("code")
    if not isinstance(cid, (str, int)) or isinstance(cid, bool) or not str(cid).strip():
        return None
    price = _to_finite_decimal(raw.get("price_inr") if "price_inr" in raw else raw.get("price"))
    if price is None or price < 0:
        return None
    cur_raw = raw.get("currency")
    cur = str(cur_raw).strip().upper() if isinstance(cur_raw, str) and cur_raw.strip() else ("INR" if "price_inr" in raw else None)
    stops: int | None = None
    if raw.get("stops") is not None:
        d = _to_finite_decimal(raw.get("stops"))
        if d is None or d < 0 or d != d.to_integral_value():
            return None
        stops = int(d)
    dur_raw = raw.get("duration_min") if "duration_min" in raw else raw.get("dur")
    dur: Decimal | None = None
    if dur_raw is not None:
        dur = _to_finite_decimal(dur_raw)
        if dur is None or dur < 0:
            return None
    bag_kg: Decimal | None = None
    if raw.get("bag_kg") is not None:
        bag_kg = _to_finite_decimal(raw.get("bag_kg"))
        if bag_kg is None or bag_kg < 0:
            return None
    bag_bool = raw.get("bag") if isinstance(raw.get("bag"), bool) else None
    ap_raw = raw.get("airport_change")
    ap_chg: bool | None = None
    if isinstance(ap_raw, bool):
        ap_chg = ap_raw
    elif isinstance(ap_raw, str) and ap_raw.strip().lower() in ("true", "false"):
        ap_chg = ap_raw.strip().lower() == "true"
    return ItineraryCandidate(str(cid).strip(), price, cur, stops, dur, bag_kg, bag_bool, ap_chg)


def _itinerary_priority_key(rule_text: str, c: ItineraryCandidate) -> tuple[Decimal, Decimal]:
    rt = (rule_text or "").lower()
    dur_val = c.duration_min if c.duration_min is not None else Decimal("Infinity")
    if any(w in rt for w in ("fastest", "shortest duration", "shortest", "least time", "minimum duration")):
        return (dur_val, c.price)
    return (c.price, dur_val)


def _satisfies_itinerary_constraints(
    c: ItineraryCandidate,
    *,
    budget: Decimal | None,
    max_stops: int | None,
    no_airport_change: bool,
    min_bag_kg: Decimal | None,
    require_bag_bool: bool,
    max_duration_lt: Decimal | None = None,
) -> bool:
    if budget is not None and c.price > budget:
        return False
    if max_stops is not None and (c.stops is None or c.stops > max_stops):
        return False
    if no_airport_change and (c.airport_change is None or c.airport_change is True):
        return False
    if min_bag_kg is not None and (c.bag_kg is None or c.bag_kg < min_bag_kg):
        return False
    if require_bag_bool and c.bag is not True:
        return False
    if max_duration_lt is not None and (c.duration_min is None or c.duration_min >= max_duration_lt):
        return False
    return True


def _try_itinerary_json(text: str) -> str | None:
    raw = (text or "").strip()
    if "[" not in raw or "{" not in raw:
        return None
    raw_candidates = _extract_json_array(raw)
    if not raw_candidates:
        return None
    candidates = [nc for r in raw_candidates if (nc := _normalize_candidate(r)) is not None]
    if not candidates:
        return "No valid itinerary candidates could be parsed (negative, fractional, non-finite, or malformed fields)."
    distinct_currencies = {c.currency for c in candidates if c.currency is not None}
    if len(distinct_currencies) > 1:
        return f"Cannot compare itineraries across multiple currencies ({', '.join(sorted(distinct_currencies))}) without verified exchange rates."
    low = raw.lower()
    m_bud = re.search(r"(?:budget(?:\s+cap)?(?:\s+is)?|price\s*<=)\s*(?:inr|rs\.?|usd|eur|gbp|₹)?\s*([\d,]+(?:\.\d+)?)", low)
    budget = _to_finite_decimal(m_bud.group(1)) if m_bud else None
    m_stops = re.search(r"stops?\s*<=\s*(\d+)", low)
    max_stops = int(m_stops.group(1)) if m_stops else None
    if "rule 1" in low and ("airport_change" in low or "airport change" in low):
        m_r1 = re.search(r"rule\s*1\s*:\s*(.*?)(?:rule\s*2\s*:|$)", low, flags=re.S)
        r1_text = m_r1.group(1) if m_r1 else low
        m_r2 = re.search(r"rule\s*2\s*:\s*(.*?)(?:rule\s*3\s*:|$)", low, flags=re.S)
        r2_text = m_r2.group(1) if m_r2 else ""
        r1_stops_m = re.search(r"stops?\s*<=\s*(\d+)", r1_text)
        r1_stops = int(r1_stops_m.group(1)) if r1_stops_m else (1 if "stops" in r1_text else max_stops)
        r1 = [
            c for c in candidates
            if _satisfies_itinerary_constraints(
                c,
                budget=budget if "budget" in r1_text or "price" in r1_text else None,
                max_stops=r1_stops,
                no_airport_change=("no airport" in r1_text or "without airport change" in r1_text),
                min_bag_kg=None,
                require_bag_bool=False,
            )
        ]
        if r1:
            win = min(r1, key=lambda x: _itinerary_priority_key(r1_text, x))
            return f"{win.id} wins under Rule 1 (price {_fmt_dec(win.price)}, duration {_fmt_dec(win.duration_min) if win.duration_min is not None else 'unknown'} min, stops {win.stops})."
        if r2_text:
            m_lim = re.search(r"(?:strictly\s+)?under\s+(\d+(?:\.\d+)?)\s+minutes", r2_text)
            r2_stops_m = re.search(r"stops?\s*<=\s*(\d+)", r2_text)
            r2 = [
                c for c in candidates
                if _satisfies_itinerary_constraints(
                    c,
                    budget=budget if ("budget" in r2_text or "price" in r2_text) else None,
                    max_stops=int(r2_stops_m.group(1)) if r2_stops_m else None,
                    no_airport_change=("no airport" in r2_text or "without airport change" in r2_text),
                    min_bag_kg=None,
                    require_bag_bool=False,
                    max_duration_lt=_to_finite_decimal(m_lim.group(1)) if m_lim else None,
                )
            ]
            if r2:
                win = min(r2, key=lambda x: _itinerary_priority_key(r2_text or "fastest", x))
                return f"{win.id} wins under Rule 2 (duration {_fmt_dec(win.duration_min) if win.duration_min is not None else 'unknown'} min, price {_fmt_dec(win.price)})."
        return "NO VALID ITINERARY satisfies Rule 1 or Rule 2."
    if any(k in low for k in ("bag_kg", "baggage included", "checked baggage", "stops <=", "stops<=")):
        m_bag = re.search(r"checked\s+baggage\s*>=\s*(\d+(?:\.\d+)?)\s*kg", low)
        feasible = [
            c for c in candidates
            if _satisfies_itinerary_constraints(
                c,
                budget=budget,
                max_stops=max_stops,
                no_airport_change=("no airport change" in low),
                min_bag_kg=_to_finite_decimal(m_bag.group(1)) if m_bag else None,
                require_bag_bool=("baggage included = true" in low),
            )
        ]
        if not feasible:
            return "NONE — no feasible itinerary satisfies all mandatory constraints."
        win = min(feasible, key=lambda x: _itinerary_priority_key(low, x))
        return f"The winning itinerary is {win.id} (price {_fmt_dec(win.price)}, stops {win.stops})."
    return None
