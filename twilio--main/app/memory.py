"""Structured, Transactional Session Memory (Phase 5).

Separates CONFIRMED facts from UNCERTAIN/INFERRED facts, enforces atomic
copy-validate-commit transitions, guards against negation and informational
questions, detects conflicting preferences, and guarantees strict isolation
between concurrent sessions via `SessionMemoryStore`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any


_INFO_Q_RE = re.compile(
    r"^\s*(?:what\s+(?:is|are|does|do)|explain|define|describe|tell\s+me\s+about|"
    r"difference\s+between|how\s+does|why\s+(?:do|does|is|are))\b",
    re.I,
)
_NEGATED_RE = re.compile(
    r"\b(?:don'?t|do\s+not|never|avoid|skip|not\s+want)\b",
    re.I,
)
_HYPOTHETICAL_RE = re.compile(
    r"\b(?:hypothetically|fictional|what\s+if|not\s+this\s+trip|don'?t\s+confirm|do\s+not\s+confirm)\b",
    re.I,
)
_CABINS = ("premium economy", "business", "first", "economy")


def _parse_decimal(raw: str | int | float | Decimal | None) -> Decimal | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        d = Decimal(str(raw).replace(",", "").strip())
        return d if d.is_finite() else None
    except (InvalidOperation, ValueError):
        return None


def _parse_iso_date(raw: str | None) -> str | None:
    if not raw:
        return None
    try:
        return date.fromisoformat(raw.strip()).isoformat()
    except ValueError:
        return None


@dataclass(frozen=True)
class MemoryUpdateResult:
    """Result of an atomic session-memory transition."""

    committed: bool
    changed_fields: tuple[str, ...] = field(default_factory=tuple)
    conflicts: tuple[str, ...] = field(default_factory=tuple)
    rejected_reason: str | None = None


@dataclass
class StructuredTripMemory:
    """Per-session structured state separating confirmed vs uncertain facts."""

    origin: str | None = None
    destination: str | None = None
    departure_date: str | None = None
    return_date: str | None = None
    adults: int | None = None
    cabin_class: str | None = None
    max_stops: int | None = None
    max_budget: Decimal | None = None
    currency: str | None = None
    baggage_required: bool | None = None
    uncertain: dict[str, Any] = field(default_factory=dict)
    revision: int = 0

    def reset(self) -> None:
        self.origin = None
        self.destination = None
        self.departure_date = None
        self.return_date = None
        self.adults = None
        self.cabin_class = None
        self.max_stops = None
        self.max_budget = None
        self.currency = None
        self.baggage_required = None
        self.uncertain.clear()
        self.revision += 1

    def missing_mandatory(self) -> tuple[str, ...]:
        missing = []
        if not self.origin:
            missing.append("origin")
        if not self.destination:
            missing.append("destination")
        if not self.departure_date:
            missing.append("departure_date")
        return tuple(missing)

    def set_uncertain(self, key: str, value: Any) -> None:
        """Record an inferred/tentative value without overwriting confirmed state."""
        self.uncertain[key] = value

    def apply_structured_update(self, updates: dict[str, Any], *, confirmed: bool = True) -> MemoryUpdateResult:
        """Atomically validate and commit a structured preference patch."""
        if not isinstance(updates, dict) or not updates:
            return MemoryUpdateResult(committed=False, rejected_reason="empty_update")

        if not confirmed:
            for k, v in updates.items():
                self.uncertain[k] = v
            return MemoryUpdateResult(committed=True, changed_fields=tuple(sorted(updates.keys())))

        staged = replace(self, uncertain=dict(self.uncertain))
        changed: list[str] = []
        conflicts: list[str] = []

        if "origin" in updates and updates["origin"] is not None:
            val = str(updates["origin"]).strip()
            if not val:
                return MemoryUpdateResult(committed=False, rejected_reason="invalid_origin")
            staged.origin = val
            staged.uncertain.pop("origin", None)
            changed.append("origin")

        if "destination" in updates and updates["destination"] is not None:
            val = str(updates["destination"]).strip()
            if not val:
                return MemoryUpdateResult(committed=False, rejected_reason="invalid_destination")
            staged.destination = val
            staged.uncertain.pop("destination", None)
            changed.append("destination")

        if "departure_date" in updates:
            raw_d = updates["departure_date"]
            if raw_d is None:
                staged.departure_date = None
                changed.append("departure_date")
            else:
                parsed = _parse_iso_date(str(raw_d))
                if parsed is None:
                    return MemoryUpdateResult(committed=False, rejected_reason=f"invalid_departure_date:{raw_d}")
                staged.departure_date = parsed
                staged.uncertain.pop("departure_date", None)
                changed.append("departure_date")

        if "return_date" in updates:
            raw_r = updates["return_date"]
            if raw_r is None:
                staged.return_date = None
                changed.append("return_date")
            else:
                parsed = _parse_iso_date(str(raw_r))
                if parsed is None:
                    return MemoryUpdateResult(committed=False, rejected_reason=f"invalid_return_date:{raw_r}")
                staged.return_date = parsed
                staged.uncertain.pop("return_date", None)
                changed.append("return_date")

        if staged.departure_date and staged.return_date and staged.return_date < staged.departure_date:
            return MemoryUpdateResult(
                committed=False,
                conflicts=("return_date_before_departure_date",),
                rejected_reason="return_date_before_departure_date",
            )

        if staged.origin and staged.destination and staged.origin.strip().lower() == staged.destination.strip().lower():
            return MemoryUpdateResult(
                committed=False,
                conflicts=("origin_equals_destination",),
                rejected_reason="origin_equals_destination",
            )

        if "adults" in updates and updates["adults"] is not None:
            d = _parse_decimal(updates["adults"])
            if d is None or d < 1 or d != d.to_integral_value() or d > 9:
                return MemoryUpdateResult(committed=False, rejected_reason=f"invalid_adults:{updates['adults']}")
            staged.adults = int(d)
            changed.append("adults")

        if "cabin_class" in updates and updates["cabin_class"] is not None:
            cab = str(updates["cabin_class"]).strip().lower()
            if cab not in _CABINS:
                return MemoryUpdateResult(committed=False, rejected_reason=f"invalid_cabin:{cab}")
            staged.cabin_class = cab
            changed.append("cabin_class")

        if "max_stops" in updates:
            ms = updates["max_stops"]
            if ms is None:
                staged.max_stops = None
                changed.append("max_stops")
            else:
                d = _parse_decimal(ms)
                if d is None or d < 0 or d != d.to_integral_value():
                    return MemoryUpdateResult(committed=False, rejected_reason=f"invalid_max_stops:{ms}")
                if staged.max_stops is not None and int(d) != staged.max_stops:
                    conflicts.append(f"max_stops_updated:{staged.max_stops}->{int(d)}")
                staged.max_stops = int(d)
                changed.append("max_stops")

        if "max_budget" in updates:
            mb = updates["max_budget"]
            if mb is None:
                staged.max_budget = None
                changed.append("max_budget")
            else:
                d = _parse_decimal(mb)
                if d is None or d < 0:
                    return MemoryUpdateResult(committed=False, rejected_reason=f"invalid_budget:{mb}")
                staged.max_budget = d
                changed.append("max_budget")

        if "currency" in updates and updates["currency"] is not None:
            cur = str(updates["currency"]).strip().upper()
            if not re.fullmatch(r"[A-Z]{3}", cur):
                return MemoryUpdateResult(committed=False, rejected_reason=f"invalid_currency:{cur}")
            staged.currency = cur
            changed.append("currency")

        if "baggage_required" in updates:
            br = updates["baggage_required"]
            if br is None or isinstance(br, bool):
                staged.baggage_required = br
                changed.append("baggage_required")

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
        self.uncertain = staged.uncertain
        if changed:
            self.revision += 1
        return MemoryUpdateResult(
            committed=bool(changed),
            changed_fields=tuple(changed),
            conflicts=tuple(conflicts),
        )

    def should_ignore_text_mutation(self, text: str) -> str | None:
        """Return reason if a user utterance must NOT mutate confirmed trip state."""
        raw = (text or "").strip()
        if not raw:
            return "empty"
        if _HYPOTHETICAL_RE.search(raw):
            return "hypothetical"
        if _INFO_Q_RE.search(raw) and not re.search(r"\b(?:change|switch|set|update|make\s+it|book)\b", raw, re.I):
            return "informational_question"
        if _NEGATED_RE.search(raw) and not re.search(r"\b(?:instead|actually|change\s+to|switch\s+to|set\s+to)\b", raw, re.I):
            return "negated_statement"
        return None

    def format_prompt_summary(self) -> str:
        """Concise prompt-ready summary separating confirmed vs uncertain facts."""
        conf = []
        if self.origin:
            conf.append(f"origin={self.origin}")
        if self.destination:
            conf.append(f"destination={self.destination}")
        if self.departure_date:
            conf.append(f"departure={self.departure_date}")
        if self.return_date:
            conf.append(f"return={self.return_date}")
        if self.adults is not None:
            conf.append(f"adults={self.adults}")
        if self.cabin_class:
            conf.append(f"cabin={self.cabin_class}")
        if self.max_stops is not None:
            conf.append(f"max_stops={self.max_stops}")
        if self.max_budget is not None:
            cur = self.currency or "unspecified_currency"
            conf.append(f"max_budget={self.max_budget} {cur}")
        if self.baggage_required is True:
            conf.append("checked_bag=required")

        parts = []
        if conf:
            parts.append("Confirmed trip state: " + ", ".join(conf) + ".")
        if self.uncertain:
            unc = ", ".join(f"{k}={v}" for k, v in sorted(self.uncertain.items()))
            parts.append("Unconfirmed/tentative (ask before treating as final): " + unc + ".")
        return " ".join(parts)


class SessionMemoryStore:
    """Strictly isolated per-session memory registry."""

    def __init__(self) -> None:
        self._sessions: dict[str, StructuredTripMemory] = {}

    def get(self, session_id: str) -> StructuredTripMemory:
        if session_id not in self._sessions:
            self._sessions[session_id] = StructuredTripMemory()
        return self._sessions[session_id]

    def reset(self, session_id: str) -> None:
        if session_id in self._sessions:
            self._sessions[session_id].reset()

    def delete(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)
