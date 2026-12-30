"""Isolated per-user session memory for conversational follow-ups and cache reuse."""

from __future__ import annotations

import re
import threading
import time
from typing import Any

from app.flight_engine.models import (
    BookingOptionsResult,
    FlightOffer,
    FlightSearchRequest,
    FlightSearchResult,
    RankingWeights,
    SortBy,
    TripType,
    time_to_minutes,
)
from app.flight_engine.ranking import filter_offers, rank_offers


def _time_window_is_subset(
    new_from: str | None,
    new_to: str | None,
    provider_hour_param: str | None,
) -> bool:
    """True if new local time window is covered by the provider's hour range."""
    if not provider_hour_param:
        return True
    parts = [int(p) for p in provider_hour_param.split(",")]
    p_dep_start, p_dep_end = parts[0] * 60, parts[1] * 60 + 59
    if new_from and time_to_minutes(new_from) < p_dep_start:
        return False
    if new_to and time_to_minutes(new_to) > p_dep_end:
        return False
    if not new_from and p_dep_start > 0:
        return False
    if not new_to and p_dep_end < 23 * 60 + 59:
        return False
    return True


def _arr_window_is_subset(
    new_from: str | None,
    new_to: str | None,
    provider_hour_param: str | None,
) -> bool:
    if not provider_hour_param:
        return True
    parts = [int(p) for p in provider_hour_param.split(",")]
    if len(parts) < 4:
        return True
    p_arr_start, p_arr_end = parts[2] * 60, parts[3] * 60 + 59
    if new_from and time_to_minutes(new_from) < p_arr_start:
        return False
    if new_to and time_to_minutes(new_to) > p_arr_end:
        return False
    if not new_from and p_arr_start > 0:
        return False
    if not new_to and p_arr_end < 23 * 60 + 59:
        return False
    return True


def can_reuse_cached_result(
    previous: FlightSearchResult | None,
    new_request: FlightSearchRequest,
) -> bool:
    """Return True only when *previous*'s unfiltered pool strictly covers *new_request*."""
    if previous is None or previous.is_return_leg:
        return False

    old = previous.request
    # Core itinerary parameters that ALWAYS require a new provider search if changed:
    if (
        old.origin.strip().lower() != new_request.origin.strip().lower()
        or old.destination.strip().lower() != new_request.destination.strip().lower()
        or old.departure_date != new_request.departure_date
        or old.return_date != new_request.return_date
        or old.trip_type != new_request.trip_type
        or old.adults != new_request.adults
        or old.children != new_request.children
        or old.infants_in_seat != new_request.infants_in_seat
        or old.infants_on_lap != new_request.infants_on_lap
        or old.cabin_class != new_request.cabin_class
        or old.currency != new_request.currency
        or old.gl != new_request.gl
        or old.hl != new_request.hl
        or (not old.deep_search and new_request.deep_search)
    ):
        return False

    sent = previous.provider_constraints_sent or {}

    # Stops: reusable only if new max_stops is at least as strict as what provider returned.
    sent_stops = sent.get("max_stops")
    if sent_stops is not None:
        if new_request.max_stops is None or new_request.max_stops > sent_stops:
            return False

    # Budget: reusable only if new max_budget is <= what provider capped at.
    sent_budget = sent.get("max_budget")
    if sent_budget is not None:
        if new_request.max_budget is None or new_request.max_budget > sent_budget:
            return False

    # Outbound time window:
    sent_out_times = sent.get("outbound_times")
    if not _time_window_is_subset(
        new_request.departure_time_from, new_request.departure_time_to, sent_out_times
    ):
        return False
    if not _arr_window_is_subset(
        new_request.arrival_time_from, new_request.arrival_time_to, sent_out_times
    ):
        return False

    # A provider may have restricted the return options on the original
    # round-trip search; loosening those limits needs a fresh provider pool.
    sent_return_times = sent.get("return_times")
    if not _time_window_is_subset(
        new_request.return_departure_time_from, new_request.return_departure_time_to, sent_return_times
    ) or not _arr_window_is_subset(
        new_request.return_arrival_time_from, new_request.return_arrival_time_to, sent_return_times
    ):
        return False

    # Airline filters:
    sent_inc = sent.get("include_airlines")
    if sent_inc:
        allowed = {c.upper() for c in sent_inc}
        new_pref = {a.upper() for a in new_request.preferred_airlines}
        if not new_pref or not new_pref.issubset(allowed):
            return False

    sent_exc = sent.get("exclude_airlines")
    if sent_exc:
        blocked_old = {c.upper() for c in sent_exc}
        blocked_new = {a.upper() for a in new_request.excluded_airlines}
        if not blocked_old.issubset(blocked_new):
            return False

    return True


def rerank_result_locally(
    previous: FlightSearchResult,
    new_request: FlightSearchRequest,
) -> FlightSearchResult:
    """Apply updated filters/ranking locally without calling the provider API."""
    filtered, empty_reason = filter_offers(
        previous.unfiltered_offers,
        new_request,
        is_return_leg=previous.is_return_leg,
    )
    ranked, cheapest, fastest, best = rank_offers(
        filtered,
        sort_by=new_request.sort_by,
        weights=new_request.ranking_weights,
    )
    return previous.model_copy(
        update={
            "request": new_request,
            "offers": ranked,
            "cheapest": cheapest,
            "fastest": fastest,
            "best_overall": best,
            "empty_reason": empty_reason,
            "cache_hit": True,
            "coalesced": False,
            "latency_ms": 0.0,
        }
    )


class UserFlightSession:
    """Isolated per-user conversational flight state (ready for Gemini, Ollama, or Twilio)."""

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self.partial_criteria: dict[str, Any] = {}
        self.current_request: FlightSearchRequest | None = None
        self.pending_clarification: dict[str, Any] | None = None
        self.last_search_result: FlightSearchResult | None = None
        self.selected_outbound: FlightOffer | None = None
        self.selected_offer: FlightOffer | None = None
        self.last_booking_options: BookingOptionsResult | None = None
        self.history: list[dict[str, Any]] = []
        self.updated_at: float = time.monotonic()

    def touch(self) -> None:
        self.updated_at = time.monotonic()

    def update_criteria(self, **updates: Any) -> dict[str, Any]:
        """Merge only explicitly provided updates, retaining unchanged preferences."""
        candidate = dict(self.partial_criteria)
        clear_fields = updates.pop("clear_fields", None) or []
        for field in clear_fields:
            if isinstance(field, str):
                candidate.pop(field.strip(), None)
        # A new budget amount defaults to inclusive unless the explicit update
        # includes strictness. Removing the amount also removes its boundary.
        if "max_budget" in clear_fields or ("max_budget" in updates and "max_budget_exclusive" not in updates):
            candidate.pop("max_budget_exclusive", None)
        for key, value in updates.items():
            if key == "ranking_weights" and isinstance(value, dict):
                candidate[key] = RankingWeights(**value)
            else:
                candidate[key] = value
        # If switching to one_way or clearing trip_type, drop stale return_date so validation doesn't re-infer ROUND_TRIP.
        if updates.get("trip_type") in (TripType.ONE_WAY, "one_way") or "trip_type" in clear_fields:
            candidate.pop("return_date", None)
        # If return_date is removed, revert trip_type to one_way when it was implicitly round_trip.
        if "return_date" in updates and updates["return_date"] is None:
            if updates.get("trip_type") is None and candidate.get("trip_type") == TripType.ROUND_TRIP:
                candidate["trip_type"] = TripType.ONE_WAY
        if all(candidate.get(field) for field in ("origin", "destination", "departure_date")):
            FlightSearchRequest(**candidate)
        self.partial_criteria = candidate
        self.touch()
        self.history.append(
            {"type": "update", "fields": list(updates.keys()), "cleared": list(clear_fields)}
        )
        return dict(self.partial_criteria)

    def missing_required_fields(self) -> list[str]:
        required = ("origin", "destination", "departure_date")
        return [f for f in required if not self.partial_criteria.get(f)]

    def build_request(self) -> FlightSearchRequest:
        """Build a validated FlightSearchRequest from retained criteria."""
        return FlightSearchRequest(**self.partial_criteria)

    def select_offer(self, index_or_id: int | str) -> FlightOffer:
        """Select a flight offer by 1-based rank index or offer_id."""
        self.touch()
        if not self.last_search_result or not self.last_search_result.offers:
            raise ValueError("No flight search results are available in this session.")
        offers = self.last_search_result.offers
        if isinstance(index_or_id, int):
            if not (1 <= index_or_id <= len(offers)):
                raise ValueError(
                    f"Selection {index_or_id} is out of range (1..{len(offers)})."
                )
            chosen = offers[index_or_id - 1]
        else:
            key = index_or_id.strip().lower()
            if key == "cheapest" and self.last_search_result.cheapest:
                chosen = self.last_search_result.cheapest
            elif key == "fastest" and self.last_search_result.fastest:
                chosen = self.last_search_result.fastest
            elif key in ("best", "best_overall") and self.last_search_result.best_overall:
                chosen = self.last_search_result.best_overall
            else:
                target_raw = index_or_id.strip()
                target_compact = "".join(target_raw.lower().split())
                matches = [o for o in offers if o.offer_id == target_raw]
                if not matches:
                    # Match exact compact flight number first (e.g. "6E 1304" == "6E1304")
                    matches = [
                        o
                        for o in offers
                        if any("".join(fn.lower().split()) == target_compact for fn in o.flight_numbers)
                    ]
                if not matches:
                    # Match bounded flight numbers inside descriptive input like "IndiGo 6E 1304"
                    matches = [
                        o
                        for o in offers
                        if any(
                            re.search(rf"(?<![a-z0-9]){re.escape(fn.lower().strip())}(?![a-z0-9])", target_raw.lower())
                            or re.search(rf"(?<![a-z0-9]){re.escape(''.join(fn.lower().split()))}(?![a-z0-9])", target_compact)
                            for fn in o.flight_numbers
                        )
                    ]
                if not matches:
                    # Match unique airline name when unambiguous
                    airline_matches = [
                        o
                        for o in offers
                        if o.airline and (o.airline.lower() in target_raw.lower() or target_raw.lower() in o.airline.lower())
                    ]
                    if len(airline_matches) == 1:
                        matches = airline_matches
                if not matches:
                    raise ValueError(f"Offer '{index_or_id}' not found in current session results.")
                chosen = matches[0]
        self.selected_offer = chosen
        return chosen

    def reset(self) -> None:
        self.partial_criteria.clear()
        self.current_request = None
        self.pending_clarification = None
        self.last_search_result = None
        self.selected_outbound = None
        self.selected_offer = None
        self.last_booking_options = None
        self.history.clear()
        self.touch()

    def snapshot(self) -> dict[str, Any]:
        """Return a safe serializable snapshot of the session state."""
        return {
            "session_id": self.session_id,
            "criteria": {
                k: (v.isoformat() if hasattr(v, "isoformat") else (v.value if hasattr(v, "value") else v))
                for k, v in self.partial_criteria.items()
            },
            "missing_fields": self.missing_required_fields(),
            "pending_clarification": self.pending_clarification,
            "offer_count": len(self.last_search_result.offers) if self.last_search_result else 0,
            "selected_offer_id": self.selected_offer.offer_id if self.selected_offer else None,
            "has_booking_options": self.last_booking_options is not None,
        }


class SessionStore:
    """Thread-safe multi-user session registry with TTL eviction and strict isolation."""

    def __init__(self, ttl_seconds: float = 3600.0, max_sessions: int = 1000) -> None:
        self._ttl = max(60.0, float(ttl_seconds))
        self._max_sessions = max(1, int(max_sessions))
        self._sessions: dict[str, UserFlightSession] = {}
        self._lock = threading.Lock()

    def _evict_locked(self) -> None:
        now = time.monotonic()
        expired = [sid for sid, s in self._sessions.items() if (now - s.updated_at) >= self._ttl]
        for sid in expired:
            del self._sessions[sid]
        if len(self._sessions) > self._max_sessions:
            oldest = sorted(self._sessions.items(), key=lambda kv: kv[1].updated_at)
            for sid, _ in oldest[: len(self._sessions) - self._max_sessions]:
                del self._sessions[sid]

    def get_or_create(self, session_id: str) -> UserFlightSession:
        sid = (session_id or "").strip()
        if not sid:
            raise ValueError("session_id must be a non-empty string.")
        with self._lock:
            self._evict_locked()
            session = self._sessions.get(sid)
            if session is None:
                session = UserFlightSession(sid)
                self._sessions[sid] = session
            else:
                session.touch()
            return session

    def delete(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def count(self) -> int:
        with self._lock:
            self._evict_locked()
            return len(self._sessions)
