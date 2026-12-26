"""Session-scoped in-memory board synchronizing real SerpApi flight results for dashboard & voice.

Key Guarantees:
- Zero demo/seeded flights, zero fabricated prices, seat counts, PNRs, or booking URLs.
- Strict session isolation: each browser tab uses a fresh ephemeral `session_id` on load/refresh,
  so browser refresh or new tabs NEVER inherit stale search results from previous sessions.
- Monotonic `generation` + `request_id` checks prevent late async responses from restoring cleared data.
- Voice search results stay on an isolated voice channel (`__voice__`), never overwriting a dashboard
  session unless explicitly requested by an authorized session.
- Zero SerpApi credits consumed on reads, sorting, direct-only filtering, or reset.
- Never stores caller phone numbers or passenger names.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Literal

from app.flight_engine.models import FlightOffer, FlightSearchResult, SortBy
from app.flight_engine.ranking import rank_offers
from app.flight_engine.security import is_safe_http_url

EMPTY_FLIGHTS_MESSAGE = (
    "No flights searched yet. Search a route to retrieve live flight results."
)

BOOKING_HANDOFF_DISCLAIMER = (
    "Booking links are verified partner handoff links, NOT confirmed airline reservations or PNRs. "
    "No ticket is purchased automatically."
)

VOICE_CHANNEL_KEY = "__voice__"
DEFAULT_SESSION_KEY = "__default__"


def serialize_live_offer(offer: FlightOffer) -> dict[str, Any]:
    """Serialize strictly real provider-returned fields (no seats_left, no raw tokens)."""
    first_seg = offer.segments[0] if offer.segments else None
    logo = first_seg.airline_logo if first_seg else None
    safe_logo = logo.strip() if isinstance(logo, str) and is_safe_http_url(logo) else None

    return {
        "offer_id": offer.offer_id,
        "airline": offer.airline,
        "airlines": list(offer.airlines),
        "airline_logo": safe_logo,
        "flight_numbers": list(offer.flight_numbers),
        "origin_airport": offer.origin_airport,
        "destination_airport": offer.destination_airport,
        "departure_time": offer.departure_time,
        "departure_timezone": offer.departure_timezone,
        "arrival_time": offer.arrival_time,
        "arrival_timezone": offer.arrival_timezone,
        "total_duration_minutes": offer.total_duration_minutes,
        "stops": offer.stops,
        "layovers": [
            {
                "airport": lv.airport,
                "airport_name": lv.airport_name,
                "duration_minutes": lv.duration_minutes,
                "overnight": lv.overnight,
            }
            for lv in offer.layovers
        ],
        "price": offer.price,
        "currency": offer.currency,
        "price_basis": offer.price_basis.value,
        "passenger_count": offer.passenger_count,
        "cabin_class": offer.cabin_class,
        "trip_type": offer.trip_type,
        "baggage_info": list(offer.baggage_info),
        "source_bucket": offer.source_bucket,
        "is_best_flight": offer.is_best_flight,
        "has_booking_token": bool(offer.booking_token),
        "has_departure_token": bool(offer.departure_token),
        "rank_position": offer.rank_position,
        "recommendation_reason": offer.recommendation_reason,
    }


@dataclass
class _SessionFlightState:
    result: FlightSearchResult | None = None
    outbound_result: FlightSearchResult | None = None
    selected_outbound: FlightOffer | None = None
    selected_return: FlightOffer | None = None
    channel: Literal["dashboard", "voice"] | None = None
    published_monotonic: float | None = None
    request_id: str | None = None
    generation: int = 0
    version: int = 0
    last_touched: float = 0.0


class LiveFlightBoard:
    """Thread-safe, bounded LRU, session-isolated store for real SerpApi search results."""

    def __init__(self, *, max_sessions: int = 64) -> None:
        self._lock = threading.Lock()
        self._max_sessions = max(4, int(max_sessions))
        self._sessions: OrderedDict[str, _SessionFlightState] = OrderedDict()

    @staticmethod
    def _norm_key(session_id: str | None, channel: str | None = None) -> str:
        sid = (session_id or "").strip()[:120]
        if sid:
            return sid
        if channel == "voice":
            return VOICE_CHANNEL_KEY
        return DEFAULT_SESSION_KEY

    def _get_or_create_locked(self, key: str) -> _SessionFlightState:
        st = self._sessions.get(key)
        if st is None:
            st = _SessionFlightState(last_touched=time.monotonic())
            self._sessions[key] = st
            while len(self._sessions) > self._max_sessions:
                oldest_key, _ = next(iter(self._sessions.items()))
                if oldest_key == VOICE_CHANNEL_KEY and len(self._sessions) > 1:
                    self._sessions.move_to_end(VOICE_CHANNEL_KEY)
                    continue
                self._sessions.popitem(last=False)
        else:
            st.last_touched = time.monotonic()
            self._sessions.move_to_end(key)
        return st

    def current_generation(self, session_id: str | None = None) -> int:
        key = self._norm_key(session_id)
        with self._lock:
            st = self._sessions.get(key)
            return st.generation if st else 0

    def publish(
        self,
        result: FlightSearchResult,
        *,
        channel: Literal["dashboard", "voice"] = "dashboard",
        session_id: str | None = None,
        request_id: str | None = None,
        expected_generation: int | None = None,
        is_return_leg: bool | None = None,
        selected_outbound: FlightOffer | None = None,
    ) -> tuple[bool, int]:
        """Publish a live result if not invalidated by a Reset/newer generation.

        Returns `(accepted, version)`. Late async responses from before a Reset are dropped.
        """
        key = self._norm_key(session_id, channel=channel)
        with self._lock:
            st = self._get_or_create_locked(key)
            if expected_generation is not None and st.generation != expected_generation:
                return False, st.version

            ret_flag = bool(result.is_return_leg) if is_return_leg is None else bool(is_return_leg)
            st.result = result
            st.channel = channel
            st.published_monotonic = time.monotonic()
            st.request_id = request_id
            if not ret_flag:
                st.outbound_result = result
                st.selected_outbound = None
                st.selected_return = None
            elif selected_outbound is not None:
                st.selected_outbound = selected_outbound
                st.selected_return = None
            st.version += 1
            return True, st.version

    def select_return_offer(
        self,
        offer_id: str,
        *,
        session_id: str | None = None,
    ) -> FlightOffer | None:
        key = self._norm_key(session_id)
        with self._lock:
            st = self._sessions.get(key)
            if st is None or st.result is None:
                return None
            for pool in (st.result.offers, st.result.unfiltered_offers):
                for offer in pool:
                    if offer.offer_id == offer_id:
                        st.selected_return = offer
                        st.version += 1
                        return offer
            return None

    def clear(self, *, session_id: str | None = None) -> int:
        """Reset ONLY the target dashboard session & bump generation to discard late responses.

        Never touches global SerpApi caches, bookings, SMS logs, analytics, or active voice sessions.
        """
        key = self._norm_key(session_id)
        with self._lock:
            st = self._get_or_create_locked(key)
            st.result = None
            st.outbound_result = None
            st.selected_outbound = None
            st.selected_return = None
            st.channel = None
            st.published_monotonic = None
            st.request_id = None
            st.generation += 1
            st.version += 1
            return st.version

    def find_offer(
        self,
        offer_id: str,
        *,
        session_id: str | None = None,
    ) -> tuple[FlightOffer | None, FlightSearchResult | None, FlightOffer | None]:
        """Locate an offer in a session's active (or outbound) live results."""
        target = (offer_id or "").strip()
        if not target:
            return None, None, None
        key = self._norm_key(session_id)
        with self._lock:
            st = self._sessions.get(key)
            if st is None:
                return None, None, None
            res = st.result
            out_res = st.outbound_result
            sel_out = st.selected_outbound

        for cand_res in (res, out_res):
            if cand_res is None:
                continue
            for pool in (cand_res.offers, cand_res.unfiltered_offers):
                for offer in pool:
                    if offer.offer_id == target:
                        return offer, cand_res, sel_out
        return None, res, sel_out

    def _serialize_state(
        self,
        st: _SessionFlightState | None,
        *,
        sort_by: SortBy | None = None,
        direct_only: bool = False,
    ) -> dict[str, Any]:
        if st is None or st.result is None:
            return {
                "status": "empty",
                "message": EMPTY_FLIGHTS_MESSAGE,
                "version": st.version if st else 0,
                "generation": st.generation if st else 0,
                "request_id": None,
                "count": 0,
                "total_provider_offers": 0,
                "flights": [],
                "data_source": "Google Flights via SerpApi",
                "search_channel": None,
                "cached": False,
                "coalesced": False,
                "cache_age_seconds": None,
                "fetched_at": None,
                "is_return_leg": False,
                "selected_outbound": None,
                "selected_return": None,
                "query": None,
                "google_flights_url": None,
                "empty_reason": None,
                "warnings": [],
                "booking_note": BOOKING_HANDOFF_DISCLAIMER,
            }

        res = st.result
        base_pool = list(res.offers) if res.offers else list(res.unfiltered_offers)
        if direct_only:
            base_pool = [o for o in base_pool if o.stops == 0]

        effective_sort = sort_by or res.request.sort_by
        ranked_pool, cheapest, fastest, best = rank_offers(
            base_pool,
            sort_by=effective_sort,
            weights=res.request.ranking_weights,
        )
        age_s = round(max(0.0, time.monotonic() - st.published_monotonic), 1) if st.published_monotonic is not None else None
        req = res.request
        safe_gf_url = (
            res.google_flights_url
            if res.google_flights_url and is_safe_http_url(res.google_flights_url)
            else None
        )
        return {
            "status": "ok" if ranked_pool else "no_results",
            "message": None if ranked_pool else (res.empty_reason or "No matching flights returned by Google Flights."),
            "version": st.version,
            "generation": st.generation,
            "request_id": st.request_id,
            "count": len(ranked_pool),
            "total_provider_offers": res.total_provider_offers,
            "flights": [serialize_live_offer(o) for o in ranked_pool],
            "cheapest_offer_id": cheapest.offer_id if cheapest else None,
            "fastest_offer_id": fastest.offer_id if fastest else None,
            "best_offer_id": best.offer_id if best else None,
            "data_source": "Google Flights via SerpApi",
            "search_channel": st.channel,
            "cached": bool(res.cache_hit),
            "coalesced": bool(res.coalesced),
            "cache_age_seconds": age_s,
            "latency_ms": round(res.latency_ms, 2),
            "fetched_at": res.fetched_at.isoformat(),
            "is_return_leg": bool(res.is_return_leg),
            "selected_outbound": serialize_live_offer(st.selected_outbound) if st.selected_outbound else None,
            "selected_return": serialize_live_offer(st.selected_return) if st.selected_return else None,
            "query": {
                "origin": req.origin,
                "origin_codes": list(res.resolved_origin.codes),
                "destination": req.destination,
                "destination_codes": list(res.resolved_destination.codes),
                "departure_date": req.departure_date.isoformat(),
                "return_date": req.return_date.isoformat() if req.return_date else None,
                "trip_type": req.trip_type.value if req.trip_type else "one_way",
                "adults": req.adults,
                "cabin_class": req.cabin_class.value,
                "max_stops": req.max_stops,
                "currency": req.currency,
                "sort_by": effective_sort.value,
                "direct_only": bool(direct_only),
            },
            "google_flights_url": safe_gf_url,
            "empty_reason": res.empty_reason,
            "warnings": list(res.warnings),
            "booking_note": BOOKING_HANDOFF_DISCLAIMER,
        }

    def get_snapshot(
        self,
        *,
        session_id: str | None = None,
        sort_by: SortBy | None = None,
        direct_only: bool = False,
        include_voice: bool = False,
        voice_since_version: int = 0,
    ) -> dict[str, Any]:
        """Return session-isolated snapshot. Only returns voice results when explicitly requested."""
        key = self._norm_key(session_id)
        with self._lock:
            st = self._sessions.get(key)
            voice_st = self._sessions.get(VOICE_CHANNEL_KEY) if include_voice else None
            use_state = st
            if (
                include_voice
                and voice_st is not None
                and voice_st.result is not None
                and voice_st.version > voice_since_version
                and (st is None or st.result is None or (voice_st.published_monotonic or 0) > (st.published_monotonic or 0))
            ):
                use_state = voice_st
            snap = self._serialize_state(use_state, sort_by=sort_by, direct_only=direct_only)
            if include_voice and voice_st is not None:
                snap["voice_version"] = voice_st.version
            return snap
