"""High-level GlobalFlightSearchEngine orchestrating resolution, search, ranking, booking, and sessions."""

from __future__ import annotations

from typing import Any

from app.flight_engine.airports import AirportIndex, get_airport_index
from app.flight_engine.booking import parse_booking_options_response
from app.flight_engine.client import (
    SerpApiFlightClient,
    build_booking_options_params,
    build_search_params,
)
from app.flight_engine.exceptions import (
    AirportResolutionError,
    AmbiguousLocationError,
    BookingTokenError,
    ValidationError,
)
from app.flight_engine.models import (
    AirportResolutionResult,
    ApiUsageMetrics,
    BookingOptionsResult,
    FlightOffer,
    FlightSearchRequest,
    FlightSearchResult,
    TripType,
)
from app.flight_engine.ranking import (
    filter_offers,
    normalize_price_insights,
    parse_and_dedupe_offers,
    rank_offers,
)
from app.flight_engine.security import is_safe_http_url
from app.flight_engine.session import (
    SessionStore,
    UserFlightSession,
    can_reuse_cached_result,
    rerank_result_locally,
)


class GlobalFlightSearchEngine:
    """Worldwide flight discovery engine backed by SerpApi Google Flights."""

    def __init__(
        self,
        *,
        client: SerpApiFlightClient | None = None,
        airport_index: AirportIndex | None = None,
        session_store: SessionStore | None = None,
    ) -> None:
        self.client = client or SerpApiFlightClient()
        self.airports = airport_index or get_airport_index()
        self.sessions = session_store or SessionStore()

    def _resolve_endpoint(self, query: str, label: str) -> AirportResolutionResult:
        res = self.airports.resolve(query)
        if res.status == "ambiguous":
            raise AmbiguousLocationError(
                res.clarification_question
                or f"{label.capitalize()} '{query}' is ambiguous. Please specify a city or airport.",
                query=query,
                candidates=res.candidates,
                clarification_question=res.clarification_question,
            )
        if res.status == "not_found":
            msg = res.clarification_question or f"Could not resolve {label} '{query}' to a valid airport code."
            raise AirportResolutionError(
                msg,
                details={"field": label, "query": query, "suggestions": res.candidates},
            )
        return res

    def _resolve_route(
        self, request: FlightSearchRequest
    ) -> tuple[AirportResolutionResult, AirportResolutionResult]:
        origin_res = self._resolve_endpoint(request.origin, "origin")
        dest_res = self._resolve_endpoint(request.destination, "destination")
        if origin_res.codes and set(origin_res.codes) == set(dest_res.codes):
            joined = "/".join(origin_res.codes)
            raise ValidationError(
                f"Origin and destination resolve to the same city or airport ({joined})."
            )
        return origin_res, dest_res

    def _build_search_result(
        self,
        *,
        request: FlightSearchRequest,
        origin_res: AirportResolutionResult,
        dest_res: AirportResolutionResult,
        payload: dict[str, Any],
        cache_key: str,
        cache_hit: bool,
        coalesced: bool,
        latency_ms: float,
        constraints_sent: dict[str, Any],
        is_return_leg: bool = False,
        selected_outbound_offer_id: str | None = None,
    ) -> FlightSearchResult:
        pax_count = req_pax = request.adults + request.children + request.infants_in_seat
        unfiltered, total_raw, dropped, duplicates = parse_and_dedupe_offers(
            payload,
            currency=request.currency,
            cabin_class=request.cabin_class.value,
            passenger_count=req_pax,
        )
        filtered, empty_reason = filter_offers(
            unfiltered,
            request,
            is_return_leg=is_return_leg,
        )
        ranked, cheapest, fastest, best = rank_offers(
            filtered,
            sort_by=request.sort_by,
            weights=request.ranking_weights,
        )

        meta = payload.get("search_metadata") or {}
        gf_url = meta.get("google_flights_url")
        safe_gf_url = gf_url.strip() if isinstance(gf_url, str) and is_safe_http_url(gf_url) else None

        warnings: list[str] = []
        warnings.extend(origin_res.notes)
        warnings.extend(dest_res.notes)
        if dropped > 0:
            warnings.append(f"Dropped {dropped} incomplete offer(s) missing price, duration, or segments.")
        if duplicates > 0:
            warnings.append(f"Removed {duplicates} duplicate itinerary offer(s).")
        if payload.get("_no_results_message") and not empty_reason:
            empty_reason = str(payload["_no_results_message"])

        return FlightSearchResult(
            request=request,
            resolved_origin=origin_res,
            resolved_destination=dest_res,
            total_provider_offers=total_raw,
            dropped_incomplete_offers=dropped,
            deduplicated_offers=duplicates,
            unfiltered_offers=unfiltered,
            offers=ranked,
            cheapest=cheapest,
            fastest=fastest,
            best_overall=best,
            price_insights=normalize_price_insights(payload.get("price_insights")),
            empty_reason=empty_reason,
            google_flights_url=safe_gf_url,
            search_id=(meta.get("id") or None),
            provider_params_key=cache_key,
            provider_constraints_sent=constraints_sent,
            cache_hit=cache_hit,
            coalesced=coalesced,
            latency_ms=latency_ms,
            is_return_leg=is_return_leg,
            selected_outbound_offer_id=selected_outbound_offer_id,
            warnings=warnings,
        )

    def search(
        self,
        request: FlightSearchRequest | dict[str, Any],
        *,
        force_refresh: bool = False,
    ) -> FlightSearchResult:
        req = request if isinstance(request, FlightSearchRequest) else FlightSearchRequest(**request)
        origin_res, dest_res = self._resolve_route(req)
        params, constraints = build_search_params(
            req,
            departure_ids=origin_res.codes,
            arrival_ids=dest_res.codes,
        )
        payload, cache_key, cache_hit, coalesced, latency_ms = self.client.search_flights(
            params, force_refresh=force_refresh
        )
        return self._build_search_result(
            request=req,
            origin_res=origin_res,
            dest_res=dest_res,
            payload=payload,
            cache_key=cache_key,
            cache_hit=cache_hit,
            coalesced=coalesced,
            latency_ms=latency_ms,
            constraints_sent=constraints,
        )

    async def asearch(
        self,
        request: FlightSearchRequest | dict[str, Any],
        *,
        force_refresh: bool = False,
    ) -> FlightSearchResult:
        req = request if isinstance(request, FlightSearchRequest) else FlightSearchRequest(**request)
        origin_res, dest_res = self._resolve_route(req)
        params, constraints = build_search_params(
            req,
            departure_ids=origin_res.codes,
            arrival_ids=dest_res.codes,
        )
        payload, cache_key, cache_hit, coalesced, latency_ms = await self.client.asearch_flights(
            params, force_refresh=force_refresh
        )
        return self._build_search_result(
            request=req,
            origin_res=origin_res,
            dest_res=dest_res,
            payload=payload,
            cache_key=cache_key,
            cache_hit=cache_hit,
            coalesced=coalesced,
            latency_ms=latency_ms,
            constraints_sent=constraints,
        )

    def select_outbound_and_search_return(
        self,
        request: FlightSearchRequest,
        outbound_offer: FlightOffer,
        *,
        force_refresh: bool = False,
    ) -> FlightSearchResult:
        """Fetch returning flights for a selected round-trip outbound offer via `departure_token`."""
        if request.trip_type != TripType.ROUND_TRIP or not request.return_date:
            raise ValidationError("Return-leg search requires a round_trip request with return_date.")
        if not outbound_offer.departure_token:
            raise BookingTokenError(
                "Selected outbound flight does not include a departure_token required to fetch return flights."
            )
        origin_res, dest_res = self._resolve_route(request)
        params, constraints = build_search_params(
            request,
            departure_ids=origin_res.codes,
            arrival_ids=dest_res.codes,
            departure_token=outbound_offer.departure_token,
        )
        payload, cache_key, cache_hit, coalesced, latency_ms = self.client.search_flights(
            params, is_return_leg=True, force_refresh=force_refresh
        )
        return self._build_search_result(
            request=request,
            origin_res=origin_res,
            dest_res=dest_res,
            payload=payload,
            cache_key=cache_key,
            cache_hit=cache_hit,
            coalesced=coalesced,
            latency_ms=latency_ms,
            constraints_sent=constraints,
            is_return_leg=True,
            selected_outbound_offer_id=outbound_offer.offer_id,
        )

    async def aselect_outbound_and_search_return(
        self,
        request: FlightSearchRequest,
        outbound_offer: FlightOffer,
        *,
        force_refresh: bool = False,
    ) -> FlightSearchResult:
        if request.trip_type != TripType.ROUND_TRIP or not request.return_date:
            raise ValidationError("Return-leg search requires a round_trip request with return_date.")
        if not outbound_offer.departure_token:
            raise BookingTokenError(
                "Selected outbound flight does not include a departure_token required to fetch return flights."
            )
        origin_res, dest_res = self._resolve_route(request)
        params, constraints = build_search_params(
            request,
            departure_ids=origin_res.codes,
            arrival_ids=dest_res.codes,
            departure_token=outbound_offer.departure_token,
        )
        payload, cache_key, cache_hit, coalesced, latency_ms = await self.client.asearch_flights(
            params, is_return_leg=True, force_refresh=force_refresh
        )
        return self._build_search_result(
            request=request,
            origin_res=origin_res,
            dest_res=dest_res,
            payload=payload,
            cache_key=cache_key,
            cache_hit=cache_hit,
            coalesced=coalesced,
            latency_ms=latency_ms,
            constraints_sent=constraints,
            is_return_leg=True,
            selected_outbound_offer_id=outbound_offer.offer_id,
        )

    def _prepare_booking_params(
        self,
        offer: FlightOffer,
        request: FlightSearchRequest | None,
    ) -> tuple[dict[str, Any], str]:
        if request is not None:
            origin_res, dest_res = self._resolve_route(request)
            dep_ids, arr_ids = origin_res.codes, dest_res.codes
            currency = request.currency
        else:
            dep_ids, arr_ids = [offer.origin_airport], [offer.destination_airport]
            currency = offer.currency
        params = build_booking_options_params(
            offer.booking_token or "",
            request=request,
            departure_ids=dep_ids,
            arrival_ids=arr_ids,
        )
        return params, currency

    def get_booking_options(
        self,
        offer: FlightOffer,
        *,
        request: FlightSearchRequest | None = None,
        fallback_search_url: str | None = None,
        force_refresh: bool = False,
    ) -> BookingOptionsResult:
        """Fetch verified booking options & URLs ONLY for the selected flight offer."""
        currency = request.currency if request else offer.currency
        if not offer.booking_token:
            hint = (
                "For round-trip flights, select an outbound flight and fetch return flights via "
                "`departure_token` first to obtain a `booking_token`."
                if offer.departure_token
                else "Provider did not include a `booking_token` for this flight offer."
            )
            return BookingOptionsResult(
                offer_id=offer.offer_id,
                booking_token_present=False,
                direct_booking_available=False,
                itinerary_verified=False,
                original_price=offer.price,
                currency=currency,
                fallback_search_url=(
                    fallback_search_url
                    if fallback_search_url and is_safe_http_url(fallback_search_url)
                    else None
                ),
                unavailable_reason=hint,
            )

        params, currency = self._prepare_booking_params(offer, request)
        payload, _, cache_hit, _, latency_ms = self.client.fetch_booking_options(
            params, force_refresh=force_refresh
        )
        return parse_booking_options_response(
            offer,
            payload,
            currency=currency,
            fallback_search_url=fallback_search_url,
            cache_hit=cache_hit,
            latency_ms=latency_ms,
        )

    async def aget_booking_options(
        self,
        offer: FlightOffer,
        *,
        request: FlightSearchRequest | None = None,
        fallback_search_url: str | None = None,
        force_refresh: bool = False,
    ) -> BookingOptionsResult:
        currency = request.currency if request else offer.currency
        if not offer.booking_token:
            hint = (
                "For round-trip flights, select an outbound flight and fetch return flights via "
                "`departure_token` first to obtain a `booking_token`."
                if offer.departure_token
                else "Provider did not include a `booking_token` for this flight offer."
            )
            return BookingOptionsResult(
                offer_id=offer.offer_id,
                booking_token_present=False,
                direct_booking_available=False,
                itinerary_verified=False,
                original_price=offer.price,
                currency=currency,
                fallback_search_url=(
                    fallback_search_url
                    if fallback_search_url and is_safe_http_url(fallback_search_url)
                    else None
                ),
                unavailable_reason=hint,
            )

        params, currency = self._prepare_booking_params(offer, request)
        payload, _, cache_hit, _, latency_ms = await self.client.afetch_booking_options(
            params, force_refresh=force_refresh
        )
        return parse_booking_options_response(
            offer,
            payload,
            currency=currency,
            fallback_search_url=fallback_search_url,
            cache_hit=cache_hit,
            latency_ms=latency_ms,
        )

    def search_in_session(
        self,
        session_id: str,
        *,
        force_refresh: bool = False,
        **updates: Any,
    ) -> FlightSearchResult:
        """Apply incremental preference updates for a user session and search only if needed."""
        session: UserFlightSession = self.sessions.get_or_create(session_id)
        if updates:
            session.update_criteria(**updates)

        missing = session.missing_required_fields()
        if missing:
            raise ValidationError(
                f"Missing required search field(s): {', '.join(missing)}.",
                details={"missing_fields": missing, "session_id": session_id},
            )

        req = session.build_request()
        session.current_request = req

        try:
            if not force_refresh and can_reuse_cached_result(session.last_search_result, req):
                assert session.last_search_result is not None
                reused = rerank_result_locally(session.last_search_result, req)
                session.last_search_result = reused
                session.pending_clarification = None
                return reused

            result = self.search(req, force_refresh=force_refresh)
            session.last_search_result = result
            session.selected_outbound = None
            session.selected_offer = None
            session.last_booking_options = None
            session.pending_clarification = None
            return result
        except AmbiguousLocationError as exc:
            session.pending_clarification = {
                "query": exc.query,
                "question": exc.clarification_question,
                "candidates": exc.candidates,
            }
            raise

    def get_session_booking_options(
        self,
        session_id: str,
        selection: int | str,
        *,
        force_refresh: bool = False,
    ) -> BookingOptionsResult:
        """Select a flight from a user's session and fetch its verified booking link."""
        session = self.sessions.get_or_create(session_id)
        offer = session.select_offer(selection)
        fallback = session.last_search_result.google_flights_url if session.last_search_result else None
        result = self.get_booking_options(
            offer,
            request=session.current_request,
            fallback_search_url=fallback,
            force_refresh=force_refresh,
        )
        session.last_booking_options = result
        return result

    async def asearch_in_session(
        self,
        session_id: str,
        *,
        force_refresh: bool = False,
        **updates: Any,
    ) -> FlightSearchResult:
        """Async counterpart of `search_in_session` using non-blocking provider calls."""
        session: UserFlightSession = self.sessions.get_or_create(session_id)
        if updates:
            session.update_criteria(**updates)

        missing = session.missing_required_fields()
        if missing:
            raise ValidationError(
                f"Missing required search field(s): {', '.join(missing)}.",
                details={"missing_fields": missing, "session_id": session_id},
            )

        req = session.build_request()
        session.current_request = req

        try:
            if not force_refresh and can_reuse_cached_result(session.last_search_result, req):
                assert session.last_search_result is not None
                reused = rerank_result_locally(session.last_search_result, req)
                session.last_search_result = reused
                session.pending_clarification = None
                return reused

            result = await self.asearch(req, force_refresh=force_refresh)
            session.last_search_result = result
            session.selected_outbound = None
            session.selected_offer = None
            session.last_booking_options = None
            session.pending_clarification = None
            return result
        except AmbiguousLocationError as exc:
            session.pending_clarification = {
                "query": exc.query,
                "question": exc.clarification_question,
                "candidates": exc.candidates,
            }
            raise

    async def aget_session_booking_options(
        self,
        session_id: str,
        selection: int | str,
        *,
        force_refresh: bool = False,
    ) -> BookingOptionsResult:
        """Async counterpart of `get_session_booking_options`."""
        session = self.sessions.get_or_create(session_id)
        offer = session.select_offer(selection)
        fallback = session.last_search_result.google_flights_url if session.last_search_result else None
        result = await self.aget_booking_options(
            offer,
            request=session.current_request,
            fallback_search_url=fallback,
            force_refresh=force_refresh,
        )
        session.last_booking_options = result
        return result

    def get_usage_metrics(self) -> ApiUsageMetrics:
        return self.client.get_metrics()

    def check_account_quota(self) -> dict[str, Any]:
        return self.client.get_account_info()

    def close(self) -> None:
        self.client.close()

    async def aclose(self) -> None:
        await self.client.aclose()
