"""Deterministic normalization, deduplication, filtering, and ranking of flight offers.

No numerical calculations are delegated to an LLM.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any

from app.flight_engine.airports import (
    elapsed_minutes_between,
    get_airport_index,
    localize_flight_timestamp,
)
from app.flight_engine.models import (
    CarbonEmissions,
    FlightOffer,
    FlightSearchRequest,
    FlightSegment,
    LayoverInfo,
    PriceBasis,
    PriceInsights,
    RankingWeights,
    SortBy,
    time_to_minutes,
)


def _safe_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        try:
            fval = float(value)
        except OverflowError:
            return None
        return fval if math.isfinite(fval) and fval > 0 else None
    return None


def _safe_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float) and value.is_integer():
        ival = int(value)
        return ival if ival >= 0 else None
    return None


def _extract_airline_code(flight_number: str | None) -> str | None:
    if not flight_number:
        return None
    token = flight_number.strip().upper()
    # Both "6E 123" and "6E123" are common. Prefer the explicit spaced
    # spelling, otherwise parse an ICAO 3-letter or IATA 2-character prefix.
    match = re.fullmatch(r"([A-Z]{3}|[A-Z0-9]{2})[\s-]*(?:\d{1,4}[A-Z]?)", token)
    if match and any(c.isalpha() for c in match.group(1)):
        return match.group(1)
    return None


def _extract_baggage_info(raw_flight: dict[str, Any], segments: list[FlightSegment]) -> list[str]:
    baggage_terms = ("bag", "carry-on", "carry on", "checked", "luggage", "personal item")
    found: list[str] = []
    seen: set[str] = set()
    sources = list(raw_flight.get("extensions") or [])
    for seg in segments:
        sources.extend(seg.extensions)
    for item in sources:
        if not isinstance(item, str):
            continue
        lowered = item.lower()
        if any(term in lowered for term in baggage_terms) and lowered not in seen:
            seen.add(lowered)
            found.append(item.strip())
    return found


def _build_offer_id(segments: list[FlightSegment], price: float, currency: str) -> str:
    sig_parts = [
        f"{s.flight_number or s.airline or 'UNK'}:{s.departure_airport}->{s.arrival_airport}@{s.departure_time or ''}"
        for s in segments
    ]
    sig = "|".join(sig_parts) + f"|{currency}:{round(price, 2)}"
    digest = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:12]
    return f"flt_{digest}"


def _dedupe_key(offer: FlightOffer) -> tuple[Any, ...]:
    seg_key = tuple(
        (
            (s.flight_number or "").replace(" ", "").upper(),
            s.departure_airport.upper(),
            s.arrival_airport.upper(),
            s.departure_time or "",
            s.arrival_time or "",
        )
        for s in offer.segments
    )
    return seg_key


def normalize_price_insights(raw: dict[str, Any] | None) -> PriceInsights | None:
    if not isinstance(raw, dict):
        return None
    lowest = _safe_float(raw.get("lowest_price"))
    level = raw.get("price_level")
    rng_raw = raw.get("typical_price_range") or []
    typical_range = [val for x in rng_raw if (val := _safe_float(x)) is not None]
    if lowest is None and level is None and not typical_range:
        return None
    return PriceInsights(
        lowest_price=lowest,
        price_level=str(level) if level else None,
        typical_price_range=typical_range,
    )


def normalize_offer(
    raw: dict[str, Any],
    *,
    currency: str,
    cabin_class: str,
    source_bucket: str,
    passenger_count: int = 1,
    price_basis: PriceBasis = PriceBasis.TOTAL_ITINERARY,
) -> FlightOffer | None:
    """Normalize a single SerpApi flight entry. Returns None if essential fields are missing."""
    if not isinstance(raw, dict):
        return None

    # The request determines SerpApi's currency. If a provider explicitly
    # annotates a conflicting currency, never relabel it as the requested one.
    raw_currency = raw.get("currency")
    if raw_currency is not None and (
        not isinstance(raw_currency, str) or raw_currency.strip().upper() != currency.upper()
    ):
        return None
    price = _safe_float(raw.get("price"))
    raw_segments = raw.get("flights")
    if price is None or not isinstance(raw_segments, list) or not raw_segments:
        return None

    airport_index = get_airport_index()
    segments: list[FlightSegment] = []
    airlines: list[str] = []
    flight_numbers: list[str] = []

    for seg in raw_segments:
        if not isinstance(seg, dict):
            return None
        dep = seg.get("departure_airport") or {}
        arr = seg.get("arrival_airport") or {}
        dep_code = (dep.get("id") or "").strip().upper()
        arr_code = (arr.get("id") or "").strip().upper()
        if not dep_code or not arr_code:
            return None

        dep_time = (dep.get("time") or "").strip() or None
        arr_time = (arr.get("time") or "").strip() or None
        airline_name = (seg.get("airline") or "").strip() or None
        flight_no = (seg.get("flight_number") or "").strip() or None

        if airline_name and airline_name not in airlines:
            airlines.append(airline_name)
        if flight_no and flight_no not in flight_numbers:
            flight_numbers.append(flight_no)

        ext_list = [str(e).strip() for e in (seg.get("extensions") or []) if isinstance(e, str) and e.strip()]
        seg_duration = _safe_int(seg.get("duration"))
        if seg_duration is None:
            seg_duration = elapsed_minutes_between(dep_time, dep_code, arr_time, arr_code)

        segments.append(
            FlightSegment(
                flight_number=flight_no,
                airline=airline_name,
                airline_code=_extract_airline_code(flight_no),
                airline_logo=(seg.get("airline_logo") or "").strip() or None,
                airplane=(seg.get("airplane") or "").strip() or None,
                travel_class=(seg.get("travel_class") or "").strip() or None,
                legroom=(seg.get("legroom") or "").strip() or None,
                departure_airport=dep_code,
                departure_airport_name=(dep.get("name") or "").strip() or None,
                departure_time=dep_time,
                departure_timezone=airport_index.get_timezone(dep_code),
                departure_datetime_iso=localize_flight_timestamp(dep_time, dep_code),
                arrival_airport=arr_code,
                arrival_airport_name=(arr.get("name") or "").strip() or None,
                arrival_time=arr_time,
                arrival_timezone=airport_index.get_timezone(arr_code),
                arrival_datetime_iso=localize_flight_timestamp(arr_time, arr_code),
                duration_minutes=seg_duration,
                overnight=bool(seg.get("overnight", False)),
                often_delayed=bool(seg.get("often_delayed_by_over_30_min", False)),
                extensions=ext_list,
            )
        )

    layovers: list[LayoverInfo] = []
    for lay in raw.get("layovers") or []:
        if not isinstance(lay, dict):
            continue
        lay_code = (lay.get("id") or "").strip().upper()
        if not lay_code:
            continue
        layovers.append(
            LayoverInfo(
                airport=lay_code,
                airport_name=(lay.get("name") or "").strip() or None,
                duration_minutes=_safe_int(lay.get("duration")),
                overnight=bool(lay.get("overnight", False)),
            )
        )

    total_duration = _safe_int(raw.get("total_duration"))
    if total_duration is None or total_duration <= 0:
        # Fallback: compute true UTC elapsed time using airport timezones
        first_seg, last_seg = segments[0], segments[-1]
        total_duration = elapsed_minutes_between(
            first_seg.departure_time,
            first_seg.departure_airport,
            last_seg.arrival_time,
            last_seg.arrival_airport,
        )
    if total_duration is None or total_duration <= 0:
        # Final fallback: sum segment durations + layover durations
        seg_sum = sum(s.duration_minutes or 0 for s in segments)
        lay_sum = sum(l.duration_minutes or 0 for l in layovers)
        total_duration = seg_sum + lay_sum
    if total_duration <= 0:
        return None

    carbon_raw = raw.get("carbon_emissions")
    carbon: CarbonEmissions | None = None
    if isinstance(carbon_raw, dict):
        carbon = CarbonEmissions(
            this_flight_grams=_safe_int(carbon_raw.get("this_flight")),
            typical_for_route_grams=_safe_int(carbon_raw.get("typical_for_this_route")),
            difference_percent=(
                int(carbon_raw["difference_percent"])
                if isinstance(carbon_raw.get("difference_percent"), (int, float))
                and not isinstance(carbon_raw.get("difference_percent"), bool)
                else None
            ),
        )

    top_ext = [str(e).strip() for e in (raw.get("extensions") or []) if isinstance(e, str) and e.strip()]
    first, last = segments[0], segments[-1]

    return FlightOffer(
        offer_id=_build_offer_id(segments, price, currency),
        airline=airlines[0] if airlines else None,
        airlines=airlines,
        flight_numbers=flight_numbers,
        origin_airport=first.departure_airport,
        destination_airport=last.arrival_airport,
        departure_time=first.departure_time,
        departure_timezone=first.departure_timezone,
        departure_datetime_iso=first.departure_datetime_iso,
        arrival_time=last.arrival_time,
        arrival_timezone=last.arrival_timezone,
        arrival_datetime_iso=last.arrival_datetime_iso,
        total_duration_minutes=total_duration,
        stops=max(0, len(segments) - 1),
        layovers=layovers,
        segments=segments,
        price=round(price, 2),
        price_basis=price_basis,
        passenger_count=max(1, int(passenger_count)),
        taxes_and_fees=None,
        currency=currency,
        cabin_class=first.travel_class or cabin_class,
        trip_type=(raw.get("type") or "").strip() or None,
        baggage_info=_extract_baggage_info(raw, segments),
        extensions=top_ext,
        carbon_emissions=carbon,
        departure_token=(raw.get("departure_token") or "").strip() or None,
        booking_token=(raw.get("booking_token") or "").strip() or None,
        is_best_flight=(source_bucket == "best_flights"),
        source_bucket="best_flights" if source_bucket == "best_flights" else "other_flights",
    )


def _offer_richness(offer: FlightOffer) -> tuple[int, int, int, float]:
    return (
        1 if offer.booking_token else 0,
        1 if offer.departure_token else 0,
        1 if offer.is_best_flight else 0,
        -offer.price,
    )


def parse_and_dedupe_offers(
    payload: dict[str, Any],
    *,
    currency: str,
    cabin_class: str,
    passenger_count: int = 1,
    price_basis: PriceBasis = PriceBasis.TOTAL_ITINERARY,
) -> tuple[list[FlightOffer], int, int, int]:
    """Combine `best_flights` and `other_flights`, normalize, and deduplicate.

    Returns: (offers, total_raw, dropped_incomplete, duplicates_removed)
    """
    best_raw = payload.get("best_flights") or []
    other_raw = payload.get("other_flights") or []
    total_raw = len(best_raw) + len(other_raw)

    dropped = 0
    deduped_map: dict[tuple[Any, ...], FlightOffer] = {}
    duplicates = 0

    for bucket_name, items in (("best_flights", best_raw), ("other_flights", other_raw)):
        for raw in items:
            offer = normalize_offer(
                raw,
                currency=currency,
                cabin_class=cabin_class,
                source_bucket=bucket_name,
                passenger_count=passenger_count,
                price_basis=price_basis,
            )
            if offer is None:
                dropped += 1
                continue

            key = _dedupe_key(offer)
            existing = deduped_map.get(key)
            if existing is None:
                deduped_map[key] = offer
            else:
                duplicates += 1
                if _offer_richness(offer) > _offer_richness(existing):
                    # Preserve tokens if only the older copy had them
                    if not offer.booking_token and existing.booking_token:
                        offer.booking_token = existing.booking_token
                    if not offer.departure_token and existing.departure_token:
                        offer.departure_token = existing.departure_token
                    deduped_map[key] = offer
                else:
                    if not existing.booking_token and offer.booking_token:
                        existing.booking_token = offer.booking_token
                    if not existing.departure_token and offer.departure_token:
                        existing.departure_token = offer.departure_token

    return list(deduped_map.values()), total_raw, dropped, duplicates


def _token_matches_airline(term: str, name: str, code: str) -> bool:
    t = term.strip().lower()
    if not t:
        return False
    if t == name or t == code:
        return True
    # Avoid generic single-word match like "air" blocking every airline containing "Air".
    if t in {"air", "lines", "airlines", "airways"}:
        return False
    if len(t) > 2 and re.search(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])", name):
        return True
    return False


def _airline_matches(offer: FlightOffer, query_airlines: list[str]) -> bool:
    """True if every segment's airline or airline code matches at least one query entry."""
    if not query_airlines:
        return True
    wanted = {a.strip().lower() for a in query_airlines if a.strip()}
    for seg in offer.segments:
        name = (seg.airline or "").lower()
        code = (seg.airline_code or _extract_airline_code(seg.flight_number) or "").lower()
        if any(_token_matches_airline(w, name, code) for w in wanted):
            continue
        return False
    return True


def _airline_excluded(offer: FlightOffer, excluded: list[str]) -> bool:
    if not excluded:
        return False
    blocked = {a.strip().lower() for a in excluded if a.strip()}
    for seg in offer.segments:
        name = (seg.airline or "").lower()
        code = (seg.airline_code or _extract_airline_code(seg.flight_number) or "").lower()
        if any(_token_matches_airline(b, name, code) for b in blocked):
            return True
    return False


def _time_in_window(
    local_hhmm: str | None,
    time_from: str | None,
    time_to: str | None,
) -> bool:
    if not time_from and not time_to:
        return True
    if not local_hhmm or not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", local_hhmm):
        return False
    val = time_to_minutes(local_hhmm)
    if time_from and val < time_to_minutes(time_from):
        return False
    if time_to and val > time_to_minutes(time_to):
        return False
    return True


def _comparable_fare(offer: FlightOffer, request: FlightSearchRequest) -> bool:
    """Budget is a total itinerary fare, never a different currency or unknown basis."""
    return (
        offer.currency.upper() == request.currency.upper()
        and offer.price_basis == PriceBasis.TOTAL_ITINERARY
        and offer.passenger_count == request.adults + request.children + request.infants_in_seat
        and math.isfinite(offer.price)
        and offer.price > 0
        and offer.total_duration_minutes > 0
    )


def filter_offers(
    offers: list[FlightOffer],
    request: FlightSearchRequest,
    *,
    is_return_leg: bool = False,
) -> tuple[list[FlightOffer], str | None]:
    """Strictly filter offers against every user constraint.

    Never relaxes constraints. Returns (matching_offers, empty_reason_if_any).
    """
    if not offers:
        return [], "No flights were returned by the provider for this route and date."

    dep_from = request.return_departure_time_from if is_return_leg else request.departure_time_from
    dep_to = request.return_departure_time_to if is_return_leg else request.departure_time_to
    arr_from = request.return_arrival_time_from if is_return_leg else request.arrival_time_from
    arr_to = request.return_arrival_time_to if is_return_leg else request.arrival_time_to

    comparable = [o for o in offers if _comparable_fare(o, request)]
    if not comparable:
        return [], "No provider fares with a verified total price in the requested currency."

    after_stops = (
        [o for o in comparable if o.stops <= request.max_stops]
        if request.max_stops is not None
        else comparable
    )
    if not after_stops:
        if request.max_stops == 0:
            return [], "No nonstop flights were found for this route and date."
        return [], f"No flights found with {request.max_stops} or fewer stops."

    after_airlines = [
        o
        for o in after_stops
        if _airline_matches(o, request.preferred_airlines)
        and not _airline_excluded(o, request.excluded_airlines)
    ]
    if not after_airlines:
        return [], "No flights matched the requested airline preferences."

    after_times = [
        o
        for o in after_airlines
        if _time_in_window(o.departure_time_local_hhmm, dep_from, dep_to)
        and _time_in_window(o.arrival_time_local_hhmm, arr_from, arr_to)
    ]
    if not after_times:
        return [], "No flights matched the requested departure/arrival time window."

    after_duration = (
        [o for o in after_times if o.total_duration_minutes <= request.max_duration_minutes]
        if request.max_duration_minutes is not None
        else after_times
    )
    if not after_duration:
        return [], f"No flights matched the maximum duration of {request.max_duration_minutes} minutes."

    after_budget = after_duration
    if request.max_budget is not None:
        after_budget = [
            o for o in after_duration
            if (o.price < request.max_budget if request.max_budget_exclusive else o.price <= request.max_budget)
        ]
    if not after_budget:
        lowest = min(o.price for o in after_duration)
        limit_label = "strictly under" if request.max_budget_exclusive else "at or under"
        return [], (
            f"Budget too low: no matching flights {limit_label} "
            f"{request.currency} {request.max_budget:,.2f}. "
            f"Lowest matching provider fare is {request.currency} {lowest:,.2f}."
        )

    return after_budget, None


def _format_duration(minutes: int) -> str:
    hours, rem = divmod(minutes, 60)
    return f"{hours}h {rem}m" if hours else f"{rem}m"


def rank_offers(
    offers: list[FlightOffer],
    *,
    sort_by: SortBy = SortBy.BEST,
    weights: RankingWeights | None = None,
) -> tuple[list[FlightOffer], FlightOffer | None, FlightOffer | None, FlightOffer | None]:
    """Deterministically rank matching offers.

    Returns: (ranked_list, cheapest, fastest, best_overall)
    """
    if not offers:
        return [], None, None, None

    w = weights or RankingWeights()
    wp, wd = w.normalized()

    cheapest_src = min(
        offers,
        key=lambda o: (o.price, o.total_duration_minutes, o.stops, o.departure_time or ""),
    )
    fastest_src = min(
        offers,
        key=lambda o: (o.total_duration_minutes, o.price, o.stops, o.departure_time or ""),
    )
    min_price = cheapest_src.price
    min_duration = fastest_src.total_duration_minutes

    def best_score(offer: FlightOffer) -> float:
        return round(wp * (offer.price / min_price) + wd * (offer.total_duration_minutes / min_duration), 6)

    scored_copies = [o.model_copy(deep=True) for o in offers]
    for o in scored_copies:
        o.rank_score = best_score(o)

    if sort_by == SortBy.CHEAPEST:
        scored_copies.sort(
            key=lambda o: (o.price, o.total_duration_minutes, o.stops, o.departure_time or "")
        )
    elif sort_by == SortBy.FASTEST:
        scored_copies.sort(
            key=lambda o: (o.total_duration_minutes, o.price, o.stops, o.departure_time or "")
        )
    else:
        scored_copies.sort(
            key=lambda o: (
                o.rank_score if o.rank_score is not None else float("inf"),
                o.price,
                o.total_duration_minutes,
                o.stops,
            )
        )

    for idx, o in enumerate(scored_copies, start=1):
        o.rank_position = idx
        price_pct = ((o.price / min_price) - 1.0) * 100.0
        dur_pct = ((o.total_duration_minutes / min_duration) - 1.0) * 100.0
        if o.price == min_price and o.total_duration_minutes == min_duration:
            o.recommendation_reason = (
                f"Both the cheapest ({o.currency} {o.price:,.2f}) and fastest "
                f"({_format_duration(o.total_duration_minutes)}) matching offer returned by the provider."
            )
        elif sort_by == SortBy.CHEAPEST:
            o.recommendation_reason = (
                f"Price {o.currency} {o.price:,.2f} (+{price_pct:.1f}% vs lowest matching fare) "
                f"and {_format_duration(o.total_duration_minutes)} total duration."
            )
        elif sort_by == SortBy.FASTEST:
            o.recommendation_reason = (
                f"Duration {_format_duration(o.total_duration_minutes)} "
                f"(+{dur_pct:.1f}% vs fastest matching offer) at {o.currency} {o.price:,.2f}."
            )
        else:
            o.recommendation_reason = (
                f"Weighted score {o.rank_score:.3f} "
                f"({int(round(wp * 100))}% price / {int(round(wd * 100))}% duration): "
                f"{o.currency} {o.price:,.2f} (+{price_pct:.1f}% vs lowest matching fare), "
                f"{_format_duration(o.total_duration_minutes)} (+{dur_pct:.1f}% vs fastest)."
            )

    cheapest = min(
        scored_copies,
        key=lambda o: (o.price, o.total_duration_minutes, o.stops, o.departure_time or ""),
    )
    fastest = min(
        scored_copies,
        key=lambda o: (o.total_duration_minutes, o.price, o.stops, o.departure_time or ""),
    )
    best_overall = min(
        scored_copies,
        key=lambda o: (
            o.rank_score if o.rank_score is not None else float("inf"),
            o.price,
            o.total_duration_minutes,
            o.stops,
        ),
    )

    return scored_copies, cheapest, fastest, best_overall
