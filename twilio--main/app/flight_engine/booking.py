"""Official Google Flights Booking Options API parsing, verification, and link handling.

Key safety guarantees:
- Never treats a booking_token as a URL.
- Never fabricates airline booking URLs.
- Preserves raw `post_data` verbatim without decoding or re-encoding.
- Clearly marks GET vs POST booking request requirements.
- Verifies returned `selected_flights` against the user's selected itinerary.
- Revalidates price and reports price changes honestly.
"""

from __future__ import annotations

from typing import Any

from app.flight_engine.models import (
    BookingOption,
    BookingOptionsResult,
    BookingRequestSpec,
    FlightOffer,
    PriceBasis,
)
from app.flight_engine.ranking import normalize_price_insights
from app.flight_engine.security import is_safe_http_url


def _extract_booking_request(raw_req: Any) -> BookingRequestSpec | None:
    if not isinstance(raw_req, dict):
        return None
    url = raw_req.get("url")
    if not isinstance(url, str) or not is_safe_http_url(url):
        return None
    url_clean = url.strip()
    post_data = raw_req.get("post_data")
    if isinstance(post_data, str) and post_data != "":
        # Preserve `post_data` verbatim per SerpApi documentation.
        return BookingRequestSpec(
            method="POST",
            url=url_clean,
            post_data=post_data,
            content_type="application/x-www-form-urlencoded",
            note=(
                "Provider requires an HTTP POST with raw unmodified `post_data` as the "
                "form-encoded body to resolve the checkout page."
            ),
        )
    return BookingRequestSpec(
        method="GET",
        url=url_clean,
        post_data=None,
        content_type=None,
        note="Direct HTTP GET link provided by Google Flights.",
    )


def _extract_option_block(block: dict[str, Any], *, separate_tickets: bool) -> BookingOption | None:
    if not isinstance(block, dict):
        return None

    book_with = (block.get("book_with") or "").strip()
    if not book_with:
        return None

    raw_price = block.get("price")
    price: float | None = (
        float(raw_price)
        if isinstance(raw_price, (int, float)) and not isinstance(raw_price, bool) and raw_price > 0
        else None
    )
    baggage = [str(b).strip() for b in (block.get("baggage_prices") or []) if isinstance(b, str) and b.strip()]
    extensions = [str(e).strip() for e in (block.get("extensions") or []) if isinstance(e, str) and e.strip()]
    marketed = [str(m).strip() for m in (block.get("marketed_as") or []) if isinstance(m, str) and m.strip()]
    logos = [
        str(u).strip()
        for u in (block.get("airline_logos") or [])
        if isinstance(u, str) and is_safe_http_url(u)
    ]
    local_prices = [
        lp for lp in (block.get("local_prices") or []) if isinstance(lp, dict)
    ]

    return BookingOption(
        book_with=book_with,
        is_airline=bool(block.get("airline", False)),
        separate_tickets=separate_tickets,
        option_title=(block.get("option_title") or "").strip() or None,
        price=round(price, 2) if price is not None else None,
        price_basis=PriceBasis.TOTAL_ITINERARY,
        local_prices=local_prices,
        marketed_as=marketed,
        baggage_prices=baggage,
        extensions=extensions,
        booking_phone=(block.get("booking_phone") or "").strip() or None,
        airline_logos=logos,
        booking_request=_extract_booking_request(block.get("booking_request")),
    )


def _extract_flight_signatures(raw_itineraries: list[dict[str, Any]]) -> list[tuple[str, str, str]]:
    """Extract (flight_number_normalized, origin, dest) tuples for verification."""
    sigs: list[tuple[str, str, str]] = []
    for itin in raw_itineraries:
        if not isinstance(itin, dict):
            continue
        for seg in itin.get("flights") or []:
            if not isinstance(seg, dict):
                continue
            fno = (seg.get("flight_number") or "").replace(" ", "").upper()
            dep_id = ((seg.get("departure_airport") or {}).get("id") or "").strip().upper()
            arr_id = ((seg.get("arrival_airport") or {}).get("id") or "").strip().upper()
            if dep_id and arr_id:
                sigs.append((fno, dep_id, arr_id))
    return sigs


def verify_selected_itinerary(
    offer: FlightOffer,
    payload: dict[str, Any],
) -> tuple[bool, list[str]]:
    """Verify returned `selected_flights` matches the selected offer."""
    selected_raw = payload.get("selected_flights") or []
    if not isinstance(selected_raw, list) or not selected_raw:
        return False, ["Provider response did not include `selected_flights` to cross-verify the itinerary."]

    returned_sigs = _extract_flight_signatures(selected_raw)
    if not returned_sigs:
        return False, ["Could not extract flight segment signatures from `selected_flights`."]

    expected_sigs = [
        (
            (s.flight_number or "").replace(" ", "").upper(),
            s.departure_airport.upper(),
            s.arrival_airport.upper(),
        )
        for s in offer.segments
    ]

    # Match exact segment pairs (airport-to-airport + flight number when both present).
    for exp_fno, exp_dep, exp_arr in expected_sigs:
        matched = False
        for ret_fno, ret_dep, ret_arr in returned_sigs:
            if exp_dep != ret_dep or exp_arr != ret_arr:
                continue
            if exp_fno and ret_fno and exp_fno != ret_fno:
                continue
            matched = True
            break
        if not matched:
            return False, [
                f"Itinerary mismatch: expected segment {exp_fno or '?'} {exp_dep}->{exp_arr} "
                f"was not found in provider `selected_flights`."
            ]

    return True, ["Returned booking options verified against selected flight segment(s)."]


def parse_booking_options_response(
    offer: FlightOffer,
    payload: dict[str, Any],
    *,
    currency: str,
    fallback_search_url: str | None = None,
    cache_hit: bool = False,
    latency_ms: float = 0.0,
) -> BookingOptionsResult:
    """Parse and verify SerpApi Google Flights Booking Options response."""
    notes: list[str] = []
    itinerary_verified, verify_notes = verify_selected_itinerary(offer, payload)
    notes.extend(verify_notes)

    raw_options = payload.get("booking_options") or []
    parsed_options: list[BookingOption] = []

    if isinstance(raw_options, list):
        for entry in raw_options:
            if not isinstance(entry, dict):
                continue
            is_separate = bool(entry.get("separate_tickets", False))

            if isinstance(entry.get("together"), dict):
                opt = _extract_option_block(entry["together"], separate_tickets=is_separate)
                if opt is not None:
                    opt.currency = currency
                    # Attach per-leg booking requests if also provided on separate tickets
                    if is_separate:
                        for leg_name in ("departing", "returning"):
                            leg_block = entry.get(leg_name)
                            if isinstance(leg_block, dict):
                                leg_req = _extract_booking_request(leg_block.get("booking_request"))
                                if leg_req is not None:
                                    opt.leg_booking_requests[leg_name] = leg_req
                    parsed_options.append(opt)
            elif is_separate:
                departing = entry.get("departing")
                returning = entry.get("returning")
                leg_reqs: dict[str, BookingRequestSpec] = {}
                prices: list[float] = []
                leg_currencies: set[str] = set()
                present_legs = 0
                names: list[str] = []
                baggage: list[str] = []
                for leg_name, block in (("departing", departing), ("returning", returning)):
                    if not isinstance(block, dict):
                        continue
                    present_legs += 1
                    bname = (block.get("book_with") or "").strip()
                    if bname:
                        names.append(bname)
                    pr = block.get("price")
                    if isinstance(pr, (int, float)) and not isinstance(pr, bool) and pr > 0:
                        prices.append(float(pr))
                        leg_cur = (block.get("currency") or currency or "").strip().upper()
                        if leg_cur:
                            leg_currencies.add(leg_cur)
                    baggage.extend(
                        str(b).strip()
                        for b in (block.get("baggage_prices") or [])
                        if isinstance(b, str) and b.strip()
                    )
                    req = _extract_booking_request(block.get("booking_request"))
                    if req is not None:
                        leg_reqs[leg_name] = req

                can_sum_price = (
                    present_legs > 0
                    and len(prices) == present_legs
                    and len(leg_currencies) <= 1
                )
                combined_currency = next(iter(leg_currencies), currency) if can_sum_price else currency
                if names:
                    parsed_options.append(
                        BookingOption(
                            book_with=" + ".join(names),
                            is_airline=False,
                            separate_tickets=True,
                            price=round(sum(prices), 2) if can_sum_price else None,
                            currency=combined_currency,
                            baggage_prices=baggage,
                            leg_booking_requests=leg_reqs,
                        )
                    )

    # Sort booking options: options with direct booking_request first, lowest price, airline preference tie-break.
    parsed_options.sort(
        key=lambda o: (
            0 if (o.booking_request is not None or o.leg_booking_requests) else 1,
            o.price if o.price is not None else float("inf"),
            0 if o.is_airline else 1,
        )
    )

    direct_options = [
        o for o in parsed_options if o.booking_request is not None or o.leg_booking_requests
    ]
    best_option = direct_options[0] if direct_options else (parsed_options[0] if parsed_options else None)
    direct_available = bool(direct_options)

    # Price revalidation against original offer
    latest_price = best_option.price if (best_option and best_option.price is not None) else None
    price_changed = False
    price_diff: float | None = None
    if latest_price is not None:
        price_diff = round(latest_price - offer.price, 2)
        if abs(price_diff) >= 0.01:
            price_changed = True
            direction = "increased" if price_diff > 0 else "decreased"
            notes.append(
                f"Fare {direction}: original {currency} {offer.price:,.2f} -> "
                f"latest {currency} {latest_price:,.2f} ({price_diff:+,.2f})."
            )

    safe_fallback: str | None = None
    meta = payload.get("search_metadata") or {}
    raw_gf_url = fallback_search_url or meta.get("google_flights_url")
    if isinstance(raw_gf_url, str) and is_safe_http_url(raw_gf_url):
        safe_fallback = raw_gf_url.strip()

    unavailable_reason: str | None = None
    if not direct_available:
        if not parsed_options:
            unavailable_reason = (
                "No booking options were returned for this itinerary. "
                "The fare may have expired or is only bookable via Google Flights."
            )
        else:
            unavailable_reason = (
                "Booking partner(s) were listed, but no direct booking URL/request payload "
                "was supplied by the provider."
            )
        if safe_fallback:
            notes.append(
                "Direct booking link unavailable; returning Google Flights search URL as an explicitly labeled fallback."
            )

    # Attach passenger count & price basis from the originating offer.
    pax_count = max(1, int(getattr(offer, "passenger_count", 1) or 1))
    offer_basis = getattr(offer, "price_basis", PriceBasis.TOTAL_ITINERARY)
    for po in parsed_options:
        po.passenger_count = pax_count
        po.price_basis = offer_basis

    return BookingOptionsResult(
        offer_id=offer.offer_id,
        booking_token_present=bool(offer.booking_token),
        booking_options=parsed_options,
        best_option=best_option,
        direct_booking_available=direct_available,
        itinerary_verified=itinerary_verified,
        verification_notes=notes,
        original_price=offer.price,
        latest_price=latest_price,
        price_basis=offer_basis,
        passenger_count=pax_count,
        price_changed=price_changed,
        price_difference=price_diff,
        currency=currency,
        price_insights=normalize_price_insights(payload.get("price_insights")),
        fallback_search_url=safe_fallback,
        unavailable_reason=unavailable_reason,
        cache_hit=cache_hit,
        latency_ms=latency_ms,
    )
