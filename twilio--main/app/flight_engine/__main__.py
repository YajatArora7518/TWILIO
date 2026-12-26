"""CLI entrypoint for the Global Flight Search Engine.

Example:
    python -m app.flight_engine --origin Delhi --destination Bangkok --date 2027-01-15 --max-stops 0
    python -m app.flight_engine --origin "New York" --destination London --date 2027-02-10 --currency USD --booking
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from app.flight_engine.exceptions import FlightEngineError
from app.flight_engine.models import CabinClass, FlightOffer, FlightSearchRequest, RankingWeights, SortBy, TripType
from app.flight_engine.service import GlobalFlightSearchEngine


def _fmt_duration(minutes: int) -> str:
    h, m = divmod(minutes, 60)
    return f"{h}h {m}m" if h else f"{m}m"


def _print_offer(label: str, offer: FlightOffer) -> None:
    print(f"\n=== {label} ===")
    print(f"Offer ID   : {offer.offer_id}")
    print(f"Airline    : {', '.join(offer.airlines) or offer.airline or 'N/A'}")
    print(f"Flight(s)  : {', '.join(offer.flight_numbers) or 'N/A'}")
    print(f"Route      : {offer.origin_airport} -> {offer.destination_airport} ({offer.stops} stop(s))")
    print(f"Departure  : {offer.departure_datetime_iso or offer.departure_time} ({offer.departure_timezone or 'local'})")
    print(f"Arrival    : {offer.arrival_datetime_iso or offer.arrival_time} ({offer.arrival_timezone or 'local'})")
    print(f"Duration   : {_fmt_duration(offer.total_duration_minutes)}")
    if offer.layovers:
        lay_str = ", ".join(
            f"{l.airport} ({_fmt_duration(l.duration_minutes) if l.duration_minutes else 'N/A'})"
            for l in offer.layovers
        )
        print(f"Layovers   : {lay_str}")
    print(f"Price      : {offer.currency} {offer.price:,.2f} ({offer.cabin_class})")
    if offer.baggage_info:
        print(f"Baggage    : {'; '.join(offer.baggage_info)}")
    if offer.recommendation_reason:
        print(f"Why        : {offer.recommendation_reason}")
    print(f"Has token  : booking={'yes' if offer.booking_token else 'no'}, departure={'yes' if offer.departure_token else 'no'}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Global Flight Search Engine (Google Flights via SerpApi)")
    p.add_argument("--origin", required=False, help="Origin city, airport name, or IATA code")
    p.add_argument("--destination", required=False, help="Destination city, airport name, or IATA code")
    p.add_argument("--date", required=False, help="Departure date (YYYY-MM-DD)")
    p.add_argument("--return-date", default=None, help="Return date (YYYY-MM-DD) for round-trip")
    p.add_argument("--adults", type=int, default=1)
    p.add_argument("--children", type=int, default=0)
    p.add_argument("--cabin", default="economy", choices=[c.value for c in CabinClass])
    p.add_argument("--max-stops", type=int, default=None, choices=[0, 1, 2])
    p.add_argument("--max-budget", type=float, default=None)
    p.add_argument("--currency", default="INR")
    p.add_argument("--dep-from", default=None, help="Earliest local departure time (HH:MM)")
    p.add_argument("--dep-to", default=None, help="Latest local departure time (HH:MM)")
    p.add_argument("--arr-from", default=None, help="Earliest local arrival time (HH:MM)")
    p.add_argument("--arr-to", default=None, help="Latest local arrival time (HH:MM)")
    p.add_argument("--airlines", default=None, help="Comma-separated preferred airlines or IATA codes")
    p.add_argument("--sort", default="best", choices=[s.value for s in SortBy])
    p.add_argument("--price-weight", type=float, default=0.6)
    p.add_argument("--duration-weight", type=float, default=0.4)
    p.add_argument("--limit", type=int, default=10, help="Max ranked flights to display")
    p.add_argument("--booking", action="store_true", help="Fetch booking options for top ranked flight")
    p.add_argument("--booking-index", type=int, default=1, help="1-based flight index for --booking")
    p.add_argument("--json", action="store_true", help="Emit JSON output")
    p.add_argument("--quota", action="store_true", help="Check SerpApi account quota (0 credits) and exit")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    engine = GlobalFlightSearchEngine()
    try:
        if args.quota:
            print(json.dumps(engine.check_account_quota(), indent=2))
            return 0

        if not (args.origin and args.destination and args.date):
            print("Error: --origin, --destination, and --date are required (or use --quota).", file=sys.stderr)
            return 2

        req = FlightSearchRequest(
            origin=args.origin,
            destination=args.destination,
            departure_date=args.date,
            return_date=args.return_date,
            trip_type=TripType.ROUND_TRIP if args.return_date else TripType.ONE_WAY,
            adults=args.adults,
            children=args.children,
            cabin_class=CabinClass(args.cabin),
            max_stops=args.max_stops,
            max_budget=args.max_budget,
            currency=args.currency,
            departure_time_from=args.dep_from,
            departure_time_to=args.dep_to,
            arrival_time_from=args.arr_from,
            arrival_time_to=args.arr_to,
            preferred_airlines=args.airlines.split(",") if args.airlines else [],
            sort_by=SortBy(args.sort),
            ranking_weights=RankingWeights(
                price_weight=args.price_weight,
                duration_weight=args.duration_weight,
            ),
        )
        result = engine.search(req)

        booking_result = None
        if args.booking and result.offers:
            idx = max(1, min(args.booking_index, len(result.offers)))
            booking_result = engine.get_booking_options(
                result.offers[idx - 1],
                request=req,
                fallback_search_url=result.google_flights_url,
            )

        if args.json:
            payload = {
                "search": result.model_dump(mode="json"),
                "booking": booking_result.model_dump(mode="json") if booking_result else None,
                "metrics": engine.get_usage_metrics().model_dump(mode="json"),
            }
            print(json.dumps(payload, indent=2))
            return 0

        print(
            f"Route: {result.resolved_origin.codes} -> {result.resolved_destination.codes} | "
            f"Date: {req.departure_date.isoformat()}"
            + (f" / Return: {req.return_date.isoformat()}" if req.return_date else "")
        )
        print(
            f"Provider offers: {result.total_provider_offers} | "
            f"Matching: {len(result.offers)} | Latency: {result.latency_ms:.1f} ms | "
            f"Cache hit: {result.cache_hit}"
        )
        for warning in result.warnings:
            print(f"[Note] {warning}")

        if not result.offers:
            print(f"\nNo matching flights: {result.empty_reason}")
            return 0

        for offer in result.offers[: args.limit]:
            _print_offer(f"#{offer.rank_position}", offer)

        if result.cheapest:
            _print_offer("CHEAPEST MATCHING OFFER", result.cheapest)
        if result.fastest:
            _print_offer("FASTEST MATCHING OFFER", result.fastest)
        if result.best_overall:
            _print_offer("BEST OVERALL OFFER", result.best_overall)

        print(f"\n[{result.market_disclaimer}]")

        if booking_result:
            print("\n=== BOOKING OPTIONS ===")
            print(f"Itinerary verified : {booking_result.itinerary_verified}")
            print(f"Direct link avail. : {booking_result.direct_booking_available}")
            print(f"Price changed      : {booking_result.price_changed}")
            if booking_result.unavailable_reason:
                print(f"Unavailable reason : {booking_result.unavailable_reason}")
            if booking_result.best_option:
                bo = booking_result.best_option
                print(f"Best partner       : {bo.book_with} ({'Airline' if bo.is_airline else 'OTA'})")
                print(f"Latest price       : {bo.currency} {bo.price}")
                if bo.booking_request:
                    print(f"Request method     : {bo.booking_request.method}")
                    print(f"Booking URL        : {bo.booking_request.url}")
                    if bo.booking_request.post_data:
                        print(f"POST body length   : {len(bo.booking_request.post_data)} bytes (preserved verbatim)")
            if booking_result.fallback_search_url and not booking_result.direct_booking_available:
                print(f"Fallback URL       : {booking_result.fallback_search_url}")

        return 0
    except FlightEngineError as exc:
        print(f"Error [{exc.code}]: {exc.message}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Unexpected error: {exc}", file=sys.stderr)
        return 1
    finally:
        engine.close()


if __name__ == "__main__":
    raise SystemExit(main())
