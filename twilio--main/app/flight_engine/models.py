"""Pydantic v2 models for the global flight discovery engine."""

from __future__ import annotations

import os
import re
from datetime import date, datetime, timezone
from enum import Enum
from typing import Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_TIME_RE = re.compile(r"^(\d{1,2}):(\d{2})$")
_CURRENCY_RE = re.compile(r"^[A-Z]{3}$")
_COUNTRY_CODE_RE = re.compile(r"^[a-z]{2}$")
_LANG_CODE_RE = re.compile(r"^[a-z]{2}(?:-[a-zA-Z]{2})?$")

# Provider maximum total seated passengers supported by Google Flights.
MAX_SEATED_PASSENGERS = 9
DEFAULT_TIMEZONE = "Asia/Kolkata"


def local_today_date(tz_name: str | None = None) -> date:
    """Date according to the same configured timezone used by conversation guards."""
    tz_key = (tz_name or os.getenv("APP_TIMEZONE", DEFAULT_TIMEZONE)).strip() or DEFAULT_TIMEZONE
    try:
        return datetime.now(ZoneInfo(tz_key)).date()
    except (ZoneInfoNotFoundError, ValueError):
        return datetime.now().date()


def _normalize_hhmm(value: str | None) -> str | None:
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None
    match = _TIME_RE.match(text)
    if not match:
        raise ValueError(f"Invalid time format '{value}'. Expected HH:MM (00:00–23:59).")
    hour, minute = int(match.group(1)), int(match.group(2))
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"Invalid time '{value}'. Hours must be 00–23 and minutes 00–59.")
    return f"{hour:02d}:{minute:02d}"


def time_to_minutes(hhmm: str) -> int:
    hour, minute = hhmm.split(":", 1)
    return int(hour) * 60 + int(minute)


class TripType(str, Enum):
    ONE_WAY = "one_way"
    ROUND_TRIP = "round_trip"


class CabinClass(str, Enum):
    ECONOMY = "economy"
    PREMIUM_ECONOMY = "premium_economy"
    BUSINESS = "business"
    FIRST = "first"

    def to_serpapi_code(self) -> str:
        return {
            CabinClass.ECONOMY: "1",
            CabinClass.PREMIUM_ECONOMY: "2",
            CabinClass.BUSINESS: "3",
            CabinClass.FIRST: "4",
        }[self]


class SortBy(str, Enum):
    BEST = "best"
    CHEAPEST = "cheapest"
    FASTEST = "fastest"


class PriceBasis(str, Enum):
    """Explicit fare pricing semantics so LLMs never multiply total fares."""

    TOTAL_ITINERARY = "total_itinerary_price"
    PER_PASSENGER = "per_passenger_price"
    UNKNOWN = "unknown"


class RankingWeights(BaseModel):
    """Configurable weights for 'best overall' ranking (auto-normalized)."""

    model_config = ConfigDict(frozen=True)

    price_weight: float = Field(default=0.6, ge=0.0, allow_inf_nan=False)
    duration_weight: float = Field(default=0.4, ge=0.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _ensure_nonzero_sum(self) -> "RankingWeights":
        if self.price_weight + self.duration_weight <= 0:
            raise ValueError("Ranking weights must sum to a value greater than 0.")
        return self

    def normalized(self) -> tuple[float, float]:
        total = self.price_weight + self.duration_weight
        return self.price_weight / total, self.duration_weight / total


class FlightSearchRequest(BaseModel):
    """Validated dynamic search request for worldwide flight discovery."""

    model_config = ConfigDict(str_strip_whitespace=True)

    origin: str = Field(..., min_length=2, description="Origin city, airport name, or IATA code.")
    destination: str = Field(
        ..., min_length=2, description="Destination city, airport name, or IATA code."
    )
    departure_date: date = Field(..., description="Departure date (YYYY-MM-DD).")
    return_date: date | None = Field(
        default=None, description="Return date (YYYY-MM-DD) for round-trip searches."
    )
    trip_type: TripType | None = Field(
        default=None, description="Trip type: 'one_way' or 'round_trip'."
    )
    adults: int = Field(default=1, ge=1, le=MAX_SEATED_PASSENGERS)
    children: int = Field(default=0, ge=0, le=MAX_SEATED_PASSENGERS - 1)
    infants_in_seat: int = Field(default=0, ge=0, le=MAX_SEATED_PASSENGERS - 1)
    infants_on_lap: int = Field(default=0, ge=0, le=MAX_SEATED_PASSENGERS)
    cabin_class: CabinClass = Field(default=CabinClass.ECONOMY)
    max_stops: int | None = Field(
        default=None,
        ge=0,
        le=2,
        description="Maximum stops allowed: 0 (nonstop), 1, 2, or None (any).",
    )
    max_budget: float | None = Field(
        default=None, gt=0, allow_inf_nan=False, description="Maximum total fare in the selected currency."
    )
    max_budget_exclusive: bool = Field(default=False, description="True for strictly below the budget, false for at or below.")
    max_duration_minutes: int | None = Field(default=None, ge=0, description="Maximum elapsed minutes per flight leg, inclusive.")
    currency: str = Field(
        default="INR", description="3-letter ISO 4217 currency code (default: INR)."
    )
    departure_time_from: str | None = Field(default=None)
    departure_time_to: str | None = Field(default=None)
    arrival_time_from: str | None = Field(default=None)
    arrival_time_to: str | None = Field(default=None)
    return_departure_time_from: str | None = Field(default=None)
    return_departure_time_to: str | None = Field(default=None)
    return_arrival_time_from: str | None = Field(default=None)
    return_arrival_time_to: str | None = Field(default=None)
    preferred_airlines: list[str] = Field(default_factory=list)
    excluded_airlines: list[str] = Field(default_factory=list)
    sort_by: SortBy = Field(default=SortBy.BEST)
    ranking_weights: RankingWeights = Field(default_factory=RankingWeights)
    gl: str | None = Field(default=None, description="Optional 2-letter country code for Google.")
    hl: str = Field(default="en", description="Interface language code (default: en).")
    deep_search: bool = Field(
        default=False,
        description="Request deeper Google Flights results (higher latency, same credit cost).",
    )

    @field_validator(
        "departure_time_from",
        "departure_time_to",
        "arrival_time_from",
        "arrival_time_to",
        "return_departure_time_from",
        "return_departure_time_to",
        "return_arrival_time_from",
        "return_arrival_time_to",
        mode="before",
    )
    @classmethod
    def _validate_times(cls, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("Time values must be strings in HH:MM format.")
        return _normalize_hhmm(value)

    @field_validator("currency", mode="before")
    @classmethod
    def _validate_currency(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("Currency must be a 3-letter ISO 4217 code.")
        code = value.strip().upper()
        if not _CURRENCY_RE.match(code):
            raise ValueError(
                f"Invalid currency '{value}'. Expected a 3-letter ISO code like INR, USD, EUR."
            )
        return code

    @field_validator("gl", mode="before")
    @classmethod
    def _validate_gl(cls, value: Any) -> str | None:
        if value is None:
            return None
        text = str(value).strip().lower()
        if not text:
            return None
        if not _COUNTRY_CODE_RE.match(text):
            raise ValueError(f"Invalid gl country code '{value}'. Expected 2 lowercase letters.")
        return text

    @field_validator("hl", mode="before")
    @classmethod
    def _validate_hl(cls, value: Any) -> str:
        text = str(value or "en").strip().lower()
        if not _LANG_CODE_RE.match(text):
            raise ValueError(f"Invalid hl language code '{value}'. Expected code like 'en'.")
        return text

    @field_validator("preferred_airlines", "excluded_airlines", mode="before")
    @classmethod
    def _clean_airlines(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            parts = [p.strip() for p in value.split(",") if p.strip()]
            return parts
        if not isinstance(value, list):
            raise ValueError("Airlines filter must be a list of airline names or IATA codes.")
        seen: set[str] = set()
        cleaned: list[str] = []
        for item in value:
            text = str(item).strip()
            if text and text.lower() not in seen:
                seen.add(text.lower())
                cleaned.append(text)
        return cleaned

    @model_validator(mode="after")
    def _validate_cross_fields(self) -> "FlightSearchRequest":
        today = local_today_date()
        if (today - self.departure_date).days > 1:
            raise ValueError(
                f"Departure date {self.departure_date.isoformat()} is in the past "
                f"(today is {today.isoformat()})."
            )

        if self.max_budget is None:
            self.max_budget_exclusive = False

        # Infer trip_type when omitted.
        if self.trip_type is None:
            self.trip_type = TripType.ROUND_TRIP if self.return_date else TripType.ONE_WAY

        if self.trip_type == TripType.ROUND_TRIP:
            if self.return_date is None:
                raise ValueError("return_date is required for round_trip searches.")
            if self.return_date < self.departure_date:
                raise ValueError(
                    f"return_date ({self.return_date.isoformat()}) cannot be earlier than "
                    f"departure_date ({self.departure_date.isoformat()})."
                )
        elif self.return_date is not None:
            raise ValueError("return_date must be omitted/null for one_way searches.")

        seated = self.adults + self.children + self.infants_in_seat
        if seated > MAX_SEATED_PASSENGERS:
            raise ValueError(
                f"Total seated passengers ({seated}) exceeds provider limit ({MAX_SEATED_PASSENGERS})."
            )
        if self.infants_on_lap > self.adults:
            raise ValueError(
                f"infants_on_lap ({self.infants_on_lap}) cannot exceed adults ({self.adults})."
            )

        time_pairs = (
            ("departure_time_from", "departure_time_to"),
            ("arrival_time_from", "arrival_time_to"),
            ("return_departure_time_from", "return_departure_time_to"),
            ("return_arrival_time_from", "return_arrival_time_to"),
        )
        for start_name, end_name in time_pairs:
            start_val = getattr(self, start_name)
            end_val = getattr(self, end_name)
            if start_val and end_val and time_to_minutes(start_val) > time_to_minutes(end_val):
                raise ValueError(f"{start_name} ({start_val}) cannot be later than {end_name} ({end_val}).")

        overlap = {a.lower() for a in self.preferred_airlines} & {
            a.lower() for a in self.excluded_airlines
        }
        if overlap:
            raise ValueError(
                f"Airlines cannot be both preferred and excluded: {', '.join(sorted(overlap))}."
            )

        return self


class AirportInfo(BaseModel):
    """Normalized airport metadata from the global airport dataset."""

    model_config = ConfigDict(frozen=True)

    iata: str
    icao: str | None = None
    name: str
    city: str
    country: str
    timezone: str | None = None
    latitude: float | None = None
    longitude: float | None = None


class AirportResolutionResult(BaseModel):
    """Outcome of resolving a user-supplied city, airport name, or IATA code."""

    status: Literal["resolved", "ambiguous", "not_found"]
    query: str
    codes: list[str] = Field(default_factory=list)
    airports: list[AirportInfo] = Field(default_factory=list)
    city: str | None = None
    country: str | None = None
    matched_alias: str | None = None
    clarification_question: str | None = None
    candidates: list[dict[str, Any]] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class FlightSegment(BaseModel):
    """A single flight leg within an itinerary."""

    flight_number: str | None = None
    airline: str | None = None
    airline_code: str | None = None
    airline_logo: str | None = None
    airplane: str | None = None
    travel_class: str | None = None
    legroom: str | None = None
    departure_airport: str
    departure_airport_name: str | None = None
    departure_time: str | None = None
    departure_timezone: str | None = None
    departure_datetime_iso: str | None = None
    arrival_airport: str
    arrival_airport_name: str | None = None
    arrival_time: str | None = None
    arrival_timezone: str | None = None
    arrival_datetime_iso: str | None = None
    duration_minutes: int | None = None
    overnight: bool = False
    often_delayed: bool = False
    extensions: list[str] = Field(default_factory=list)


class LayoverInfo(BaseModel):
    """A connection/layover between two consecutive segments."""

    airport: str
    airport_name: str | None = None
    duration_minutes: int | None = None
    overnight: bool = False


class CarbonEmissions(BaseModel):
    this_flight_grams: int | None = None
    typical_for_route_grams: int | None = None
    difference_percent: int | None = None


class FlightOffer(BaseModel):
    """Normalized flight itinerary returned by Google Flights via SerpApi."""

    offer_id: str
    airline: str | None = None
    airlines: list[str] = Field(default_factory=list)
    flight_numbers: list[str] = Field(default_factory=list)
    origin_airport: str
    destination_airport: str
    departure_time: str | None = None
    departure_timezone: str | None = None
    departure_datetime_iso: str | None = None
    arrival_time: str | None = None
    arrival_timezone: str | None = None
    arrival_datetime_iso: str | None = None
    total_duration_minutes: int
    stops: int
    layovers: list[LayoverInfo] = Field(default_factory=list)
    segments: list[FlightSegment] = Field(default_factory=list)
    price: float
    price_basis: PriceBasis = PriceBasis.TOTAL_ITINERARY
    passenger_count: int = 1
    taxes_and_fees: float | None = None
    currency: str
    cabin_class: str
    trip_type: str | None = None
    baggage_info: list[str] = Field(default_factory=list)
    extensions: list[str] = Field(default_factory=list)
    carbon_emissions: CarbonEmissions | None = None
    departure_token: str | None = None
    booking_token: str | None = None
    is_best_flight: bool = False
    source_bucket: Literal["best_flights", "other_flights"] = "other_flights"
    # Populated when ranked
    rank_position: int | None = None
    rank_score: float | None = None
    recommendation_reason: str | None = None

    @property
    def departure_time_local_hhmm(self) -> str | None:
        if not self.departure_time:
            return None
        match = re.search(r"(\d{2}:\d{2})", self.departure_time)
        return match.group(1) if match else None

    @property
    def arrival_time_local_hhmm(self) -> str | None:
        if not self.arrival_time:
            return None
        match = re.search(r"(\d{2}:\d{2})", self.arrival_time)
        return match.group(1) if match else None


class PriceInsights(BaseModel):
    lowest_price: float | None = None
    price_level: str | None = None
    typical_price_range: list[float] = Field(default_factory=list)


class FlightSearchResult(BaseModel):
    """Complete result of a flight search including pool, filtered/ranked offers, and diagnostics."""

    request: FlightSearchRequest
    resolved_origin: AirportResolutionResult
    resolved_destination: AirportResolutionResult
    total_provider_offers: int = 0
    dropped_incomplete_offers: int = 0
    deduplicated_offers: int = 0
    unfiltered_offers: list[FlightOffer] = Field(default_factory=list)
    offers: list[FlightOffer] = Field(default_factory=list)
    cheapest: FlightOffer | None = None
    fastest: FlightOffer | None = None
    best_overall: FlightOffer | None = None
    price_insights: PriceInsights | None = None
    empty_reason: str | None = None
    market_disclaimer: str = (
        "Rankings reflect matching offers returned by the provider (Google Flights via SerpApi), "
        "not necessarily every fare available in the entire market."
    )
    google_flights_url: str | None = None
    search_id: str | None = None
    provider_params_key: str | None = None
    provider_constraints_sent: dict[str, Any] = Field(default_factory=dict)
    cache_hit: bool = False
    coalesced: bool = False
    latency_ms: float = 0.0
    fetched_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    is_return_leg: bool = False
    selected_outbound_offer_id: str | None = None
    warnings: list[str] = Field(default_factory=list)


class BookingRequestSpec(BaseModel):
    """Provider-supplied booking link/request payload (never modified or fabricated)."""

    method: Literal["GET", "POST"]
    url: str
    post_data: str | None = None
    content_type: str | None = None
    note: str | None = None


class BookingOption(BaseModel):
    """Single airline or OTA booking option returned for a pinned itinerary."""

    book_with: str
    is_airline: bool = False
    separate_tickets: bool = False
    option_title: str | None = None
    price: float | None = None
    price_basis: PriceBasis = PriceBasis.TOTAL_ITINERARY
    passenger_count: int = 1
    currency: str | None = None
    local_prices: list[dict[str, Any]] = Field(default_factory=list)
    marketed_as: list[str] = Field(default_factory=list)
    baggage_prices: list[str] = Field(default_factory=list)
    extensions: list[str] = Field(default_factory=list)
    booking_phone: str | None = None
    airline_logos: list[str] = Field(default_factory=list)
    booking_request: BookingRequestSpec | None = None
    leg_booking_requests: dict[str, BookingRequestSpec] = Field(default_factory=dict)


class BookingOptionsResult(BaseModel):
    """Verified booking options for a selected FlightOffer."""

    offer_id: str
    booking_token_present: bool
    booking_options: list[BookingOption] = Field(default_factory=list)
    best_option: BookingOption | None = None
    direct_booking_available: bool = False
    itinerary_verified: bool = False
    verification_notes: list[str] = Field(default_factory=list)
    original_price: float | None = None
    latest_price: float | None = None
    price_basis: PriceBasis = PriceBasis.TOTAL_ITINERARY
    passenger_count: int = 1
    price_changed: bool = False
    price_difference: float | None = None
    currency: str | None = None
    price_insights: PriceInsights | None = None
    fallback_search_url: str | None = None
    unavailable_reason: str | None = None
    cache_hit: bool = False
    latency_ms: float = 0.0
    fetched_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ApiUsageMetrics(BaseModel):
    """Sanitized runtime API telemetry (never contains credentials)."""

    total_provider_calls: int = 0
    search_calls: int = 0
    return_leg_calls: int = 0
    booking_option_calls: int = 0
    account_check_calls: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    cache_hits: int = 0
    search_cache_misses: int = 0
    coalesced_requests: int = 0
    retries: int = 0
    errors: int = 0
    rate_limit_errors: int = 0
    timeout_errors: int = 0
    quota_errors: int = 0
    auth_errors: int = 0
    network_errors: int = 0
    total_latency_ms: float = 0.0
    last_latency_ms: float = 0.0

    @property
    def avg_latency_ms(self) -> float:
        if self.total_provider_calls == 0:
            return 0.0
        return round(self.total_latency_ms / self.total_provider_calls, 2)
