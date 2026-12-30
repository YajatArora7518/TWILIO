"""Optimized SerpApi Google Flights client with caching, coalescing, retries, and telemetry."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import os
import random
import threading
import time
from collections import OrderedDict, deque
from datetime import datetime, timezone
from typing import Any, Callable

import aiohttp
import requests
from dotenv import load_dotenv

from app.flight_engine.exceptions import (
    AuthenticationError,
    BookingTokenError,
    NetworkError,
    ProviderError,
    QuotaExhaustedError,
    RateLimitError,
    RequestTimeoutError,
)
from app.flight_engine.models import (
    ApiUsageMetrics,
    FlightSearchRequest,
    TripType,
    time_to_minutes,
)
from app.flight_engine.security import redact_secrets

load_dotenv()

SERPAPI_BASE_URL = "https://serpapi.com"
SERPAPI_SEARCH_PATH = "/search.json"
SERPAPI_ACCOUNT_PATH = "/account.json"

_NO_RESULTS_MARKERS = (
    "hasn't returned any results",
    "has not returned any results",
    "no results found",
    "didn't return any results",
)
_AUTH_MARKERS = ("invalid api key", "missing api key", "api key is required", "unauthorized")
_QUOTA_MARKERS = (
    "run out of searches",
    "exceeded your",
    "insufficient credits",
    "quota",
    "no searches left",
    "monthly search limit",
)
_RATE_LIMIT_MARKERS = ("too many requests", "rate limit", "throughput")
_TOKEN_MARKERS = ("booking_token", "departure_token", "invalid token", "expired token", "token")


def _hour_window_param(
    dep_from: str | None,
    dep_to: str | None,
    arr_from: str | None,
    arr_to: str | None,
) -> str | None:
    """Build SerpApi `outbound_times`/`return_times` hour range string.

    Provider accepts 2 ints (dep_start_hr, dep_end_hr) or 4 ints
    (dep_start_hr, dep_end_hr, arr_start_hr, arr_end_hr), each 0..23.
    Because hours are coarse, exact minute filtering is still enforced locally.
    """
    if not any((dep_from, dep_to, arr_from, arr_to)):
        return None
    d_start = int(dep_from.split(":")[0]) if dep_from else 0
    d_end = int(dep_to.split(":")[0]) if dep_to else 23
    # Include the hour containing minute > 0 cleanly (capped at 23).
    if dep_to and time_to_minutes(dep_to) % 60 > 0:
        d_end = min(23, d_end + 1)
    if not arr_from and not arr_to:
        return f"{d_start},{d_end}"
    a_start = int(arr_from.split(":")[0]) if arr_from else 0
    a_end = int(arr_to.split(":")[0]) if arr_to else 23
    if arr_to and time_to_minutes(arr_to) % 60 > 0:
        a_end = min(23, a_end + 1)
    return f"{d_start},{d_end},{a_start},{a_end}"


def _serpapi_stops_code(max_stops: int | None) -> str | None:
    if max_stops is None:
        return None
    # SerpApi: 0=any, 1=nonstop only, 2=1 stop or fewer, 3=2 stops or fewer.
    return {0: "1", 1: "2", 2: "3"}.get(max_stops)


def mask_api_key(api_key: str | None) -> str | None:
    """Return a non-reversible masked preview of an API key (never exposes raw secret)."""
    cleaned = (api_key or "").strip()
    if not cleaned:
        return None
    if len(cleaned) <= 8:
        return "****"
    return f"{cleaned[:4]}...{cleaned[-4:]}"


def _sanitize_account_payload(data: dict[str, Any], latency_ms: float) -> dict[str, Any]:
    """Map only safe, non-sensitive official SerpApi Account API fields."""
    # Strictly exclude api_key, account_email, account_id, or any unknown private fields.
    return {
        "account_status": data.get("account_status"),
        "plan_id": data.get("plan_id"),
        "plan_name": data.get("plan_name"),
        "plan_monthly_price": data.get("plan_monthly_price"),
        "plan_renewal_date": data.get("plan_renewal_date"),
        "searches_per_month": data.get("searches_per_month"),
        "plan_searches_left": data.get("plan_searches_left"),
        "extra_credits": data.get("extra_credits"),
        "total_searches_left": data.get("total_searches_left"),
        "this_month_usage": data.get("this_month_usage"),
        "this_hour_searches": data.get("this_hour_searches"),
        "last_hour_searches": data.get("last_hour_searches"),
        "account_rate_limit_per_hour": data.get("account_rate_limit_per_hour"),
        "latency_ms": latency_ms,
    }


def _extract_activity_meta(kind: str, params: dict[str, Any]) -> dict[str, Any]:
    """Extract only safe, non-PII flight route metadata for analytics logs."""
    return {
        "kind": kind,
        "origin": str(params.get("departure_id") or "")[:32] or None,
        "destination": str(params.get("arrival_id") or "")[:32] or None,
        "date": str(params.get("outbound_date") or "")[:16] or None,
        "trip_type": "round_trip" if str(params.get("type") or "") == "1" else ("one_way" if str(params.get("type") or "") == "2" else None),
    }


def _canonical_cache_key(params: dict[str, Any]) -> str:
    """Hash canonical request parameters (excluding credentials) for caching & coalescing."""
    safe = {k: v for k, v in params.items() if k.lower() != "api_key" and v is not None}
    payload = json.dumps(safe, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_search_params(
    request: FlightSearchRequest,
    *,
    departure_ids: list[str],
    arrival_ids: list[str],
    departure_token: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build validated SerpApi Google Flights search parameters.

    Returns (params, provider_constraints_sent).
    """
    params: dict[str, Any] = {
        "engine": "google_flights",
        "departure_id": ",".join(departure_ids),
        "arrival_id": ",".join(arrival_ids),
        "outbound_date": request.departure_date.isoformat(),
        "currency": request.currency,
        "hl": request.hl,
        "type": "1" if request.trip_type == TripType.ROUND_TRIP else "2",
        "travel_class": request.cabin_class.to_serpapi_code(),
        "adults": str(request.adults),
    }

    if request.children > 0:
        params["children"] = str(request.children)
    if request.infants_in_seat > 0:
        params["infants_in_seat"] = str(request.infants_in_seat)
    if request.infants_on_lap > 0:
        params["infants_on_lap"] = str(request.infants_on_lap)
    if request.trip_type == TripType.ROUND_TRIP and request.return_date:
        params["return_date"] = request.return_date.isoformat()
    if request.gl:
        params["gl"] = request.gl
    if request.deep_search:
        params["deep_search"] = "true"

    constraints_sent: dict[str, Any] = {
        "max_stops": None,
        "max_budget": None,
        "outbound_times": None,
        "return_times": None,
        "include_airlines": None,
        "exclude_airlines": None,
    }

    if departure_token:
        # Per SerpApi docs, outbound_times/return_times cannot be sent with departure_token.
        params["departure_token"] = departure_token
        return params, constraints_sent

    stops_code = _serpapi_stops_code(request.max_stops)
    if stops_code is not None:
        params["stops"] = stops_code
        constraints_sent["max_stops"] = request.max_stops

    if request.max_budget is not None:
        params["max_price"] = str(int(request.max_budget)) if float(request.max_budget).is_integer() else str(round(request.max_budget, 2))
        constraints_sent["max_budget"] = float(request.max_budget)

    outbound_times = _hour_window_param(
        request.departure_time_from,
        request.departure_time_to,
        request.arrival_time_from,
        request.arrival_time_to,
    )
    if outbound_times:
        params["outbound_times"] = outbound_times
        constraints_sent["outbound_times"] = outbound_times

    if request.trip_type == TripType.ROUND_TRIP:
        return_times = _hour_window_param(
            request.return_departure_time_from,
            request.return_departure_time_to,
            request.return_arrival_time_from,
            request.return_arrival_time_to,
        )
        if return_times:
            params["return_times"] = return_times
            constraints_sent["return_times"] = return_times

    # Send airline code filters upstream ONLY when all values are 2-char IATA codes
    # or uppercase alliance codes (STAR_ALLIANCE, SKYTEAM, ONEWORLD).
    # Free-form airline names are filtered locally to avoid provider validation errors.
    valid_alliances = {"STAR_ALLIANCE", "SKYTEAM", "ONEWORLD"}

    def _provider_airline_codes(values: list[str]) -> list[str] | None:
        if not values:
            return None
        codes: list[str] = []
        for v in values:
            up = v.strip().upper()
            if (len(up) == 2 and up.isalnum()) or up in valid_alliances:
                codes.append(up)
            else:
                return None
        return codes or None

    inc_codes = _provider_airline_codes(request.preferred_airlines)
    exc_codes = _provider_airline_codes(request.excluded_airlines)
    if inc_codes:
        params["include_airlines"] = ",".join(inc_codes)
        constraints_sent["include_airlines"] = inc_codes
    if exc_codes:
        params["exclude_airlines"] = ",".join(exc_codes)
        constraints_sent["exclude_airlines"] = exc_codes

    return params, constraints_sent


def build_booking_options_params(
    booking_token: str,
    *,
    request: FlightSearchRequest | None = None,
    departure_ids: list[str] | None = None,
    arrival_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Build official SerpApi Google Flights Booking Options API parameters."""
    params: dict[str, Any] = {
        "engine": "google_flights",
        "booking_token": booking_token,
    }
    if request is not None:
        params["currency"] = request.currency
        params["hl"] = request.hl
        params["type"] = "1" if request.trip_type == TripType.ROUND_TRIP else "2"
        params["outbound_date"] = request.departure_date.isoformat()
        params["adults"] = str(request.adults)
        if request.children > 0:
            params["children"] = str(request.children)
        if request.infants_in_seat > 0:
            params["infants_in_seat"] = str(request.infants_in_seat)
        if request.infants_on_lap > 0:
            params["infants_on_lap"] = str(request.infants_on_lap)
        if request.trip_type == TripType.ROUND_TRIP and request.return_date:
            params["return_date"] = request.return_date.isoformat()
        if request.gl:
            params["gl"] = request.gl
        params["travel_class"] = request.cabin_class.to_serpapi_code()
    if departure_ids:
        params["departure_id"] = ",".join(departure_ids)
    if arrival_ids:
        params["arrival_id"] = ",".join(arrival_ids)
    return params


class _TTLCache:
    """Thread-safe bounded LRU cache with per-entry TTL."""

    def __init__(self, max_size: int = 128) -> None:
        self._max_size = max_size
        self._store: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> dict[str, Any] | None:
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if now >= expires_at:
                del self._store[key]
                return None
            self._store.move_to_end(key)
            return copy.deepcopy(value)

    def set(self, key: str, value: dict[str, Any], ttl_seconds: float) -> None:
        if ttl_seconds <= 0:
            return
        expires_at = time.monotonic() + ttl_seconds
        with self._lock:
            self._store[key] = (expires_at, copy.deepcopy(value))
            self._store.move_to_end(key)
            while len(self._store) > self._max_size:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()


class _InflightCoalescer:
    """Coalesces duplicate concurrent synchronous requests sharing the same cache key."""

    def __init__(self, max_results: int = 256) -> None:
        self._lock = threading.Lock()
        self._events: dict[str, threading.Event] = {}
        self._results: OrderedDict[str, tuple[dict[str, Any] | None, BaseException | None]] = OrderedDict()
        self._max_results = max(16, int(max_results))

    def acquire(self, key: str) -> tuple[bool, threading.Event]:
        with self._lock:
            existing = self._events.get(key)
            if existing is not None:
                return False, existing
            ev = threading.Event()
            self._events[key] = ev
            return True, ev

    def finish(
        self,
        key: str,
        result: dict[str, Any] | None = None,
        error: BaseException | None = None,
    ) -> None:
        with self._lock:
            self._results[key] = (result, error)
            self._results.move_to_end(key)
            while len(self._results) > self._max_results:
                self._results.popitem(last=False)
            ev = self._events.pop(key, None)
            if ev is not None:
                ev.set()

    def get_result(self, key: str) -> tuple[dict[str, Any] | None, BaseException | None]:
        with self._lock:
            return self._results.get(key, (None, None))


class SerpApiFlightClient:
    """Reusable, credit-conscious client for SerpApi's Google Flights API.

    Supports both synchronous (`requests.Session`) and asynchronous (`aiohttp.ClientSession`)
    execution, with injectable `sync_transport` / `async_transport` hooks for deterministic testing.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        timeout_seconds: float = 20.0,
        max_retries: int = 2,
        backoff_base_seconds: float = 0.5,
        search_cache_ttl_seconds: float = 300.0,
        booking_cache_ttl_seconds: float = 120.0,
        min_request_interval_seconds: float = 0.1,
        max_cache_entries: int = 128,
        sync_transport: Callable[[str, dict[str, Any], float], tuple[int, dict[str, Any]]] | None = None,
        async_transport: Callable[[str, dict[str, Any], float], Any] | None = None,
    ) -> None:
        self._api_key = (api_key if api_key is not None else os.getenv("SERPAPI_API_KEY", "")).strip()
        self._timeout = max(1.0, float(timeout_seconds))
        self._max_retries = max(0, int(max_retries))
        self._backoff_base = max(0.05, float(backoff_base_seconds))
        self._search_ttl = max(0.0, float(search_cache_ttl_seconds))
        self._booking_ttl = max(0.0, float(booking_cache_ttl_seconds))
        self._min_interval = max(0.0, float(min_request_interval_seconds))
        self._sync_transport = sync_transport
        self._async_transport = async_transport

        self._session = requests.Session()
        self._session.headers.update({"User-Agent": "global-flight-search-engine/1.0"})
        self._async_session: aiohttp.ClientSession | None = None

        self._cache = _TTLCache(max_size=max_cache_entries)
        self._sync_coalescer = _InflightCoalescer()
        self._async_inflight: dict[str, asyncio.Future[dict[str, Any]]] = {}

        self._rate_lock = threading.Lock()
        self._last_request_ts = 0.0

        self._metrics_lock = threading.Lock()
        self._metrics = ApiUsageMetrics()
        self._flight_latencies_ms: deque[float] = deque(maxlen=200)
        self._last_flight_latency_ms: float = 0.0
        self._recent_activity: deque[dict[str, Any]] = deque(maxlen=50)

    @property
    def has_api_key(self) -> bool:
        return bool(self._api_key)

    @property
    def masked_api_key(self) -> str | None:
        return mask_api_key(self._api_key)

    def get_metrics(self) -> ApiUsageMetrics:
        with self._metrics_lock:
            return self._metrics.model_copy()

    def _record_activity(
        self,
        *,
        kind: str,
        params: dict[str, Any],
        status: str,
        cache_hit: bool = False,
        coalesced: bool = False,
        latency_ms: float = 0.0,
        error_type: str | None = None,
    ) -> None:
        if kind == "account":
            return
        meta = _extract_activity_meta(kind, params)
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **meta,
            "status": status,
            "cache_hit": cache_hit,
            "coalesced": coalesced,
            "latency_ms": round(latency_ms, 2),
            "error_type": error_type,
        }
        with self._metrics_lock:
            self._recent_activity.appendleft(entry)
            if not cache_hit and not coalesced and latency_ms > 0:
                rounded_lat = round(latency_ms, 2)
                self._flight_latencies_ms.append(rounded_lat)
                self._last_flight_latency_ms = rounded_lat

    def _record_error_bucket(self, exc: BaseException) -> str:
        with self._metrics_lock:
            self._metrics.errors += 1
            self._metrics.failed_requests += 1
            if isinstance(exc, RateLimitError):
                self._metrics.rate_limit_errors += 1
                return "rate_limit"
            if isinstance(exc, RequestTimeoutError):
                self._metrics.timeout_errors += 1
                return "timeout"
            if isinstance(exc, QuotaExhaustedError):
                self._metrics.quota_errors += 1
                return "quota_exhausted"
            if isinstance(exc, AuthenticationError):
                self._metrics.auth_errors += 1
                return "auth_error"
            if isinstance(exc, NetworkError):
                self._metrics.network_errors += 1
                return "network_error"
            if isinstance(exc, BookingTokenError):
                return "booking_token_error"
            return "provider_error"

    def get_analytics_snapshot(self) -> dict[str, Any]:
        """Return project-specific locally measured flight search analytics (no secrets/PII)."""
        with self._metrics_lock:
            m = self._metrics.model_copy()
            lats = sorted(self._flight_latencies_ms)
            recent = list(self._recent_activity)

        total_flight_ops = m.search_calls + m.return_leg_calls + m.booking_option_calls
        total_requests_incl_cache = total_flight_ops + m.cache_hits + m.coalesced_requests
        cache_denom = m.cache_hits + m.search_cache_misses
        hit_pct = round((m.cache_hits / cache_denom) * 100.0, 1) if cache_denom > 0 else 0.0
        avg_lat = round(sum(lats) / len(lats), 1) if lats else 0.0
        p95_lat = round(lats[int(0.95 * (len(lats) - 1))], 1) if lats else 0.0
        return {
            "source": "local_runtime_metrics",
            "total_flight_requests": total_requests_incl_cache,
            "live_provider_requests": total_flight_ops,
            "search_calls": m.search_calls,
            "return_leg_calls": m.return_leg_calls,
            "booking_option_calls": m.booking_option_calls,
            "successful_requests": m.successful_requests,
            "failed_requests": m.failed_requests,
            "avg_latency_ms": avg_lat,
            "p95_latency_ms": p95_lat,
            "last_latency_ms": self._last_flight_latency_ms,
            "cache_hits": m.cache_hits,
            "cache_misses": m.search_cache_misses,
            "cache_hit_pct": hit_pct,
            "coalesced_requests": m.coalesced_requests,
            "retries": m.retries,
            "rate_limit_errors": m.rate_limit_errors,
            "timeout_errors": m.timeout_errors,
            "quota_errors": m.quota_errors,
            "auth_errors": m.auth_errors,
            "network_errors": m.network_errors,
            "estimated_credits_saved": m.cache_hits + m.coalesced_requests,
            "recent_activity": recent,
        }

    def clear_cache(self) -> None:
        self._cache.clear()

    def close(self) -> None:
        self._session.close()

    async def aclose(self) -> None:
        if self._async_session and not self._async_session.closed:
            await self._async_session.close()
        self._async_session = None

    def _require_api_key(self) -> str:
        if not self._api_key:
            raise AuthenticationError(
                "SERPAPI_API_KEY is not configured. Set it in your environment or .env file."
            )
        return self._api_key

    def _secrets(self) -> tuple[str, ...]:
        return (self._api_key,) if self._api_key else ()

    def _record_call(self, kind: str, latency_ms: float) -> None:
        with self._metrics_lock:
            self._metrics.total_provider_calls += 1
            if kind == "search":
                self._metrics.search_calls += 1
            elif kind == "return_leg":
                self._metrics.return_leg_calls += 1
            elif kind == "booking":
                self._metrics.booking_option_calls += 1
            elif kind == "account":
                self._metrics.account_check_calls += 1
            self._metrics.total_latency_ms += latency_ms
            self._metrics.last_latency_ms = round(latency_ms, 2)

    def _inc_metric(self, name: str) -> None:
        with self._metrics_lock:
            setattr(self._metrics, name, getattr(self._metrics, name) + 1)

    def _respect_rate_limit_sync(self) -> None:
        if self._min_interval <= 0:
            return
        with self._rate_lock:
            elapsed = time.monotonic() - self._last_request_ts
            wait = self._min_interval - elapsed
            if wait > 0:
                time.sleep(wait)
            self._last_request_ts = time.monotonic()

    async def _respect_rate_limit_async(self) -> None:
        if self._min_interval <= 0:
            return
        with self._rate_lock:
            elapsed = time.monotonic() - self._last_request_ts
            wait = self._min_interval - elapsed
            if wait <= 0:
                self._last_request_ts = time.monotonic()
                return
            self._last_request_ts = time.monotonic() + wait
        await asyncio.sleep(wait)

    def _classify_response(
        self,
        status_code: int,
        payload: dict[str, Any],
        *,
        is_booking: bool = False,
    ) -> dict[str, Any]:
        error_msg = payload.get("error")
        if status_code == 200 and not error_msg:
            return payload

        msg_text = redact_secrets(str(error_msg or f"HTTP {status_code}"), self._secrets())
        lowered = msg_text.lower()

        # Google Flights returns an error string when zero itineraries exist; treat as clean empty result.
        if status_code == 200 and any(m in lowered for m in _NO_RESULTS_MARKERS):
            return {"best_flights": [], "other_flights": [], "_no_results_message": msg_text}

        if status_code in (401, 403) or any(m in lowered for m in _AUTH_MARKERS):
            raise AuthenticationError(
                f"SerpApi authentication failed: {msg_text}",
                extra_secrets=self._secrets(),
            )
        if any(m in lowered for m in _QUOTA_MARKERS):
            raise QuotaExhaustedError(
                f"SerpApi quota exhausted: {msg_text}",
                extra_secrets=self._secrets(),
            )
        if status_code == 429 or any(m in lowered for m in _RATE_LIMIT_MARKERS):
            raise RateLimitError(
                f"SerpApi rate limit reached: {msg_text}",
                extra_secrets=self._secrets(),
            )
        if is_booking and any(m in lowered for m in _TOKEN_MARKERS):
            raise BookingTokenError(
                f"Booking token is invalid or expired: {msg_text}",
                extra_secrets=self._secrets(),
            )
        raise ProviderError(
            f"SerpApi error (HTTP {status_code}): {msg_text}",
            extra_secrets=self._secrets(),
        )

    def _is_retryable(self, status_code: int | None, exc: BaseException | None) -> bool:
        if isinstance(exc, (RequestTimeoutError, NetworkError, RateLimitError)):
            return True
        if status_code is not None and (status_code == 429 or 500 <= status_code < 600):
            return True
        return False

    def _backoff_delay(self, attempt: int) -> float:
        return self._backoff_base * (2 ** attempt) + random.uniform(0.0, 0.15)

    def _raw_get_sync(self, path: str, params: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if self._sync_transport is not None:
            return self._sync_transport(path, dict(params), self._timeout)
        url = f"{SERPAPI_BASE_URL}{path}"
        try:
            resp = self._session.get(url, params=params, timeout=self._timeout)
        except requests.exceptions.Timeout as exc:
            raise RequestTimeoutError(
                f"SerpApi request timed out after {self._timeout}s.",
                extra_secrets=self._secrets(),
            ) from exc
        except requests.exceptions.RequestException as exc:
            raise NetworkError(
                f"Network error contacting SerpApi: {exc}",
                extra_secrets=self._secrets(),
            ) from exc

        try:
            data = resp.json()
        except ValueError as exc:
            raise ProviderError(
                f"SerpApi returned non-JSON response (HTTP {resp.status_code}).",
                extra_secrets=self._secrets(),
            ) from exc
        if not isinstance(data, dict):
            raise ProviderError("SerpApi returned unexpected JSON payload format.")
        return resp.status_code, data

    async def _raw_get_async(self, path: str, params: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if self._async_transport is not None:
            return await self._async_transport(path, dict(params), self._timeout)
        if self._async_session is None or self._async_session.closed:
            timeout = aiohttp.ClientTimeout(total=self._timeout)
            self._async_session = aiohttp.ClientSession(
                timeout=timeout,
                headers={"User-Agent": "global-flight-search-engine/1.0"},
            )
        url = f"{SERPAPI_BASE_URL}{path}"
        try:
            async with self._async_session.get(url, params=params) as resp:
                status = resp.status
                try:
                    data = await resp.json()
                except Exception as exc:
                    raise ProviderError(
                        f"SerpApi returned non-JSON response (HTTP {status}).",
                        extra_secrets=self._secrets(),
                    ) from exc
                if not isinstance(data, dict):
                    raise ProviderError("SerpApi returned unexpected JSON payload format.")
                return status, data
        except asyncio.TimeoutError as exc:
            raise RequestTimeoutError(
                f"SerpApi async request timed out after {self._timeout}s.",
                extra_secrets=self._secrets(),
            ) from exc
        except aiohttp.ClientError as exc:
            raise NetworkError(
                f"Async network error contacting SerpApi: {exc}",
                extra_secrets=self._secrets(),
            ) from exc

    def _execute_sync(
        self,
        path: str,
        params: dict[str, Any],
        *,
        kind: str,
        ttl_seconds: float,
        force_refresh: bool = False,
        is_booking: bool = False,
    ) -> tuple[dict[str, Any], str, bool, bool, float]:
        """Returns (payload, cache_key, cache_hit, coalesced, latency_ms)."""
        cache_key = _canonical_cache_key(params)
        if not force_refresh and ttl_seconds > 0:
            cached = self._cache.get(cache_key)
            if cached is not None:
                self._inc_metric("cache_hits")
                self._record_activity(kind=kind, params=params, status="ok", cache_hit=True)
                return cached, cache_key, True, False, 0.0

        api_key = self._require_api_key()
        is_owner, event = self._sync_coalescer.acquire(cache_key)
        if not is_owner:
            event.wait(timeout=self._timeout * (self._max_retries + 2))
            self._inc_metric("coalesced_requests")
            result, err = self._sync_coalescer.get_result(cache_key)
            if err is not None:
                raise err
            if result is not None:
                self._record_activity(kind=kind, params=params, status="ok", coalesced=True)
                return result, cache_key, False, True, 0.0
            raise RequestTimeoutError("Timed out waiting for coalesced in-flight request.")

        if kind != "account":
            self._inc_metric("search_cache_misses")
        full_params = dict(params)
        full_params["api_key"] = api_key
        t0 = time.perf_counter()
        last_exc: BaseException | None = None

        try:
            for attempt in range(self._max_retries + 1):
                try:
                    self._respect_rate_limit_sync()
                    status, raw = self._raw_get_sync(path, full_params)
                    if status == 429 or (500 <= status < 600):
                        try:
                            self._classify_response(status, raw, is_booking=is_booking)
                        except (RateLimitError, ProviderError) as classified:
                            last_exc = classified
                            if attempt < self._max_retries and self._is_retryable(status, classified):
                                self._inc_metric("retries")
                                time.sleep(self._backoff_delay(attempt))
                                continue
                            raise
                    classified_payload = self._classify_response(status, raw, is_booking=is_booking)
                    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    self._record_call(kind, latency_ms)
                    if kind != "account":
                        self._inc_metric("successful_requests")
                    self._record_activity(
                        kind=kind,
                        params=params,
                        status="no_results" if classified_payload.get("_no_results_message") else "ok",
                        latency_ms=latency_ms,
                    )
                    if ttl_seconds > 0:
                        self._cache.set(cache_key, classified_payload, ttl_seconds)
                    self._sync_coalescer.finish(cache_key, result=classified_payload)
                    return classified_payload, cache_key, False, False, latency_ms
                except (RequestTimeoutError, NetworkError, RateLimitError) as exc:
                    last_exc = exc
                    if attempt < self._max_retries:
                        self._inc_metric("retries")
                        time.sleep(self._backoff_delay(attempt))
                        continue
                    err_tag = self._record_error_bucket(exc)
                    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    self._record_activity(kind=kind, params=params, status=err_tag, latency_ms=latency_ms, error_type=type(exc).__name__)
                    raise
                except Exception as exc:
                    err_tag = self._record_error_bucket(exc)
                    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    self._record_activity(kind=kind, params=params, status=err_tag, latency_ms=latency_ms, error_type=type(exc).__name__)
                    last_exc = exc
                    raise

            assert last_exc is not None
            raise last_exc
        except BaseException as exc:
            self._sync_coalescer.finish(cache_key, error=exc)
            raise

    async def _execute_async(
        self,
        path: str,
        params: dict[str, Any],
        *,
        kind: str,
        ttl_seconds: float,
        force_refresh: bool = False,
        is_booking: bool = False,
    ) -> tuple[dict[str, Any], str, bool, bool, float]:
        cache_key = _canonical_cache_key(params)
        if not force_refresh and ttl_seconds > 0:
            cached = self._cache.get(cache_key)
            if cached is not None:
                self._inc_metric("cache_hits")
                self._record_activity(kind=kind, params=params, status="ok", cache_hit=True)
                return cached, cache_key, True, False, 0.0

        api_key = self._require_api_key()
        existing_fut = self._async_inflight.get(cache_key)
        if existing_fut is not None:
            self._inc_metric("coalesced_requests")
            payload = await asyncio.shield(existing_fut)
            self._record_activity(kind=kind, params=params, status="ok", coalesced=True)
            return payload, cache_key, False, True, 0.0

        if kind != "account":
            self._inc_metric("search_cache_misses")
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._async_inflight[cache_key] = fut

        full_params = dict(params)
        full_params["api_key"] = api_key
        t0 = time.perf_counter()

        try:
            for attempt in range(self._max_retries + 1):
                try:
                    await self._respect_rate_limit_async()
                    status, raw = await self._raw_get_async(path, full_params)
                    if status == 429 or (500 <= status < 600):
                        try:
                            self._classify_response(status, raw, is_booking=is_booking)
                        except (RateLimitError, ProviderError) as classified:
                            if attempt < self._max_retries and self._is_retryable(status, classified):
                                self._inc_metric("retries")
                                await asyncio.sleep(self._backoff_delay(attempt))
                                continue
                            raise
                    classified_payload = self._classify_response(status, raw, is_booking=is_booking)
                    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    self._record_call(kind, latency_ms)
                    if kind != "account":
                        self._inc_metric("successful_requests")
                    self._record_activity(
                        kind=kind,
                        params=params,
                        status="no_results" if classified_payload.get("_no_results_message") else "ok",
                        latency_ms=latency_ms,
                    )
                    if ttl_seconds > 0:
                        self._cache.set(cache_key, classified_payload, ttl_seconds)
                    fut.set_result(classified_payload)
                    return classified_payload, cache_key, False, False, latency_ms
                except (RequestTimeoutError, NetworkError, RateLimitError) as exc:
                    if attempt < self._max_retries:
                        self._inc_metric("retries")
                        await asyncio.sleep(self._backoff_delay(attempt))
                        continue
                    err_tag = self._record_error_bucket(exc)
                    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    self._record_activity(kind=kind, params=params, status=err_tag, latency_ms=latency_ms, error_type=type(exc).__name__)
                    raise
                except Exception as exc:
                    err_tag = self._record_error_bucket(exc)
                    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    self._record_activity(kind=kind, params=params, status=err_tag, latency_ms=latency_ms, error_type=type(exc).__name__)
                    raise
        except BaseException as exc:
            if not fut.done():
                fut.set_exception(exc)
            raise
        finally:
            self._async_inflight.pop(cache_key, None)

        raise ProviderError("Exhausted retries without response.")

    def search_flights(
        self,
        params: dict[str, Any],
        *,
        is_return_leg: bool = False,
        force_refresh: bool = False,
    ) -> tuple[dict[str, Any], str, bool, bool, float]:
        return self._execute_sync(
            SERPAPI_SEARCH_PATH,
            params,
            kind="return_leg" if is_return_leg else "search",
            ttl_seconds=self._search_ttl,
            force_refresh=force_refresh,
        )

    async def asearch_flights(
        self,
        params: dict[str, Any],
        *,
        is_return_leg: bool = False,
        force_refresh: bool = False,
    ) -> tuple[dict[str, Any], str, bool, bool, float]:
        return await self._execute_async(
            SERPAPI_SEARCH_PATH,
            params,
            kind="return_leg" if is_return_leg else "search",
            ttl_seconds=self._search_ttl,
            force_refresh=force_refresh,
        )

    def fetch_booking_options(
        self,
        params: dict[str, Any],
        *,
        force_refresh: bool = False,
    ) -> tuple[dict[str, Any], str, bool, bool, float]:
        return self._execute_sync(
            SERPAPI_SEARCH_PATH,
            params,
            kind="booking",
            ttl_seconds=self._booking_ttl,
            force_refresh=force_refresh,
            is_booking=True,
        )

    async def afetch_booking_options(
        self,
        params: dict[str, Any],
        *,
        force_refresh: bool = False,
    ) -> tuple[dict[str, Any], str, bool, bool, float]:
        return await self._execute_async(
            SERPAPI_SEARCH_PATH,
            params,
            kind="booking",
            ttl_seconds=self._booking_ttl,
            force_refresh=force_refresh,
            is_booking=True,
        )

    def get_account_info(self) -> dict[str, Any]:
        """Check SerpApi account quota without consuming search credits."""
        api_key = self._require_api_key()
        t0 = time.perf_counter()
        status, data = self._raw_get_sync(SERPAPI_ACCOUNT_PATH, {"api_key": api_key})
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self._record_call("account", latency_ms)
        if status != 200 or data.get("error"):
            self._classify_response(status, data)
        return _sanitize_account_payload(data, latency_ms)

    async def aget_account_info(self, *, max_retries: int = 1) -> dict[str, Any]:
        """Asynchronously fetch official SerpApi Account API data without consuming search credits.

        Uses bounded retries strictly for transient network/timeout/429/5xx errors.
        Never retries auth errors or missing API keys. Never exposes private account fields.
        """
        api_key = self._require_api_key()
        retries = max(0, int(max_retries))
        t0 = time.perf_counter()
        for attempt in range(retries + 1):
            try:
                status, data = await self._raw_get_async(SERPAPI_ACCOUNT_PATH, {"api_key": api_key})
                if status == 429 or (500 <= status < 600):
                    try:
                        self._classify_response(status, data)
                    except (RateLimitError, ProviderError) as classified:
                        if attempt < retries and self._is_retryable(status, classified):
                            await asyncio.sleep(self._backoff_delay(attempt))
                            continue
                        raise
                if status != 200 or data.get("error"):
                    self._classify_response(status, data)
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                self._record_call("account", latency_ms)
                return _sanitize_account_payload(data, latency_ms)
            except (RequestTimeoutError, NetworkError, RateLimitError):
                if attempt < retries:
                    await asyncio.sleep(self._backoff_delay(attempt))
                    continue
                raise


def canonical_search_key(params: dict[str, Any]) -> str:
    return _canonical_cache_key(params)
