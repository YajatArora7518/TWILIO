import asyncio
import hmac
import json
import os
import re
import sqlite3
import threading
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager, closing, suppress
from pathlib import Path
from urllib.parse import parse_qsl

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError as PydanticValidationError

from app.flight_engine.exceptions import (
    AirportResolutionError,
    AmbiguousLocationError,
    AuthenticationError,
    BookingTokenError,
    FlightEngineError,
    NetworkError,
    ProviderError,
    QuotaExhaustedError,
    RateLimitError,
    RequestTimeoutError,
    ValidationError,
)
from app.flight_engine.handoff import (
    DEFAULT_HANDOFF_DB_PATH,
    HANDOFF_SECURITY_HEADERS,
    BookingHandoffStore,
    render_error_html,
    render_handoff_html,
)
from app.flight_engine.live_board import BOOKING_HANDOFF_DISCLAIMER, LiveFlightBoard
from app.flight_engine.models import CabinClass, FlightSearchRequest, SortBy, TripType
from app.flight_engine.security import is_safe_http_url, redact_secrets
from app.flight_engine.serpapi_monitor import SerpApiMonitor
from app.flight_engine.service import GlobalFlightSearchEngine
from app.llm import VoiceSession, get_flight_search_mode
from app.llm_router import LLMRouter, classify_runtime_error, get_response_format
from app.seed import DB_PATH
from app.sms import _send_sms, sms_log

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

flight_engine = GlobalFlightSearchEngine()
handoff_store = BookingHandoffStore(ttl_seconds=600.0, db_path=DEFAULT_HANDOFF_DB_PATH)
llm_router = LLMRouter()
serpapi_monitor = SerpApiMonitor(flight_engine.client, cache_ttl_seconds=60.0)
live_board = LiveFlightBoard()


class DashboardSearchPayload(BaseModel):
    origin: str = Field(min_length=1, max_length=100)
    destination: str = Field(min_length=1, max_length=100)
    departure_date: str = Field(min_length=8, max_length=16)
    return_date: str | None = None
    trip_type: str = "one_way"
    adults: int = Field(default=1, ge=1, le=9)
    cabin_class: str = "economy"
    direct_only: bool = False
    sort_by: str = "best"
    currency: str = "INR"
    force_refresh: bool = False
    session_id: str | None = Field(default=None, max_length=120)
    request_id: str | None = Field(default=None, max_length=80)


class DashboardReturnSearchPayload(BaseModel):
    outbound_offer_id: str = Field(min_length=1, max_length=120)
    session_id: str | None = Field(default=None, max_length=120)
    request_id: str | None = Field(default=None, max_length=80)
    force_refresh: bool = False


class DashboardResetPayload(BaseModel):
    session_id: str | None = Field(default=None, max_length=120)


class DashboardBookingPayload(BaseModel):
    offer_id: str = Field(min_length=1, max_length=120)
    session_id: str | None = Field(default=None, max_length=120)


class DashboardSmsPayload(BaseModel):
    phone: str = Field(min_length=6, max_length=24)
    route: str = Field(min_length=3, max_length=80)
    provider_name: str = Field(min_length=1, max_length=80)
    price_label: str = Field(default="", max_length=60)
    handoff_url: str = Field(min_length=8, max_length=500)
    consent: bool = False

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost", "testclient"})


class _SlidingWindowRateLimiter:
    """Lightweight thread-safe per-(bucket, client_ip) sliding-window rate limiter."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._hits: dict[tuple[str, str], deque[float]] = {}

    def check(self, bucket: str, client_ip: str, *, limit: int, window_seconds: float = 60.0) -> tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - window_seconds
        key = (bucket, client_ip or "unknown")
        with self._lock:
            dq = self._hits.setdefault(key, deque())
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= limit:
                retry_after = max(1, int(window_seconds - (now - dq[0])) + 1)
                return False, retry_after
            dq.append(now)
            # Bounded cleanup if many distinct keys accumulate.
            if len(self._hits) > 1024:
                stale = [k for k, v in self._hits.items() if not v or v[-1] <= cutoff]
                for k in stale:
                    self._hits.pop(k, None)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


rate_limiter = _SlidingWindowRateLimiter()


def _enforce_rate_limit(request: Request, bucket: str, env_var: str, default_limit: int) -> None:
    try:
        limit = max(1, int(os.getenv(env_var, str(default_limit))))
    except ValueError:
        limit = default_limit
    client_ip = (request.client.host if request.client else "unknown").strip().lower()
    allowed, retry_after = rate_limiter.check(bucket, client_ip, limit=limit, window_seconds=60.0)
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded ({limit}/min for {bucket}). Please retry in {retry_after}s.",
            headers={"Retry-After": str(retry_after)},
        )


def _limit_search(request: Request) -> None:
    _enforce_rate_limit(request, "flight_search", "RATE_LIMIT_SEARCH_PER_MIN", 20)


def _limit_sms(request: Request) -> None:
    _enforce_rate_limit(request, "sms_send", "RATE_LIMIT_SMS_PER_MIN", 5)


def _limit_refresh(request: Request) -> None:
    _enforce_rate_limit(request, "serpapi_refresh", "RATE_LIMIT_REFRESH_PER_MIN", 10)


def _validate_twilio_request(request: Request, form_params: dict[str, str]) -> bool:
    """Validate Twilio X-Twilio-Signature when TWILIO_VALIDATE_SIGNATURE=true.

    In local dev (flag false/unset), allows loopback/TestClient only and blocks remote callers.
    """
    validate_flag = os.getenv("TWILIO_VALIDATE_SIGNATURE", "").strip().lower() in {"1", "true", "yes"}
    if not validate_flag:
        client_host = (request.client.host if request.client else "").strip().lower()
        return client_host in _LOOPBACK_HOSTS

    auth_token = os.getenv("TWILIO_AUTH_TOKEN", "").strip()
    signature = request.headers.get("x-twilio-signature", "").strip()
    if not auth_token or not signature:
        return False

    from twilio.request_validator import RequestValidator

    public_base = os.getenv("PUBLIC_BASE_URL", "").strip().rstrip("/")
    if public_base and public_base.startswith(("https://", "http://")):
        url = f"{public_base}{request.url.path}"
        if request.url.query:
            url = f"{url}?{request.url.query}"
    else:
        proto = request.headers.get("x-forwarded-proto") or request.url.scheme
        host = request.headers.get("x-forwarded-host") or request.headers.get("host") or request.url.netloc
        url = f"{proto}://{host}{request.url.path}"
        if request.url.query:
            url = f"{url}?{request.url.query}"

    return bool(RequestValidator(auth_token).validate(url, form_params, signature))


def _require_admin_access(request: Request) -> None:
    """Protect SerpApi monitoring endpoints.

    - If `ADMIN_API_TOKEN` is set in env, require matching `Authorization: Bearer <token>`
      or `X-Admin-Token: <token>` using constant-time comparison (401 on failure).
    - If unset, allow loopback clients only (403 for remote clients).
    """
    configured_token = os.getenv("ADMIN_API_TOKEN", "").strip()
    if configured_token:
        auth_header = request.headers.get("authorization", "").strip()
        bearer = auth_header[7:].strip() if auth_header.lower().startswith("bearer ") else ""
        header_token = request.headers.get("x-admin-token", "").strip()
        supplied = bearer or header_token
        if not supplied or not hmac.compare_digest(supplied, configured_token):
            raise HTTPException(
                status_code=401,
                detail="Unauthorized. Provide a valid ADMIN_API_TOKEN via Authorization Bearer or X-Admin-Token.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return

    client_host = (request.client.host if request.client else "").strip().lower()
    if client_host not in _LOOPBACK_HOSTS:
        raise HTTPException(
            status_code=403,
            detail="SerpApi monitoring endpoints are restricted to localhost unless ADMIN_API_TOKEN is configured.",
        )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    warmup_task: asyncio.Task | None = None
    if llm_router.mode == "local" or (
        llm_router.mode == "auto" and llm_router.primary == "local"
    ):
        warmup_task = asyncio.create_task(asyncio.to_thread(llm_router.warmup_local_model))
    try:
        yield
    finally:
        if warmup_task and not warmup_task.done():
            warmup_task.cancel()
            with suppress(asyncio.CancelledError):
                await warmup_task
        await flight_engine.aclose()
        flight_engine.close()


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.middleware("http")
async def _security_headers_middleware(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    return response

WELCOME_GREETING = "Hi! Where would you like to fly from, to, and when?"


def _read_db(query: str, params: tuple = ()) -> list[dict]:
    if not DB_PATH.exists():
        return []
    with closing(sqlite3.connect(DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(query, params).fetchall()
    return [dict(row) for row in rows]


def _derive_public_base_url(websocket: WebSocket) -> str:
    env_base = os.getenv("PUBLIC_BASE_URL", "").strip()
    if env_base:
        return env_base.rstrip("/")
    headers = websocket.headers
    host = headers.get("x-forwarded-host") or headers.get("host") or "localhost:8000"
    proto = headers.get("x-forwarded-proto")
    if not proto:
        proto = "https" if websocket.url.scheme == "wss" else "http"
    return f"{proto}://{host}"


@app.get("/")
def dashboard():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "mode": get_flight_search_mode()}


@app.get("/api/engine/status", dependencies=[Depends(_require_admin_access)])
def api_engine_status():
    """Sanitized status & usage telemetry for the live flight engine and AI router (no secrets)."""
    metrics = flight_engine.get_usage_metrics()
    return {
        "mode": get_flight_search_mode(),
        "response_format": get_response_format(),
        "airports_loaded": flight_engine.airports.airport_count,
        "active_sessions": flight_engine.sessions.count(),
        "active_handoffs": handoff_store.count(),
        "handoff_persistent": handoff_store.persistent,
        "llm": llm_router.status_snapshot(),
        "metrics": {**metrics.model_dump(), "avg_latency_ms": metrics.avg_latency_ms},
    }


@app.get("/api/serpapi/status", dependencies=[Depends(_require_admin_access)])
async def api_serpapi_status():
    """Official SerpApi Account API status (cached 60s, zero search credits, secrets redacted)."""
    return await serpapi_monitor.get_status(force_refresh=False)


@app.get("/api/serpapi/usage", dependencies=[Depends(_require_admin_access)])
async def api_serpapi_usage():
    """Official SerpApi Account API quota and usage metrics (cached 60s, zero search credits)."""
    return await serpapi_monitor.get_usage(force_refresh=False)


@app.get("/api/serpapi/analytics", dependencies=[Depends(_require_admin_access)])
async def api_serpapi_analytics():
    """Locally measured project flight search analytics (distinct from account-wide SerpApi metrics)."""
    return serpapi_monitor.get_analytics()


@app.post("/api/serpapi/refresh", dependencies=[Depends(_require_admin_access), Depends(_limit_refresh)])
async def api_serpapi_refresh():
    """Force-refresh official SerpApi Account API snapshot (coalesced, zero search credits)."""
    return await serpapi_monitor.refresh()


@app.get("/book/{handoff_id}", response_class=HTMLResponse)
def booking_handoff_page(handoff_id: str):
    """Serve a short-lived, non-auto-purchasing HTML interstitial for a verified booking option."""
    record, status = handoff_store.get(handoff_id)
    if status == "expired":
        return HTMLResponse(
            content=render_error_html(
                "Booking Link Expired",
                "This booking link has expired for your security. Please ask the assistant to fetch fresh booking options.",
            ),
            status_code=410,
            headers=HANDOFF_SECURITY_HEADERS,
        )
    if record is None:
        return HTMLResponse(
            content=render_error_html(
                "Booking Link Not Found",
                "This booking handoff link is invalid or no longer available. Please request a new link in chat.",
            ),
            status_code=404,
            headers=HANDOFF_SECURITY_HEADERS,
        )
    return HTMLResponse(
        content=render_handoff_html(record),
        status_code=200,
        headers=HANDOFF_SECURITY_HEADERS,
    )


@app.get("/api/airports/suggest")
def api_airports_suggest(
    q: str = Query(default="", max_length=80),
    limit: int = Query(default=10, ge=1, le=20),
):
    """Zero-credit local airport/city/IATA autocomplete using the bundled 7,964-airport index."""
    return {"query": q, "suggestions": flight_engine.airports.suggest(q, limit=limit)}


@app.get("/api/flights", dependencies=[Depends(_require_admin_access)])
def api_flights(
    sort_by: str | None = Query(default=None),
    direct_only: bool = Query(default=False),
    session_id: str | None = Query(default=None, max_length=120),
    include_voice: bool = Query(default=False),
    voice_since_version: int = Query(default=0, ge=0),
):
    """Return session-isolated real SerpApi flight results (0 demo data, 0 search credits)."""
    parsed_sort: SortBy | None = None
    if sort_by:
        try:
            parsed_sort = SortBy(sort_by.strip().lower())
        except ValueError:
            raise HTTPException(status_code=400, detail="sort_by must be one of: best, cheapest, fastest.")
    return live_board.get_snapshot(
        session_id=session_id,
        sort_by=parsed_sort,
        direct_only=direct_only,
        include_voice=include_voice,
        voice_since_version=voice_since_version,
    )


def _error_response(status_code: int, code: str, message: str, **extra) -> JSONResponse:
    secrets = (os.getenv("SERPAPI_API_KEY", ""), os.getenv("LLM_API_KEY", ""))
    body = {
        "status": "error",
        "error_code": code,
        "message": redact_secrets(message, secrets),
        "flights": [],
        **extra,
    }
    return JSONResponse(status_code=status_code, content=body)


@app.post("/api/flights/reset", dependencies=[Depends(_require_admin_access)])
def api_flights_reset(payload: DashboardResetPayload):
    """Reset ONLY the target dashboard session state (0 credits; preserves bookings, SMS, cache, and voice calls)."""
    new_version = live_board.clear(session_id=payload.session_id)
    return {
        "status": "empty",
        "version": new_version,
        "generation": live_board.current_generation(payload.session_id),
        "message": "Dashboard search state cleared. Bookings, SMS logs, analytics, and caches preserved.",
    }


@app.post("/api/flights/search", dependencies=[Depends(_require_admin_access), Depends(_limit_search)])
async def api_flights_search(payload: DashboardSearchPayload):
    """Execute a real Google Flights search via GlobalFlightSearchEngine (never falls back to demo data)."""
    if get_flight_search_mode() != "live":
        return _error_response(503, "live_mode_disabled", "FLIGHT_SEARCH_MODE is not set to 'live'.")
    try:
        cabin = CabinClass(payload.cabin_class.strip().lower())
    except ValueError:
        return _error_response(400, "invalid_cabin", "Invalid cabin_class. Use economy, premium_economy, business, or first.")
    try:
        sort_val = SortBy(payload.sort_by.strip().lower())
    except ValueError:
        return _error_response(400, "invalid_sort", "Invalid sort_by. Use best, cheapest, or fastest.")
    try:
        trip = TripType(payload.trip_type.strip().lower())
    except ValueError:
        return _error_response(400, "invalid_trip_type", "trip_type must be 'one_way' or 'round_trip'.")

    # Enforce strict One-Way / Round-Trip separation.
    if trip == TripType.ONE_WAY:
        ret_date = None
    else:
        ret_date = (payload.return_date or "").strip() or None
        if not ret_date:
            return _error_response(400, "missing_return_date", "Return date is required for Round Trip searches.")

    try:
        req = FlightSearchRequest(
            origin=payload.origin.strip(),
            destination=payload.destination.strip(),
            departure_date=payload.departure_date.strip(),
            return_date=ret_date,
            trip_type=trip,
            adults=payload.adults,
            cabin_class=cabin,
            max_stops=0 if payload.direct_only else None,
            currency=payload.currency.strip().upper(),
            sort_by=sort_val,
        )
    except PydanticValidationError as exc:
        msg = "; ".join(err.get("msg", "Invalid field") for err in exc.errors()[:3])
        return _error_response(400, "invalid_request", msg)

    gen_before = live_board.current_generation(payload.session_id)
    try:
        result = await flight_engine.asearch(req, force_refresh=payload.force_refresh)
    except AmbiguousLocationError as exc:
        return _error_response(
            409,
            "ambiguous_location",
            exc.clarification_question or str(exc),
            candidates=exc.candidates,
        )
    except AirportResolutionError as exc:
        return _error_response(400, "invalid_airport", str(exc))
    except ValidationError as exc:
        return _error_response(400, "invalid_request", str(exc))
    except AuthenticationError as exc:
        return _error_response(401, "auth_error", str(exc))
    except QuotaExhaustedError as exc:
        return _error_response(429, "quota_exhausted", str(exc))
    except RateLimitError as exc:
        return _error_response(429, "rate_limited", str(exc))
    except RequestTimeoutError as exc:
        return _error_response(504, "timeout", str(exc))
    except NetworkError as exc:
        return _error_response(502, "network_error", str(exc))
    except ProviderError as exc:
        return _error_response(502, "provider_error", str(exc))

    accepted, _ = live_board.publish(
        result,
        channel="dashboard",
        session_id=payload.session_id,
        request_id=payload.request_id,
        expected_generation=gen_before,
        is_return_leg=False,
    )
    if not accepted:
        return JSONResponse(
            status_code=409,
            content={"status": "superseded", "error_code": "search_reset", "message": "Search was cancelled by a reset.", "flights": []},
        )
    return live_board.get_snapshot(
        session_id=payload.session_id,
        sort_by=sort_val,
        direct_only=payload.direct_only,
    )


@app.post("/api/flights/select-return", dependencies=[Depends(_require_admin_access), Depends(_limit_search)])
async def api_flights_select_return(payload: DashboardReturnSearchPayload):
    """Fetch real returning flight options for a selected round-trip outbound flight using departure_token."""
    outbound, out_res, _ = live_board.find_offer(payload.outbound_offer_id, session_id=payload.session_id)
    if outbound is None or out_res is None:
        return _error_response(404, "outbound_not_found", "Selected outbound flight not found in current session.")
    if out_res.request.trip_type != TripType.ROUND_TRIP or not out_res.request.return_date:
        return _error_response(400, "not_round_trip", "Return selection is only valid for Round Trip searches.")
    if not outbound.departure_token:
        return _error_response(409, "missing_departure_token", "Provider did not include a departure_token for this outbound flight.")

    gen_before = live_board.current_generation(payload.session_id)
    try:
        ret_res = await flight_engine.aselect_outbound_and_search_return(
            out_res.request,
            outbound,
            force_refresh=payload.force_refresh,
        )
    except BookingTokenError as exc:
        return _error_response(410, "departure_token_expired", str(exc))
    except AuthenticationError as exc:
        return _error_response(401, "auth_error", str(exc))
    except QuotaExhaustedError as exc:
        return _error_response(429, "quota_exhausted", str(exc))
    except RateLimitError as exc:
        return _error_response(429, "rate_limited", str(exc))
    except RequestTimeoutError as exc:
        return _error_response(504, "timeout", str(exc))
    except FlightEngineError as exc:
        return _error_response(502, "provider_error", str(exc))

    accepted, _ = live_board.publish(
        ret_res,
        channel="dashboard",
        session_id=payload.session_id,
        request_id=payload.request_id,
        expected_generation=gen_before,
        is_return_leg=True,
        selected_outbound=outbound,
    )
    if not accepted:
        return JSONResponse(
            status_code=409,
            content={"status": "superseded", "error_code": "search_reset", "message": "Return search was cancelled by a reset.", "flights": []},
        )
    return live_board.get_snapshot(session_id=payload.session_id)


@app.post("/api/flights/booking-options", dependencies=[Depends(_require_admin_access), Depends(_limit_search)])
async def api_flights_booking_options(payload: DashboardBookingPayload, request: Request):
    """Fetch verified booking handoff links for an offer returned in the session's live search."""
    offer, res, sel_out = live_board.find_offer(payload.offer_id, session_id=payload.session_id)
    if offer is None or res is None:
        return _error_response(404, "offer_not_found", "Flight offer not found in current live search results. Please run a search first.")

    if res.is_return_leg:
        live_board.select_return_offer(offer.offer_id, session_id=payload.session_id)

    try:
        bk = await flight_engine.aget_booking_options(
            offer,
            request=res.request,
            fallback_search_url=res.google_flights_url,
        )
    except BookingTokenError as exc:
        return _error_response(410, "booking_token_expired", str(exc))
    except AuthenticationError as exc:
        return _error_response(401, "auth_error", str(exc))
    except QuotaExhaustedError as exc:
        return _error_response(429, "quota_exhausted", str(exc))
    except RateLimitError as exc:
        return _error_response(429, "rate_limited", str(exc))
    except RequestTimeoutError as exc:
        return _error_response(504, "timeout", str(exc))
    except FlightEngineError as exc:
        return _error_response(502, "provider_error", str(exc))

    base_url = str(request.base_url).rstrip("/")
    route_label = (
        f"{sel_out.origin_airport} <-> {sel_out.destination_airport}"
        if (res.is_return_leg and sel_out is not None)
        else f"{offer.origin_airport} -> {offer.destination_airport}"
    )
    options_out: list[dict] = []
    for opt in bk.booking_options:
        handoff_url = None
        if opt.booking_request is not None:
            rec = handoff_store.create(
                owner_session_id=(payload.session_id or "dashboard"),
                option=opt,
                request_spec=opt.booking_request,
                route_label=route_label,
                fallback_search_url=bk.fallback_search_url,
            )
            handoff_url = f"{base_url}/book/{rec.handoff_id}"
        options_out.append({
            "book_with": opt.book_with,
            "is_airline": opt.is_airline,
            "price": opt.price,
            "currency": opt.currency or bk.currency,
            "baggage_prices": list(opt.baggage_prices),
            "handoff_url": handoff_url,
            "handoff_expires_in_seconds": int(handoff_store.ttl_seconds) if handoff_url else None,
        })

    safe_fallback = bk.fallback_search_url if bk.fallback_search_url and is_safe_http_url(bk.fallback_search_url) else None
    return {
        "status": "ok" if (options_out or safe_fallback) else "unavailable",
        "offer_id": offer.offer_id,
        "route": route_label,
        "trip_type": res.request.trip_type.value if res.request.trip_type else "one_way",
        "is_return_leg": bool(res.is_return_leg),
        "direct_booking_available": bk.direct_booking_available,
        "itinerary_verified": bk.itinerary_verified,
        "price_changed": bk.price_changed,
        "original_price": bk.original_price,
        "latest_price": bk.latest_price,
        "currency": bk.currency,
        "is_confirmed_booking": False,
        "disclaimer": BOOKING_HANDOFF_DISCLAIMER,
        "booking_options": options_out,
        "fallback_search_url": safe_fallback,
        "unavailable_reason": bk.unavailable_reason,
    }


@app.post("/api/flights/send-sms", dependencies=[Depends(_require_admin_access), Depends(_limit_sms)])
def api_flights_send_sms(payload: DashboardSmsPayload):
    """Send a verified booking handoff link by SMS ONLY with explicit user consent."""
    if not payload.consent:
        return _error_response(400, "consent_required", "Explicit user consent is required before sending SMS.")
    if not is_safe_http_url(payload.handoff_url):
        return _error_response(400, "invalid_url", "Invalid booking handoff URL.")
    body = (
        f"SkyLine Flight Handoff ({payload.route})\n"
        f"Partner: {payload.provider_name}"
        + (f" | {payload.price_label}" if payload.price_label else "")
        + f"\nLink: {payload.handoff_url}\n"
        "Note: Handoff link only — NOT a confirmed reservation."
    )
    try:
        res = _send_sms(payload.phone.strip(), body, kind="handoff")
    except Exception as exc:
        secrets = (
            os.getenv("TWILIO_AUTH_TOKEN", ""),
            os.getenv("TWILIO_ACCOUNT_SID", ""),
            os.getenv("SERPAPI_API_KEY", ""),
        )
        return _error_response(
            502,
            "sms_provider_error",
            redact_secrets(f"SMS provider rejected or failed to send: {type(exc).__name__}.", secrets),
        )
    return {"status": "ok", "sent": True, "mode": res.get("mode", "mock"), "disclaimer": BOOKING_HANDOFF_DISCLAIMER}


def _mask_phone(phone: str | None) -> str:
    text = (phone or "").strip()
    if len(text) <= 4:
        return "****"
    return f"{text[:3]}{'*' * max(2, len(text) - 7)}{text[-4:]}"


@app.get("/api/bookings", dependencies=[Depends(_require_admin_access)])
def api_bookings():
    bookings = _read_db(
        """
        SELECT
            b.pnr, b.flight_id, b.passenger_name, b.passengers,
            b.phone, b.total_price, b.status, b.created_at,
            f.airline, f.origin_city, f.origin_airport,
            f.dest_city, f.dest_airport, f.date,
            f.departure_time, f.arrival_time
        FROM bookings b
        JOIN flights f ON f.flight_id = b.flight_id
        ORDER BY b.created_at DESC
        """
    )
    for row in bookings:
        row["phone"] = _mask_phone(row.get("phone"))
    return {"count": len(bookings), "bookings": bookings}


@app.get("/api/sms-log", dependencies=[Depends(_require_admin_access)])
def api_sms_log():
    secrets = (
        os.getenv("SERPAPI_API_KEY", ""),
        os.getenv("LLM_API_KEY", ""),
        os.getenv("TWILIO_AUTH_TOKEN", ""),
        os.getenv("TWILIO_ACCOUNT_SID", ""),
    )
    sanitized: list[dict] = []
    for entry in reversed(sms_log):
        copy = dict(entry)
        copy["to"] = _mask_phone(copy.get("to"))
        if isinstance(copy.get("body"), str):
            copy["body"] = redact_secrets(copy["body"], secrets)
        sanitized.append(copy)
    return {"count": len(sanitized), "messages": sanitized}


@app.post("/twiml")
async def twiml(request: Request):
    form_params: dict[str, str] = {}
    content_type = request.headers.get("content-type", "").lower()
    raw_body = await request.body()
    if raw_body and "application/x-www-form-urlencoded" in content_type:
        decoded = raw_body.decode("utf-8", errors="replace")
        for key, value in parse_qsl(decoded, keep_blank_values=True):
            form_params[str(key)] = str(value)
    elif raw_body and "multipart/form-data" in content_type:
        form = await request.form()
        form_params = {str(k): str(v) for k, v in form.items()}
    if not _validate_twilio_request(request, form_params):
        raise HTTPException(
            status_code=403,
            detail="Invalid or missing Twilio webhook signature.",
        )
    host = request.headers.get("x-forwarded-host") or request.headers.get("host") or "localhost:8000"
    ws_url = f"wss://{host}/ws"
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<Response>\n"
        "  <Connect>\n"
        f'    <ConversationRelay url="{ws_url}" dtmfDetection="true" welcomeGreeting="{WELCOME_GREETING}" />\n'
        "  </Connect>\n"
        "</Response>"
    )
    return Response(content=xml, media_type="application/xml")


def _chunk_text(text: str) -> list[str]:
    """Split text into natural word chunks while preserving trailing spaces."""
    parts = re.findall(r"\S+\s*", text)
    return parts if parts else [text]


async def _send_token(websocket: WebSocket, token: str, last: bool) -> None:
    await websocket.send_text(
        json.dumps({"type": "text", "token": token, "last": last})
    )


async def _stream_text(websocket: WebSocket, text: str) -> None:
    """Stream text word-by-word as ConversationRelay tokens."""
    chunks = _chunk_text(text)
    for i, chunk in enumerate(chunks):
        is_last = i == len(chunks) - 1
        await _send_token(websocket, chunk, last=is_last)
        await asyncio.sleep(0.01)


async def _handle_turn(websocket: WebSocket, session: VoiceSession, user_text: str) -> None:
    emitted_any = False
    progress_sent = False

    async def _send_progress_if_slow() -> None:
        nonlocal progress_sent
        await asyncio.sleep(2.5)
        if not emitted_any:
            progress_sent = True
            msg = (
                "One moment please, I am preparing your answer. "
                if session.response_format == "voice"
                else "One moment... "
            )
            await _send_token(websocket, msg, last=False)

    progress_task = asyncio.create_task(_send_progress_if_slow())
    try:
        async for chunk in session.achat_stream(user_text):
            if chunk:
                await _send_token(websocket, chunk, last=False)
                emitted_any = True
        progress_task.cancel()
        with suppress(asyncio.CancelledError):
            await progress_task
        if emitted_any or progress_sent:
            await _send_token(websocket, "", last=True)
        else:
            await _stream_text(
                websocket,
                "Sorry, I didn't get a response. Could you please say that again?",
            )
    except asyncio.CancelledError:
        progress_task.cancel()
        with suppress(asyncio.CancelledError):
            await progress_task
        raise
    except Exception as exc:
        progress_task.cancel()
        with suppress(asyncio.CancelledError):
            await progress_task
        err_code, user_msg = classify_runtime_error(exc)
        secrets_to_hide = (
            os.getenv("SERPAPI_API_KEY", ""),
            os.getenv("LLM_API_KEY", ""),
            os.getenv("TWILIO_AUTH_TOKEN", ""),
            os.getenv("TWILIO_ACCOUNT_SID", ""),
        )
        safe_err = redact_secrets(f"{type(exc).__name__}: {exc}", secrets_to_hide)
        print(
            f"[WS error] session={session.session_id} code={err_code} "
            f"provider={session.router.mode} model={session.router.local.model} err={safe_err}"
        )
        await _stream_text(websocket, user_msg)


def _dtmf_to_prompt(digit: str, session: VoiceSession) -> tuple[str | None, str | None]:
    """Return (direct_reply, llm_prompt) for a pressed DTMF digit."""
    if digit == "0":
        if session.last_search_results:
            return ("Sure, go ahead. What would you like to know about these flights?", None)
        return (
            "Sure, go ahead. How can I help you today? You can ask a flight question or tell me a route and date to search.",
            None,
        )

    if digit in {"1", "2", "3"}:
        idx = int(digit) - 1
        results = session.last_search_results
        if idx < len(results):
            flight = results[idx]
            dep_label = flight.get("departure_local") or flight.get("departure_time") or "N/A"
            currency = flight.get("currency", "")
            price = f"{currency} {flight['price']}".strip() if flight.get("price") is not None else "N/A"
            prompt = (
                f"I pressed {digit} to select {flight.get('airline')} flight "
                f"{flight.get('flight_id')} from {flight.get('origin_airport')} to "
                f"{flight.get('dest_airport')} departing at {dep_label} for {price}. "
                f"Please share the verified booking options for this flight."
            )
            return (None, prompt)
        return (
            f"I don't have an option {digit} saved yet. Tell me your route and date so I can search flights.",
            None,
        )

    return (
        "You can press 1 to 3 to select a flight, or press 0 to ask a question.",
        None,
    )


def _build_ws_session(websocket: WebSocket, *, call_sid: str = "", caller: str = "") -> VoiceSession:
    sid = (call_sid or "").strip() or f"ws_{uuid.uuid4().hex[:12]}"
    # Automatically use clean spoken output for Twilio CallSid calls (CA... non-local).
    env_fmt = os.getenv("RESPONSE_FORMAT", "").strip().lower()
    if env_fmt in ("chat", "voice"):
        resp_fmt = env_fmt
    elif sid.startswith("CA") and not sid.startswith("CA-LOCAL"):
        resp_fmt = "voice"
    else:
        resp_fmt = "chat"
    return VoiceSession(
        caller_phone=caller,
        session_id=sid,
        engine=flight_engine,
        handoff_store=handoff_store,
        router=llm_router,
        public_base_url=_derive_public_base_url(websocket),
        response_format=resp_fmt,
        on_search_result=lambda res, ch: live_board.publish(res, channel=ch),
    )


@app.websocket("/ws")
async def conversation_relay_ws(websocket: WebSocket):
    await websocket.accept()
    session = _build_ws_session(websocket)
    current_task: asyncio.Task | None = None

    async def cancel_current() -> None:
        nonlocal current_task
        if current_task and not current_task.done():
            current_task.cancel()
            with suppress(asyncio.CancelledError):
                await current_task
        current_task = None

    try:
        while True:
            raw = await websocket.receive_text()
            if len(raw) > 16_384:
                await _stream_text(websocket, "Message is too large. Please send a shorter request.")
                continue
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                await _stream_text(websocket, "Invalid message format. Please try again.")
                continue
            if not isinstance(data, dict):
                await _stream_text(websocket, "Invalid message payload. Please try again.")
                continue
            msg_type = data.get("type")

            if msg_type == "setup":
                caller = str(data.get("from", ""))[:40]
                call_sid = str(data.get("callSid") or "").strip()[:80]
                session = _build_ws_session(websocket, call_sid=call_sid, caller=caller)
                print(f"[setup] session_id={session.session_id} mode={session.mode} from={caller}")

            elif msg_type == "prompt":
                user_text = str(data.get("voicePrompt") or "").strip()
                if not user_text:
                    continue
                if len(user_text) > 2000:
                    await _stream_text(websocket, "Please keep your request under 2000 characters.")
                    continue
                print(f"[prompt] ({session.session_id}) {user_text}")
                await cancel_current()
                current_task = asyncio.create_task(_handle_turn(websocket, session, user_text))

            elif msg_type == "dtmf":
                digit = str(data.get("digit", "")).strip()
                print(f"[dtmf] ({session.session_id}) digit={digit}")
                await cancel_current()
                direct_reply, llm_prompt = _dtmf_to_prompt(digit, session)
                if direct_reply:
                    current_task = asyncio.create_task(_stream_text(websocket, direct_reply))
                elif llm_prompt:
                    current_task = asyncio.create_task(_handle_turn(websocket, session, llm_prompt))

            elif msg_type == "interrupt":
                print(f"[interrupt] ({session.session_id}) {data.get('utteranceUntilInterrupt', '')}")
                await cancel_current()

    except WebSocketDisconnect:
        await cancel_current()
        print(f"[ws] disconnected ({session.session_id})")