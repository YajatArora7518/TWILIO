import asyncio
import hmac
import html
import json
import os
import re
import secrets as py_secrets
import sqlite3
import threading
import time
import uuid
from collections import deque
from contextlib import aclosing, asynccontextmanager, closing, suppress
from pathlib import Path
from urllib.parse import parse_qsl, urlparse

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
from app.seed import DB_PATH, init_db
from app.sms import _send_sms, _sms_log_lock, sms_log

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
_VALID_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,120}$")
_RESERVED_DASHBOARD_SESSIONS = frozenset({"__voice__", "__default__"})
_PHONE_SANITY_RE = re.compile(r"^\+?[0-9][0-9\s\-()]{5,22}$")


class _WsTicketStore:
    """Short-lived, single-use server-side tickets minted by validated POST /twiml."""

    def __init__(self, ttl_seconds: float = 120.0, max_entries: int = 512) -> None:
        self._lock = threading.Lock()
        self._ttl = max(15.0, ttl_seconds)
        self._max_entries = max_entries
        self._tickets: dict[str, tuple[str, float]] = {}

    def issue(self, call_sid: str = "") -> str:
        now = time.monotonic()
        ticket = py_secrets.token_urlsafe(24)
        with self._lock:
            expired = [k for k, (_, exp) in self._tickets.items() if now >= exp]
            for k in expired:
                self._tickets.pop(k, None)
            if len(self._tickets) >= self._max_entries:
                oldest = min(self._tickets.items(), key=lambda kv: kv[1][1])[0]
                self._tickets.pop(oldest, None)
            self._tickets[ticket] = (call_sid.strip()[:80], now + self._ttl)
        return ticket

    def consume(self, ticket: str) -> tuple[bool, str]:
        if not ticket:
            return False, ""
        now = time.monotonic()
        with self._lock:
            item = self._tickets.pop(ticket, None)
        if item is None:
            return False, ""
        call_sid, exp = item
        if now >= exp:
            return False, ""
        return True, call_sid

    def reset(self) -> None:
        with self._lock:
            self._tickets.clear()


ws_ticket_store = _WsTicketStore()


def _trusted_proxy_ips() -> frozenset[str]:
    raw = os.getenv("TRUSTED_PROXY_IPS", "127.0.0.1,::1").strip()
    return frozenset(ip.strip().lower() for ip in raw.split(",") if ip.strip())


def _get_client_ip(request: Request | WebSocket) -> str:
    """Resolve client IP without trusting spoofed X-Forwarded-For headers.

    Only honors X-Forwarded-For when TRUST_PROXY_HEADERS=true AND the direct peer
    is listed in TRUSTED_PROXY_IPS (default: loopback only).
    """
    peer = (request.client.host if request.client else "unknown").strip().lower()
    trust_proxy = os.getenv("TRUST_PROXY_HEADERS", "").strip().lower() in {"1", "true", "yes"}
    if trust_proxy and peer in _trusted_proxy_ips():
        xff = request.headers.get("x-forwarded-for", "").strip()
        if xff:
            hops = [h.strip().lower() for h in xff.split(",") if h.strip()]
            trusted = _trusted_proxy_ips()
            for hop in reversed(hops):
                if hop not in trusted:
                    return hop
            if hops:
                return hops[0]
    return peer


def _validate_dashboard_session_id(session_id: str | None) -> str | None:
    if session_id is None:
        return None
    cleaned = session_id.strip()
    if not cleaned:
        return None
    if cleaned in _RESERVED_DASHBOARD_SESSIONS or not _VALID_SESSION_ID_RE.match(cleaned):
        raise HTTPException(
            status_code=400,
            detail="Invalid session_id. Use 1-120 chars matching [A-Za-z0-9._:-] and avoid reserved names.",
        )
    return cleaned


def _allowed_ws_origins() -> frozenset[str]:
    origins: set[str] = set()
    raw = os.getenv("ALLOWED_ORIGINS", "").strip()
    if raw:
        for item in raw.split(","):
            val = item.strip().rstrip("/").lower()
            if val:
                origins.add(val)
    pub = os.getenv("PUBLIC_BASE_URL", "").strip().rstrip("/").lower()
    if pub.startswith(("http://", "https://")):
        origins.add(pub)
    return frozenset(origins)


def _authorize_websocket(websocket: WebSocket) -> tuple[bool, str]:
    """Authorize incoming /ws connections.

    Returns (allowed, bound_call_sid). Checks:
    1. Optional Origin allowlist (CSWSH defense when Origin header is present).
    2. Single-use ticket minted by validated POST /twiml (for Twilio ConversationRelay).
    3. ADMIN_API_TOKEN (Bearer / X-Admin-Token / ?token=) when configured.
    4. Loopback-only fallback when ADMIN_API_TOKEN is unset.
    """
    origin = websocket.headers.get("origin", "").strip().rstrip("/").lower()
    if origin:
        parsed = urlparse(origin)
        origin_host = (parsed.hostname or "").lower()
        allowed = _allowed_ws_origins()
        if origin_host not in _LOOPBACK_HOSTS and origin not in allowed:
            return False, ""

    ticket = websocket.query_params.get("ticket", "").strip()
    if ticket:
        ok, bound_sid = ws_ticket_store.consume(ticket)
        if ok:
            return True, bound_sid
        return False, ""

    configured_token = os.getenv("ADMIN_API_TOKEN", "").strip()
    if configured_token:
        auth_header = websocket.headers.get("authorization", "").strip()
        bearer = auth_header[7:].strip() if auth_header.lower().startswith("bearer ") else ""
        header_token = websocket.headers.get("x-admin-token", "").strip()
        query_token = websocket.query_params.get("token", "").strip()
        supplied = bearer or header_token or query_token
        if supplied and hmac.compare_digest(supplied, configured_token):
            return True, ""
        return False, ""

    peer = _get_client_ip(websocket)
    return (peer in _LOOPBACK_HOSTS), ""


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
    client_ip = _get_client_ip(request)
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

    client_host = _get_client_ip(request)
    if client_host not in _LOOPBACK_HOSTS:
        raise HTTPException(
            status_code=403,
            detail="SerpApi monitoring endpoints are restricted to localhost unless ADMIN_API_TOKEN is configured.",
        )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db(DB_PATH, seed_demo=False)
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
        try:
            close_router = getattr(llm_router, "aclose", None)
            if close_router is not None:
                await close_router()
        finally:
            await flight_engine.aclose()
            flight_engine.close()


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.middleware("http")
async def _security_headers_middleware(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault("X-Frame-Options", "DENY")
    return response

WELCOME_GREETING = "Hi! Where would you like to fly from, to, and when?"


def _read_db(query: str, params: tuple = ()) -> list[dict]:
    if not DB_PATH.exists():
        return []
    try:
        with closing(sqlite3.connect(DB_PATH)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc).lower():
            init_db(DB_PATH, seed_demo=False)
            return []
        raise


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
    safe_sid = _validate_dashboard_session_id(session_id)
    parsed_sort: SortBy | None = None
    if sort_by:
        try:
            parsed_sort = SortBy(sort_by.strip().lower())
        except ValueError:
            raise HTTPException(status_code=400, detail="sort_by must be one of: best, cheapest, fastest.")
    return live_board.get_snapshot(
        session_id=safe_sid,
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
    safe_sid = _validate_dashboard_session_id(payload.session_id)
    new_version = live_board.clear(session_id=safe_sid)
    return {
        "status": "empty",
        "version": new_version,
        "generation": live_board.current_generation(safe_sid),
        "message": "Dashboard search state cleared. Bookings, SMS logs, analytics, and caches preserved.",
    }


@app.post("/api/flights/search", dependencies=[Depends(_require_admin_access), Depends(_limit_search)])
async def api_flights_search(payload: DashboardSearchPayload):
    """Execute a real Google Flights search via GlobalFlightSearchEngine (never falls back to demo data)."""
    _validate_dashboard_session_id(payload.session_id)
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
    _validate_dashboard_session_id(payload.session_id)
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
    _validate_dashboard_session_id(payload.session_id)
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

    base_url = (os.getenv("PUBLIC_BASE_URL", "").strip() or str(request.base_url)).rstrip("/")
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
def api_flights_send_sms(payload: DashboardSmsPayload, request: Request):
    """Send a verified booking handoff link by SMS ONLY with explicit user consent."""
    if not payload.consent:
        return _error_response(400, "consent_required", "Explicit user consent is required before sending SMS.")
    if not _PHONE_SANITY_RE.match(payload.phone.strip()):
        return _error_response(400, "invalid_phone", "Invalid recipient phone number format.")
    public_base = os.getenv("PUBLIC_BASE_URL", "").strip().rstrip("/")
    if not is_safe_http_url(payload.handoff_url, allow_local=not bool(public_base)):
        return _error_response(400, "invalid_url", "Invalid booking handoff URL.")
    parsed_handoff = urlparse(payload.handoff_url.strip())
    handoff_match = re.fullmatch(r"/book/([A-Za-z0-9_-]{8,128})", parsed_handoff.path or "")
    if not handoff_match:
        return _error_response(
            400,
            "invalid_handoff_url",
            "SMS handoff links must reference a verified booking handoff issued by this server.",
        )
    handoff_id = handoff_match.group(1)
    handoff_rec, handoff_status = handoff_store.get(handoff_id)
    if handoff_status != "ok" or handoff_rec is None:
        return _error_response(
            400,
            "handoff_not_found_or_expired",
            "Booking handoff link was not issued by this server or has expired. Please fetch fresh booking options.",
        )
    public_base = os.getenv("PUBLIC_BASE_URL", "").strip().rstrip("/")
    base_url = public_base or str(request.base_url).rstrip("/")
    expected_netloc = urlparse(base_url).netloc.lower()
    handoff_host = (parsed_handoff.hostname or "").lower()
    if public_base:
        origin_ok = parsed_handoff.netloc.lower() == expected_netloc
    else:
        origin_ok = (
            parsed_handoff.netloc.lower() == expected_netloc
            or handoff_host in {"127.0.0.1", "localhost", "::1"}
        )
    if not origin_ok:
        return _error_response(
            400,
            "invalid_handoff_origin",
            "SMS handoff link host does not match this server.",
        )
    verified_handoff_url = f"{base_url}/book/{handoff_id}"
    body = (
        f"SkyLine Flight Handoff ({payload.route})\n"
        f"Partner: {payload.provider_name}"
        + (f" | {payload.price_label}" if payload.price_label else "")
        + f"\nLink: {verified_handoff_url}\n"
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
    is_sent = bool(res.get("sent", False))
    is_dup = bool(res.get("duplicate", False))
    return {
        "status": "duplicate" if is_dup else ("ok" if is_sent else "not_sent"),
        "sent": is_sent,
        "duplicate": is_dup,
        "mode": res.get("mode", "mock"),
        "reason": res.get("reason"),
        "disclaimer": BOOKING_HANDOFF_DISCLAIMER,
    }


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
    with _sms_log_lock:
        snapshot = list(sms_log)
    for entry in reversed(snapshot):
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
    public_base = os.getenv("PUBLIC_BASE_URL", "").strip().rstrip("/")
    if public_base.startswith("https://"):
        ws_base = "wss://" + public_base[len("https://"):]
    elif public_base.startswith("http://"):
        ws_base = "ws://" + public_base[len("http://"):]
    else:
        trust_proxy = os.getenv("TRUST_PROXY_HEADERS", "").strip().lower() in {"1", "true", "yes"}
        raw_host = (
            (request.headers.get("x-forwarded-host") if trust_proxy else None)
            or request.headers.get("host")
            or "localhost:8000"
        )
        safe_host = re.sub(r"[^A-Za-z0-9.\-:\[\]]", "", raw_host) or "localhost:8000"
        ws_base = f"wss://{safe_host}"

    validate_flag = os.getenv("TWILIO_VALIDATE_SIGNATURE", "").strip().lower() in {"1", "true", "yes"}
    ws_url = f"{ws_base}/ws"
    if validate_flag:
        ticket = ws_ticket_store.issue(call_sid=form_params.get("CallSid", ""))
        ws_url = f"{ws_url}?ticket={ticket}"

    safe_ws_url = html.escape(ws_url, quote=True)
    safe_greeting = html.escape(WELCOME_GREETING, quote=True)
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<Response>\n"
        "  <Connect>\n"
        f'    <ConversationRelay url="{safe_ws_url}" dtmfDetection="true" welcomeGreeting="{safe_greeting}" />\n'
        "  </Connect>\n"
        "</Response>"
    )
    return Response(content=xml, media_type="application/xml")


def _chunk_text(text: str) -> list[str]:
    """Split text into natural word chunks while preserving trailing spaces."""
    parts = re.findall(r"\S+\s*", text)
    return parts if parts else [text]


_ws_send_locks: dict[int, asyncio.Lock] = {}


def _get_ws_lock(websocket: WebSocket) -> asyncio.Lock:
    key = id(websocket)
    lock = _ws_send_locks.get(key)
    if lock is None:
        lock = asyncio.Lock()
        _ws_send_locks[key] = lock
    return lock


class _TurnOutput:
    """Fence one turn's output, including its progress message and terminal frame."""

    def __init__(self, websocket: WebSocket):
        self.websocket = websocket
        self.lock = _get_ws_lock(websocket)
        self.active = True
        self.terminal = False

    def invalidate(self) -> None:
        self.active = False

    async def send(self, token: str, *, last: bool) -> bool:
        async with self.lock:
            if not self.active or self.terminal:
                return False
            await self.websocket.send_text(
                json.dumps({"type": "text", "token": token, "last": last})
            )
            if last:
                self.terminal = True
            return True


async def _stream_text(output: _TurnOutput, text: str) -> None:
    """Stream text word-by-word as ConversationRelay tokens."""
    chunks = _chunk_text(text)
    for i, chunk in enumerate(chunks):
        is_last = i == len(chunks) - 1
        if not await output.send(chunk, last=is_last):
            return
        if not is_last:
            await asyncio.sleep(0.01)


async def _handle_turn(output: _TurnOutput, session: VoiceSession, user_text: str) -> None:
    emitted_any = False
    progress_sent = False

    async def _send_progress_if_slow() -> None:
        nonlocal progress_sent
        await asyncio.sleep(2.5)
        if not emitted_any:
            msg = (
                "One moment please, I am preparing your answer. "
                if session.response_format == "voice"
                else "One moment... "
            )
            progress_sent = await output.send(msg, last=False)

    progress_task = asyncio.create_task(_send_progress_if_slow())

    async def _stop_progress() -> None:
        progress_task.cancel()
        with suppress(asyncio.CancelledError):
            await progress_task

    try:
        # Close even when cancellation arrives while the generator is suspended
        # at yield (e.g., while sending a chunk to the caller).
        async with aclosing(session.achat_stream(user_text)) as stream:
            async for chunk in stream:
                if chunk:
                    if not await output.send(chunk, last=False):
                        return
                    emitted_any = True
        await _stop_progress()
        if emitted_any or progress_sent:
            await output.send("", last=True)
        else:
            await _stream_text(
                output,
                "Sorry, I didn't get a response. Could you please say that again?",
            )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        await _stop_progress()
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
        await _stream_text(output, user_msg)
    finally:
        await _stop_progress()


def _ws_positive_seconds(name: str, default: float) -> float:
    try:
        value = float(os.getenv(name, str(default)))
        if 0.0 < value < float("inf"):
            return value
    except ValueError:
        pass
    return default


def _consume_task_result(task: asyncio.Task) -> None:
    """Observe detached tasks' exceptions after a connection has been closed."""
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        print(f"[ws] detached task failed: {redact_secrets(type(exc).__name__, ())}")


class _ActiveTurn:
    def __init__(self, output: _TurnOutput, worker: asyncio.Task):
        self.output = output
        self.worker = worker
        self.monitor: asyncio.Task | None = None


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
    allowed, bound_call_sid = _authorize_websocket(websocket)
    if not allowed:
        await websocket.close(code=1008, reason="Unauthorized WebSocket connection.")
        return

    await websocket.accept()
    session = _build_ws_session(websocket, call_sid=bound_call_sid)
    client_ip = _get_client_ip(websocket)
    current_turn: _ActiveTurn | None = None
    closing_connection = False
    turn_timeout = _ws_positive_seconds("WS_TURN_TIMEOUT_SECONDS", 45.0)
    cancel_grace = _ws_positive_seconds("WS_CANCEL_GRACE_SECONDS", 0.5)
    try:
        ws_limit = max(5, int(os.getenv("WS_MAX_MSGS_PER_MIN", "60")))
    except ValueError:
        ws_limit = 60

    async def close_stalled_connection() -> None:
        nonlocal closing_connection
        closing_connection = True
        with suppress(RuntimeError, WebSocketDisconnect):
            await websocket.close(code=1011, reason="Previous request did not stop in time.")

    async def cancel_current(*, close_on_stall: bool = True) -> bool:
        """Cancel and fence the old turn, without waiting indefinitely for a provider."""
        nonlocal current_turn
        turn, current_turn = current_turn, None
        if turn is None:
            return not closing_connection
        turn.output.invalidate()
        pending = {
            task for task in (turn.monitor, turn.worker)
            if task is not None and not task.done()
        }
        for task in pending:
            if not task.cancelling():
                task.cancel()
        if pending:
            _, pending = await asyncio.wait(pending, timeout=cancel_grace)
        if pending:
            # A cancellation-resistant worker could still mutate the VoiceSession.
            # Never reuse that session for a new prompt.
            if close_on_stall:
                await close_stalled_connection()
            return False
        return not closing_connection

    async def watch_turn(turn: _ActiveTurn) -> None:
        done, _ = await asyncio.wait({turn.worker}, timeout=turn_timeout)
        if done or current_turn is not turn or turn.output.terminal:
            return
        turn.output.invalidate()
        turn.worker.cancel()
        done, _ = await asyncio.wait({turn.worker}, timeout=cancel_grace)
        if current_turn is not turn or closing_connection:
            return
        # Use a new fenced output only for this timed-out turn. A subsequent
        # prompt/interrupt can invalidate it, just like ordinary responses.
        turn.output = _TurnOutput(websocket)
        await turn.output.send(
            "Sorry, that request took too long. Please try again.", last=True
        )
        if not done and current_turn is turn:
            await close_stalled_connection()

    def start_turn(*, user_text: str | None = None, direct_reply: str | None = None) -> None:
        nonlocal current_turn
        output = _TurnOutput(websocket)
        if direct_reply is not None:
            worker = asyncio.create_task(_stream_text(output, direct_reply))
        else:
            worker = asyncio.create_task(_handle_turn(output, session, user_text or ""))
        worker.add_done_callback(_consume_task_result)
        turn = _ActiveTurn(output, worker)
        current_turn = turn
        turn.monitor = asyncio.create_task(watch_turn(turn))
        turn.monitor.add_done_callback(_consume_task_result)

    disconnected = False
    idle_timeout = _ws_positive_seconds("WS_IDLE_TIMEOUT_SECONDS", 120.0)
    try:
        while not closing_connection:
            try:
                raw = await asyncio.wait_for(websocket.receive_text(), timeout=idle_timeout)
            except asyncio.TimeoutError:
                if not closing_connection:
                    closing_connection = True
                    with suppress(WebSocketDisconnect, RuntimeError):
                        await websocket.close(code=1001, reason="WebSocket idle timeout.")
                break
            if closing_connection:
                break
            ok_rl, retry_after = rate_limiter.check("ws_msg", client_ip, limit=ws_limit, window_seconds=60.0)
            if not ok_rl:
                if not await cancel_current():
                    break
                start_turn(direct_reply=f"You're sending messages too quickly. Please wait {retry_after} seconds and try again.")
                continue
            if len(raw) > 16_384:
                if not await cancel_current():
                    break
                start_turn(direct_reply="Message is too large. Please send a shorter request.")
                continue
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                if not await cancel_current():
                    break
                start_turn(direct_reply="Invalid message format. Please try again.")
                continue
            if not isinstance(data, dict):
                if not await cancel_current():
                    break
                start_turn(direct_reply="Invalid message payload. Please try again.")
                continue
            msg_type = data.get("type")

            if msg_type == "setup":
                if not await cancel_current():
                    break
                caller = str(data.get("from", ""))[:40]
                raw_sid = str(data.get("callSid") or "").strip()[:80]
                # Lock Twilio-ticketed calls to the verified CallSid from /twiml.
                effective_sid = bound_call_sid or raw_sid
                session = _build_ws_session(websocket, call_sid=effective_sid, caller=caller)
                print(f"[setup] session_id={session.session_id} mode={session.mode} from={_mask_phone(caller)}")

            elif msg_type == "prompt":
                user_text = str(data.get("voicePrompt") or "").strip()
                if not await cancel_current():
                    break
                if not user_text:
                    start_turn(direct_reply="I didn't catch that. Could you please repeat?")
                    continue
                if len(user_text) > 2000:
                    start_turn(direct_reply="Please keep your request under 2000 characters.")
                    continue
                secrets_to_hide = (
                    os.getenv("SERPAPI_API_KEY", ""),
                    os.getenv("LLM_API_KEY", ""),
                    os.getenv("TWILIO_AUTH_TOKEN", ""),
                    os.getenv("ADMIN_API_TOKEN", ""),
                )
                print(f"[prompt] ({session.session_id}) {redact_secrets(user_text, secrets_to_hide)}")
                start_turn(user_text=user_text)

            elif msg_type == "dtmf":
                digit = str(data.get("digit", "")).strip()
                print(f"[dtmf] ({session.session_id}) digit={digit}")
                if not await cancel_current():
                    break
                direct_reply, llm_prompt = _dtmf_to_prompt(digit, session)
                if direct_reply:
                    start_turn(direct_reply=direct_reply)
                elif llm_prompt:
                    start_turn(user_text=llm_prompt)

            elif msg_type == "interrupt":
                print(f"[interrupt] ({session.session_id}) {data.get('utteranceUntilInterrupt', '')}")
                if not await cancel_current():
                    break

            elif msg_type == "error":
                err_desc = redact_secrets(str(data.get("description") or data.get("message") or "unknown"), ())[:200]
                print(f"[ws-error] ({session.session_id}) {err_desc}")
                if not await cancel_current():
                    break

    except WebSocketDisconnect:
        disconnected = True
    finally:
        try:
            await cancel_current(close_on_stall=not disconnected)
        finally:
            _ws_send_locks.pop(id(websocket), None)
            print(f"[ws] disconnected ({session.session_id})")
