import asyncio
import hmac
import json
import os
import re
import sqlite3
import uuid
from contextlib import asynccontextmanager, closing, suppress
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from app.flight_engine.handoff import (
    DEFAULT_HANDOFF_DB_PATH,
    HANDOFF_SECURITY_HEADERS,
    BookingHandoffStore,
    render_error_html,
    render_handoff_html,
)
from app.flight_engine.security import redact_secrets
from app.flight_engine.serpapi_monitor import SerpApiMonitor
from app.flight_engine.service import GlobalFlightSearchEngine
from app.llm import VoiceSession, get_flight_search_mode
from app.llm_router import LLMRouter, get_response_format
from app.seed import DB_PATH
from app.sms import sms_log

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

flight_engine = GlobalFlightSearchEngine()
handoff_store = BookingHandoffStore(ttl_seconds=600.0, db_path=DEFAULT_HANDOFF_DB_PATH)
llm_router = LLMRouter()
serpapi_monitor = SerpApiMonitor(flight_engine.client, cache_ttl_seconds=60.0)

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost", "testclient"})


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


@app.get("/api/engine/status")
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


@app.post("/api/serpapi/refresh", dependencies=[Depends(_require_admin_access)])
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


@app.get("/api/flights")
def api_flights():
    flights = _read_db(
        """
        SELECT
            flight_id, airline, origin_city, origin_airport,
            dest_city, dest_airport, date, departure_time,
            arrival_time, stops, layover_city, price, seats_left
        FROM flights
        ORDER BY date ASC, departure_time ASC
        """
    )
    return {"count": len(flights), "flights": flights}


def _mask_phone(phone: str | None) -> str:
    text = (phone or "").strip()
    if len(text) <= 4:
        return "****"
    return f"{text[:3]}{'*' * max(2, len(text) - 7)}{text[-4:]}"


@app.get("/api/bookings")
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


@app.get("/api/sms-log")
def api_sms_log():
    messages = list(reversed(sms_log))
    return {"count": len(messages), "messages": messages}


@app.post("/twiml")
async def twiml(request: Request):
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
                "Checking live flight options, please wait a moment."
                if session.response_format == "voice"
                else "Still checking live flight options, one moment... "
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
        secrets_to_hide = (os.getenv("SERPAPI_API_KEY", ""), os.getenv("LLM_API_KEY", ""))
        safe_err = redact_secrets(str(exc), secrets_to_hide)
        print(f"[WS error during turn] {safe_err}")
        await _stream_text(
            websocket,
            "Sorry, something went wrong on my end. Could you please say that again?",
        )


def _dtmf_to_prompt(digit: str, session: VoiceSession) -> tuple[str | None, str | None]:
    """Return (direct_reply, llm_prompt) for a pressed DTMF digit."""
    if digit == "0":
        return ("Sure, go ahead. What would you like to know about these flights?", None)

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