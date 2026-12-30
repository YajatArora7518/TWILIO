import hashlib
import os
import re
import threading
import time
from datetime import datetime, timezone
from typing import Any

from dotenv import load_dotenv

load_dotenv()

sms_log: list[dict[str, Any]] = []
_SMS_LOG_MAX_ENTRIES = 500
_SMS_DEDUP_TTL_SECONDS = 120.0
_sms_dedup_lock = threading.Lock()
_sms_log_lock = threading.Lock()
_sms_recent_sends: dict[tuple[str, str, str], float] = {}


def _mask_phone_pii(phone: str) -> str:
    s = (phone or "").strip()
    if len(s) <= 4:
        return "****"
    return f"{s[:3]}{'*' * max(2, len(s) - 7)}{s[-4:]}"


def _dedup_key(phone: str, kind: str, body: str) -> tuple[str, str, str]:
    norm_digits = re.sub(r"\D+", "", phone or "")
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
    return (norm_digits or phone.strip(), kind, digest)


def reset_sms_dedup() -> None:
    """Clear the in-memory duplicate-SMS suppression cache (useful in tests)."""
    with _sms_dedup_lock:
        _sms_recent_sends.clear()


def _is_duplicate_sms(phone: str, kind: str, body: str) -> bool:
    key = _dedup_key(phone, kind, body)
    now = time.monotonic()
    with _sms_dedup_lock:
        expired = [k for k, ts in _sms_recent_sends.items() if now - ts >= _SMS_DEDUP_TTL_SECONDS]
        for k in expired:
            del _sms_recent_sends[k]
        return key in _sms_recent_sends


def _record_sent_sms(phone: str, kind: str, body: str) -> None:
    key = _dedup_key(phone, kind, body)
    with _sms_dedup_lock:
        _sms_recent_sends[key] = time.monotonic()


def _append_sms_log(entry: dict[str, Any]) -> None:
    with _sms_log_lock:
        sms_log.append(entry)
        if len(sms_log) > _SMS_LOG_MAX_ENTRIES:
            del sms_log[: len(sms_log) - _SMS_LOG_MAX_ENTRIES]


def get_sms_log_snapshot() -> list[dict[str, Any]]:
    """Return a thread-safe snapshot of recorded SMS log entries."""
    with _sms_log_lock:
        return list(sms_log)


def _format_options_message(options: list[dict[str, Any]]) -> str:
    if not options:
        return "No matching flights were found."

    lines = ["Top flight options:"]
    for idx, f in enumerate(options[:5], start=1):
        stops = f.get("stops", 0)
        if stops == 0:
            stop_label = "Direct"
        else:
            layover = f.get("layover_city")
            stop_label = f"{stops} stop via {layover}" if layover else f"{stops} stop"

        lines.append(
            f"{idx}. {f.get('airline')} {f.get('flight_id')} | "
            f"{f.get('origin_airport')}->{f.get('dest_airport')} | "
            f"{f.get('departure_time')}-{f.get('arrival_time')} | "
            f"{stop_label} | {f.get('price')}"
        )

    lines.append("Reply or call back anytime to book.")
    return "\n".join(lines)


def _format_booking_message(booking: dict[str, Any]) -> str:
    lines = [
        "Flight Booking Confirmed!",
        f"PNR: {booking.get('pnr')}",
        f"Flight: {booking.get('airline')} {booking.get('flight_id')}",
        f"Route: {booking.get('origin_city')} ({booking.get('origin_airport')}) -> "
        f"{booking.get('dest_city')} ({booking.get('dest_airport')})",
        f"Date: {booking.get('date')} | "
        f"{booking.get('departure_time')}-{booking.get('arrival_time')}",
        f"Passenger: {booking.get('passenger_name')} ({booking.get('passengers')} seat(s))",
        f"Total: {booking.get('total_price')}",
        f"Status: {booking.get('status', 'CONFIRMED')}",
    ]
    return "\n".join(lines)


def _send_sms(phone: str, body: str, kind: str) -> dict[str, Any]:
    if _is_duplicate_sms(phone, kind, body):
        return {
            "sent": False,
            "duplicate": True,
            "mode": "deduplicated",
            "reason": "Duplicate SMS suppressed within deduplication window.",
            "to": phone,
        }

    account_sid = os.getenv("TWILIO_ACCOUNT_SID", "").strip()
    auth_token = os.getenv("TWILIO_AUTH_TOKEN", "").strip()
    from_number = os.getenv("TWILIO_PHONE_NUMBER", "").strip()
    timestamp = datetime.now(timezone.utc).isoformat()

    entry: dict[str, Any] = {
        "to": phone,
        "body": body,
        "kind": kind,
        "sent_at": timestamp,
    }

    if account_sid and auth_token and from_number:
        from twilio.rest import Client

        client = Client(account_sid, auth_token)
        message = client.messages.create(body=body, from_=from_number, to=phone)
        _record_sent_sms(phone, kind, body)
        entry["mode"] = "twilio"
        entry["sid"] = message.sid
        _append_sms_log(entry)
        return {"sent": True, "mode": "twilio", "sid": message.sid, "to": phone}

    _record_sent_sms(phone, kind, body)
    entry["mode"] = "mock"
    _append_sms_log(entry)
    print(f"\n[MOCK SMS -> {_mask_phone_pii(phone)}]\n{body}\n")
    return {"sent": True, "mode": "mock", "to": phone, "body": body}


def send_options_sms(phone: str, options: list[dict[str, Any]]) -> dict[str, Any]:
    """Send a formatted SMS listing flight search options."""
    body = _format_options_message(options)
    return _send_sms(phone, body, kind="options")


def send_booking_sms(phone: str, booking: dict[str, Any]) -> dict[str, Any]:
    """Send a formatted SMS with booking confirmation and PNR details."""
    body = _format_booking_message(booking)
    return _send_sms(phone, body, kind="booking")
