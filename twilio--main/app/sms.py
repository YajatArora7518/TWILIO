import os
from datetime import datetime, timezone
from typing import Any

from dotenv import load_dotenv

load_dotenv()

sms_log: list[dict[str, Any]] = []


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
        entry["mode"] = "twilio"
        entry["sid"] = message.sid
        sms_log.append(entry)
        return {"sent": True, "mode": "twilio", "sid": message.sid, "to": phone}

    entry["mode"] = "mock"
    sms_log.append(entry)
    print(f"\n[MOCK SMS -> {phone}]\n{body}\n")
    return {"sent": True, "mode": "mock", "to": phone, "body": body}


def send_options_sms(phone: str, options: list[dict[str, Any]]) -> dict[str, Any]:
    """Send a formatted SMS listing flight search options."""
    body = _format_options_message(options)
    return _send_sms(phone, body, kind="options")


def send_booking_sms(phone: str, booking: dict[str, Any]) -> dict[str, Any]:
    """Send a formatted SMS with booking confirmation and PNR details."""
    body = _format_booking_message(booking)
    return _send_sms(phone, body, kind="booking")
