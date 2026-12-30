import json
import os
import secrets
import shutil
import sqlite3
import tempfile
import urllib.parse
import urllib.request
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from app.seed import DB_PATH, init_db

load_dotenv()

PNR_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"

TIME_WINDOWS = {
    "morning": ("00:00", "11:59"),
    "afternoon": ("12:00", "16:59"),
    "evening": ("17:00", "23:59"),
}

SORT_COLUMNS = {
    "price": "price ASC, departure_time ASC",
    "departure": "departure_time ASC, price ASC",
    "earliest": "departure_time ASC, price ASC",
    "stops": "stops ASC, price ASC",
}


def _connect(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def _generate_pnr(conn: sqlite3.Connection) -> str:
    """Generate a unique 6-character alphanumeric PNR."""
    while True:
        pnr = "".join(secrets.choice(PNR_ALPHABET) for _ in range(6))
        exists = conn.execute("SELECT 1 FROM bookings WHERE pnr = ?", (pnr,)).fetchone()
        if not exists:
            return pnr


def search_flights(
    origin: str,
    dest: str,
    date: str,
    time_window: str | None = None,
    nonstop_only: bool = False,
    origin_airport: str | None = None,
    sort_by: str = "price",
    db_path: Path = DB_PATH,
) -> dict[str, Any]:
    """Search available flights by route, date, time window, stops, and airport."""
    origin_clean = origin.strip()
    dest_clean = dest.strip()
    date_clean = date.strip()

    query = """
        SELECT
            flight_id, airline, origin_city, origin_airport,
            dest_city, dest_airport, date, departure_time,
            arrival_time, stops, layover_city, price, seats_left
        FROM flights
        WHERE (LOWER(origin_city) = LOWER(?) OR UPPER(origin_airport) = UPPER(?))
          AND (LOWER(dest_city) = LOWER(?) OR UPPER(dest_airport) = UPPER(?))
          AND date = ?
          AND seats_left > 0
    """
    params: list[Any] = [origin_clean, origin_clean, dest_clean, dest_clean, date_clean]

    if origin_airport:
        query += " AND UPPER(origin_airport) = UPPER(?)"
        params.append(origin_airport.strip())

    if nonstop_only:
        query += " AND stops = 0"

    if time_window:
        window = TIME_WINDOWS.get(time_window.strip().lower())
        if window:
            query += " AND departure_time BETWEEN ? AND ?"
            params.extend(window)

    order_clause = SORT_COLUMNS.get(sort_by.strip().lower(), SORT_COLUMNS["price"])
    query += f" ORDER BY {order_clause}"

    try:
        with closing(_connect(db_path)) as conn:
            rows = conn.execute(query, params).fetchall()
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc).lower():
            init_db(db_path=db_path, seed_demo=False)
            return {"count": 0, "flights": []}
        raise

    flights = [dict(row) for row in rows]
    return {"count": len(flights), "flights": flights}


def book_flight(
    flight_id: str,
    passenger_name: str,
    passengers: int,
    phone: str,
    db_path: Path = DB_PATH,
) -> dict[str, Any]:
    """Book seats on a flight, decrement seats_left, and return a generated PNR."""
    if passengers < 1:
        return {"success": False, "error": "Passenger count must be at least 1."}

    flight_id_clean = flight_id.strip().upper()
    name_clean = passenger_name.strip()
    phone_clean = phone.strip()

    with closing(_connect(db_path)) as conn:
        flight = conn.execute(
            "SELECT * FROM flights WHERE UPPER(flight_id) = ?",
            (flight_id_clean,),
        ).fetchone()

        if not flight:
            return {"success": False, "error": f"Flight {flight_id_clean} not found."}

        updated = conn.execute(
            """
            UPDATE flights
            SET seats_left = seats_left - ?
            WHERE flight_id = ? AND seats_left >= ?
            """,
            (passengers, flight["flight_id"], passengers),
        )

        if updated.rowcount == 0:
            return {
                "success": False,
                "error": f"Not enough seats on {flight['flight_id']}. Only {flight['seats_left']} left.",
            }

        pnr = _generate_pnr(conn)
        total_price = round(float(flight["price"]) * passengers, 2)
        created_at = datetime.now(timezone.utc).isoformat()

        conn.execute(
            """
            INSERT INTO bookings (
                pnr, flight_id, passenger_name, passengers,
                phone, total_price, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, 'CONFIRMED', ?)
            """,
            (pnr, flight["flight_id"], name_clean, passengers, phone_clean, total_price, created_at),
        )
        conn.commit()

        seats_remaining = int(flight["seats_left"]) - passengers

    return {
        "success": True,
        "pnr": pnr,
        "status": "CONFIRMED",
        "flight_id": flight["flight_id"],
        "airline": flight["airline"],
        "origin_city": flight["origin_city"],
        "origin_airport": flight["origin_airport"],
        "dest_city": flight["dest_city"],
        "dest_airport": flight["dest_airport"],
        "date": flight["date"],
        "departure_time": flight["departure_time"],
        "arrival_time": flight["arrival_time"],
        "passenger_name": name_clean,
        "passengers": passengers,
        "phone": phone_clean,
        "total_price": total_price,
        "seats_remaining": seats_remaining,
        "created_at": created_at,
    }


def get_booking_by_pnr(pnr: str, db_path: Path = DB_PATH) -> dict[str, Any]:
    """Retrieve a booking and its associated flight details by PNR."""
    pnr_clean = pnr.strip().upper()

    with closing(_connect(db_path)) as conn:
        row = conn.execute(
            """
            SELECT
                b.pnr, b.flight_id, b.passenger_name, b.passengers,
                b.phone, b.total_price, b.status, b.created_at,
                f.airline, f.origin_city, f.origin_airport,
                f.dest_city, f.dest_airport, f.date,
                f.departure_time, f.arrival_time, f.stops, f.layover_city
            FROM bookings b
            JOIN flights f ON f.flight_id = b.flight_id
            WHERE UPPER(b.pnr) = ?
            """,
            (pnr_clean,),
        ).fetchone()

    if not row:
        return {"found": False, "error": f"Booking {pnr_clean} not found."}

    return {"found": True, "booking": dict(row)}


def _normalize_flight_iata(flight_number: str) -> str:
    return flight_number.strip().upper().replace("-", "").replace(" ", "")


def _mock_flight_status(flight_iata: str, db_path: Path = DB_PATH) -> dict[str, Any]:
    """Return a realistic fallback flight status using flights.db when available."""
    flight_row = None
    if db_path.exists():
        with closing(_connect(db_path)) as conn:
            flight_row = conn.execute(
                """
                SELECT flight_id, airline, origin_airport, dest_airport, departure_time, arrival_time
                FROM flights
                WHERE REPLACE(UPPER(flight_id), '-', '') = ?
                """,
                (flight_iata,),
            ).fetchone()

    if flight_row:
        dep_airport = flight_row["origin_airport"]
        arr_airport = flight_row["dest_airport"]
        display_number = flight_row["flight_id"]
    else:
        dep_airport = "DEL"
        arr_airport = "BOM"
        display_number = flight_iata

    # Deterministic mock variation based on flight number so repeated queries stay consistent
    seed = sum(ord(ch) for ch in flight_iata)
    statuses = ["scheduled", "active", "delayed", "landed"]
    status = statuses[seed % len(statuses)]
    delay_minutes = (15 + (seed % 4) * 10) if status == "delayed" else 0
    terminal = f"T{(seed % 3) + 1}"
    gate = f"{chr(65 + (seed % 4))}{(seed % 18) + 1}"

    return {
        "flight_number": display_number,
        "status": status,
        "departure_airport": dep_airport,
        "departure_terminal": terminal,
        "departure_gate": gate,
        "delay_minutes": delay_minutes,
        "arrival_airport": arr_airport,
        "source": "mock",
    }


def get_live_flight_status(flight_number: str, db_path: Path = DB_PATH) -> dict[str, Any]:
    """Fetch live flight status from AviationStack without silently substituting mock data."""
    flight_iata = _normalize_flight_iata(flight_number)
    api_key = os.getenv("AVIATIONSTACK_API_KEY", "").strip()

    if not api_key:
        return {
            "flight_number": flight_iata,
            "status": "unavailable",
            "source": "unavailable",
            "error": "Live flight status provider (AVIATIONSTACK_API_KEY) is not configured.",
        }

    if not flight_iata:
        return {
            "flight_number": "",
            "status": "invalid_request",
            "source": "unavailable",
            "error": "Flight number is required.",
        }

    try:
        params = urllib.parse.urlencode(
            {"access_key": api_key, "flight_iata": flight_iata, "limit": 1}
        )
        url = f"https://api.aviationstack.com/v1/flights?{params}"
        with urllib.request.urlopen(url, timeout=5) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        data = payload.get("data") or []
        if data:
            item = data[0]
            dep = item.get("departure") or {}
            arr = item.get("arrival") or {}
            delay = dep.get("delay") or 0
            raw_status = (item.get("flight_status") or "scheduled").lower()

            if raw_status == "scheduled" and delay and int(delay) > 0:
                status = "delayed"
            elif raw_status in {"scheduled", "active", "delayed", "landed"}:
                status = raw_status
            else:
                status = "scheduled"

            return {
                "flight_number": (item.get("flight") or {}).get("iata") or flight_iata,
                "status": status,
                "departure_airport": dep.get("iata") or dep.get("airport"),
                "departure_terminal": dep.get("terminal"),
                "departure_gate": dep.get("gate"),
                "delay_minutes": int(delay) if delay else 0,
                "arrival_airport": arr.get("iata") or arr.get("airport"),
                "source": "aviationstack",
            }
        return {
            "flight_number": flight_iata,
            "status": "not_found",
            "source": "aviationstack",
            "error": f"No live status found for flight {flight_iata}.",
        }
    except Exception as exc:
        return {
            "flight_number": flight_iata,
            "status": "error",
            "source": "unavailable",
            "error": f"Unable to reach live flight status provider: {type(exc).__name__}.",
        }


if __name__ == "__main__":
    print("--- Search: Delhi -> Mumbai on 2026-12-24 (cheapest first) ---")
    print(json.dumps(search_flights("Delhi", "Mumbai", "2026-12-24"), indent=2))

    print("\n--- Search: New York (JFK) -> London on 2026-12-24 (nonstop, morning) ---")
    print(
        json.dumps(
            search_flights(
                "New York",
                "London",
                "2026-12-24",
                time_window="morning",
                nonstop_only=True,
                origin_airport="JFK",
            ),
            indent=2,
        )
    )

    # Test booking and lookup on a temporary DB copy so data/flights.db stays clean
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_db = Path(tmpdir) / "flights.db"
        shutil.copy2(DB_PATH, tmp_db)

        print("\n--- Book 2 seats on 6E-201 (temp copy) ---")
        booking = book_flight("6E-201", "Aarav Sharma", 2, "+919876543210", db_path=tmp_db)
        print(json.dumps(booking, indent=2))

        print("\n--- Lookup by PNR (temp copy) ---")
        print(json.dumps(get_booking_by_pnr(booking["pnr"], db_path=tmp_db), indent=2))
