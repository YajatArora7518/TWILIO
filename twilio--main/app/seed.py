import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "flights.db"

SEED_FLIGHTS = [
    # --- Delhi (DEL) -> Mumbai (BOM) ---
    ("6E-201", "IndiGo", "Delhi", "DEL", "Mumbai", "BOM", "2026-12-24", "06:15", "08:30", 0, None, 4850.0, 18),
    ("AI-805", "Air India", "Delhi", "DEL", "Mumbai", "BOM", "2026-12-24", "09:00", "11:15", 0, None, 6200.0, 12),
    ("UK-955", "Vistara", "Delhi", "DEL", "Mumbai", "BOM", "2026-12-24", "13:45", "16:05", 0, None, 5950.0, 9),
    ("QP-112", "Akasa Air", "Delhi", "DEL", "Mumbai", "BOM", "2026-12-24", "18:30", "22:10", 1, "Ahmedabad", 3950.0, 22),
    ("6E-519", "IndiGo", "Delhi", "DEL", "Mumbai", "BOM", "2026-12-24", "20:15", "22:30", 0, None, 5400.0, 14),
    ("6E-202", "IndiGo", "Delhi", "DEL", "Mumbai", "BOM", "2026-12-25", "06:15", "08:30", 0, None, 5100.0, 20),
    ("AI-806", "Air India", "Delhi", "DEL", "Mumbai", "BOM", "2026-12-25", "11:30", "15:15", 1, "Jaipur", 4150.0, 16),
    ("UK-956", "Vistara", "Delhi", "DEL", "Mumbai", "BOM", "2026-12-25", "19:00", "21:15", 0, None, 6750.0, 7),
    ("6E-203", "IndiGo", "Delhi", "DEL", "Mumbai", "BOM", "2026-12-26", "07:00", "09:15", 0, None, 4700.0, 24),
    ("QP-114", "Akasa Air", "Delhi", "DEL", "Mumbai", "BOM", "2026-12-26", "17:45", "21:25", 1, "Ahmedabad", 3790.0, 19),

    # --- Mumbai (BOM) -> Bengaluru (BLR) ---
    ("6E-411", "IndiGo", "Mumbai", "BOM", "Bengaluru", "BLR", "2026-12-24", "06:40", "08:25", 0, None, 3650.0, 15),
    ("AI-603", "Air India", "Mumbai", "BOM", "Bengaluru", "BLR", "2026-12-24", "10:15", "12:00", 0, None, 4400.0, 11),
    ("SG-312", "SpiceJet", "Mumbai", "BOM", "Bengaluru", "BLR", "2026-12-24", "15:20", "18:45", 1, "Pune", 2950.0, 20),
    ("UK-851", "Vistara", "Mumbai", "BOM", "Bengaluru", "BLR", "2026-12-24", "19:40", "21:25", 0, None, 4900.0, 8),
    ("6E-412", "IndiGo", "Mumbai", "BOM", "Bengaluru", "BLR", "2026-12-25", "07:10", "08:55", 0, None, 3800.0, 17),
    ("QP-208", "Akasa Air", "Mumbai", "BOM", "Bengaluru", "BLR", "2026-12-25", "18:00", "21:20", 1, "Hyderabad", 3100.0, 14),

    # --- Delhi (DEL) -> Goa (multiple airports: GOI Dabolim & GOX Mopa) ---
    ("6E-631", "IndiGo", "Delhi", "DEL", "Goa", "GOI", "2026-12-24", "06:00", "08:40", 0, None, 5800.0, 10),
    ("QP-305", "Akasa Air", "Delhi", "DEL", "Goa", "GOX", "2026-12-24", "07:30", "10:05", 0, None, 5350.0, 16),
    ("AI-883", "Air India", "Delhi", "DEL", "Goa", "GOI", "2026-12-24", "12:15", "16:30", 1, "Mumbai", 4490.0, 13),
    ("6E-639", "IndiGo", "Delhi", "DEL", "Goa", "GOX", "2026-12-24", "17:50", "20:25", 0, None, 6450.0, 6),
    ("UK-841", "Vistara", "Delhi", "DEL", "Goa", "GOI", "2026-12-25", "08:20", "11:00", 0, None, 6900.0, 9),
    ("SG-421", "SpiceJet", "Delhi", "DEL", "Goa", "GOX", "2026-12-25", "16:10", "20:40", 1, "Pune", 4600.0, 18),

    # --- Delhi (DEL) -> Bengaluru (BLR) ---
    ("6E-701", "IndiGo", "Delhi", "DEL", "Bengaluru", "BLR", "2026-12-24", "05:50", "08:40", 0, None, 5500.0, 21),
    ("AI-501", "Air India", "Delhi", "DEL", "Bengaluru", "BLR", "2026-12-24", "09:45", "12:35", 0, None, 6800.0, 10),
    ("QP-411", "Akasa Air", "Delhi", "DEL", "Bengaluru", "BLR", "2026-12-24", "14:00", "18:20", 1, "Hyderabad", 4250.0, 19),
    ("UK-807", "Vistara", "Delhi", "DEL", "Bengaluru", "BLR", "2026-12-24", "20:30", "23:20", 0, None, 6100.0, 12),

    # --- New York (multiple airports: JFK, LGA, EWR) -> Chicago (ORD, MDW) ---
    ("DL-401", "Delta", "New York", "JFK", "Chicago", "ORD", "2026-12-24", "07:00", "08:45", 0, None, 215.0, 14),
    ("AA-118", "American Airlines", "New York", "LGA", "Chicago", "ORD", "2026-12-24", "08:30", "10:15", 0, None, 195.0, 11),
    ("WN-509", "Southwest", "New York", "LGA", "Chicago", "MDW", "2026-12-24", "13:15", "17:05", 1, "Columbus", 139.0, 20),
    ("UA-214", "United", "New York", "EWR", "Chicago", "ORD", "2026-12-24", "17:45", "19:30", 0, None, 230.0, 9),
    ("B6-312", "JetBlue", "New York", "JFK", "Chicago", "ORD", "2026-12-25", "06:45", "08:30", 0, None, 185.0, 16),
    ("WN-512", "Southwest", "New York", "LGA", "Chicago", "MDW", "2026-12-25", "19:10", "22:55", 1, "Nashville", 149.0, 13),

    # --- New York (JFK, EWR) -> London (multiple airports: LHR, LGW) ---
    ("BA-178", "British Airways", "New York", "JFK", "London", "LHR", "2026-12-24", "08:00", "20:00", 0, None, 680.0, 8),
    ("VS-004", "Virgin Atlantic", "New York", "JFK", "London", "LHR", "2026-12-24", "18:30", "06:35", 0, None, 720.0, 12),
    ("UA-110", "United", "New York", "EWR", "London", "LHR", "2026-12-24", "20:00", "08:05", 0, None, 695.0, 10),
    ("DI-702", "Norse Atlantic", "New York", "JFK", "London", "LGW", "2026-12-24", "22:15", "12:50", 1, "Reykjavik", 440.0, 19),
    ("BA-174", "British Airways", "New York", "JFK", "London", "LHR", "2026-12-25", "19:00", "07:05", 0, None, 710.0, 15),
    ("EI-108", "Aer Lingus", "New York", "EWR", "London", "LGW", "2026-12-25", "17:25", "09:10", 1, "Dublin", 485.0, 14),
]


def init_db(db_path: Path = DB_PATH, *, seed_demo: bool = False) -> int:
    """Create database tables idempotently WITHOUT seeding demo flights in production.

    Pass `seed_demo=True` ONLY inside isolated automated tests.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS flights (
                flight_id TEXT PRIMARY KEY,
                airline TEXT NOT NULL,
                origin_city TEXT NOT NULL,
                origin_airport TEXT NOT NULL,
                dest_city TEXT NOT NULL,
                dest_airport TEXT NOT NULL,
                date TEXT NOT NULL,
                departure_time TEXT NOT NULL,
                arrival_time TEXT NOT NULL,
                stops INTEGER NOT NULL,
                layover_city TEXT,
                price REAL NOT NULL,
                seats_left INTEGER NOT NULL
            )
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS bookings (
                pnr TEXT PRIMARY KEY,
                flight_id TEXT NOT NULL,
                passenger_name TEXT NOT NULL,
                passengers INTEGER NOT NULL,
                phone TEXT NOT NULL,
                total_price REAL NOT NULL,
                status TEXT NOT NULL DEFAULT 'CONFIRMED',
                created_at TEXT NOT NULL,
                FOREIGN KEY (flight_id) REFERENCES flights (flight_id)
            )
            """
        )

        if seed_demo:
            conn.executemany(
                """
                INSERT OR IGNORE INTO flights (
                    flight_id, airline, origin_city, origin_airport,
                    dest_city, dest_airport, date, departure_time,
                    arrival_time, stops, layover_city, price, seats_left
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                SEED_FLIGHTS,
            )

        conn.commit()
        total = conn.execute("SELECT COUNT(*) FROM flights").fetchone()[0]

    return total


if __name__ == "__main__":
    import sys

    use_demo = "--demo-test-only" in sys.argv
    count = init_db(seed_demo=use_demo)
    label = " (DEMO TEST ONLY)" if use_demo else " (production empty schema)"
    print(f"Initialized {DB_PATH} with {count} flights{label}.")
