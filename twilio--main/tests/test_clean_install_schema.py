"""Regression tests verifying clean fresh-clone startup with missing/empty SQLite DB (zero demo seeding)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

import app.main as main_mod
from app.flights import search_flights


def test_fresh_missing_db_returns_empty_without_demo_data(tmp_path: Path, monkeypatch) -> None:
    fresh_db = tmp_path / "fresh_flights.db"
    assert not fresh_db.exists()

    # search_flights handles fresh missing DB cleanly and seeds zero demo rows.
    res = search_flights("Delhi", "Mumbai", "2027-02-10", db_path=fresh_db)
    assert res == {"count": 0, "flights": []}

    # /api/bookings handles fresh empty DB (no tables yet) cleanly -> 200 empty list.
    empty_db = tmp_path / "empty_schema.db"
    empty_db.touch()
    monkeypatch.setattr(main_mod, "DB_PATH", empty_db)
    monkeypatch.delenv("ADMIN_API_TOKEN", raising=False)
    resp = TestClient(main_mod.app).get("/api/bookings")
    assert resp.status_code == 200
    assert resp.json() == {"count": 0, "bookings": []}
