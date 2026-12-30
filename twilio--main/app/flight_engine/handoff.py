"""Secure, short-lived booking-link handoff store with optional SQLite persistence.

Google Flights Booking Options API frequently returns an HTTP POST `booking_request`
(`url` + raw `post_data`) rather than a clickable GET URL. This module stores those
provider payloads briefly behind an unguessable token and renders a safe, non-auto-purchasing
HTML interstitial page so a user can open the partner checkout from a normal browser link.

When `db_path` is provided, unexpired records survive normal server restarts while expired
records are purged automatically. No raw `booking_token` is ever stored or exposed.
"""

from __future__ import annotations

import html
import json
import secrets
import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path
from urllib.parse import parse_qsl, urlencode

from pydantic import BaseModel, ConfigDict

from app.flight_engine.models import BookingOption, BookingRequestSpec
from app.flight_engine.security import is_safe_http_url

DEFAULT_HANDOFF_DB_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "handoffs.db"


class BookingHandoffRecord(BaseModel):
    """Short-lived server-side record backing `/book/{handoff_id}`."""

    model_config = ConfigDict(frozen=True)

    handoff_id: str
    owner_session_id: str
    partner_name: str
    is_airline: bool
    route_label: str
    price_label: str
    method: str
    target_url: str
    post_data: str | None = None
    exact_form_fields: list[tuple[str, str]] | None = None
    fallback_search_url: str | None = None
    created_at_epoch: float
    expires_at_epoch: float


def _extract_exact_form_fields(post_data: str | None) -> list[tuple[str, str]] | None:
    """Return `(key, value)` pairs ONLY if `urlencode(pairs)` matches `post_data` verbatim.

    This ensures we never decode, re-encode, or corrupt provider-supplied `post_data`.
    """
    if not post_data:
        return None
    pairs = parse_qsl(post_data, keep_blank_values=True, strict_parsing=False)
    if not pairs:
        return None
    if urlencode(pairs) == post_data:
        return pairs
    return None


class BookingHandoffStore:
    """Thread-safe, TTL-expiring, bounded store with optional SQLite durability."""

    def __init__(
        self,
        ttl_seconds: float = 600.0,
        max_entries: int = 500,
        db_path: Path | None = None,
    ) -> None:
        self._ttl = max(30.0, float(ttl_seconds))
        self._max_entries = max(10, int(max_entries))
        self._db_path = Path(db_path) if db_path is not None else None
        self._records: dict[str, BookingHandoffRecord] = {}
        self._lock = threading.Lock()
        if self._db_path is not None:
            self._init_db()

    @property
    def ttl_seconds(self) -> int:
        return int(self._ttl)

    @property
    def persistent(self) -> bool:
        return self._db_path is not None

    def _connect(self) -> sqlite3.Connection:
        assert self._db_path is not None
        conn = sqlite3.connect(self._db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_db(self) -> None:
        assert self._db_path is not None
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA auto_vacuum=INCREMENTAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS booking_handoffs (
                    handoff_id TEXT PRIMARY KEY,
                    owner_session_id TEXT NOT NULL,
                    partner_name TEXT NOT NULL,
                    is_airline INTEGER NOT NULL,
                    route_label TEXT NOT NULL,
                    price_label TEXT NOT NULL,
                    method TEXT NOT NULL,
                    target_url TEXT NOT NULL,
                    post_data TEXT,
                    exact_form_fields_json TEXT,
                    fallback_search_url TEXT,
                    created_at_epoch REAL NOT NULL,
                    expires_at_epoch REAL NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_handoff_expires ON booking_handoffs(expires_at_epoch)"
            )
            conn.commit()
        self._purge_db_expired(time.time())

    def _purge_db_expired(self, now: float) -> None:
        if self._db_path is None:
            return
        with closing(self._connect()) as conn:
            conn.execute("DELETE FROM booking_handoffs WHERE expires_at_epoch <= ?", (now,))
            total = conn.execute("SELECT COUNT(*) FROM booking_handoffs").fetchone()[0]
            if total > self._max_entries:
                excess = total - self._max_entries
                conn.execute(
                    """
                    DELETE FROM booking_handoffs WHERE handoff_id IN (
                        SELECT handoff_id FROM booking_handoffs
                        ORDER BY created_at_epoch ASC LIMIT ?
                    )
                    """,
                    (excess,),
                )
            conn.commit()
            conn.execute("PRAGMA incremental_vacuum(32);")

    def _evict_locked(self, now: float) -> None:
        expired = [hid for hid, rec in self._records.items() if now >= rec.expires_at_epoch]
        for hid in expired:
            del self._records[hid]
        if len(self._records) > self._max_entries:
            oldest = sorted(self._records.items(), key=lambda kv: kv[1].created_at_epoch)
            for hid, _ in oldest[: len(self._records) - self._max_entries]:
                del self._records[hid]

    def create(
        self,
        *,
        owner_session_id: str,
        option: BookingOption,
        request_spec: BookingRequestSpec,
        route_label: str,
        fallback_search_url: str | None = None,
    ) -> BookingHandoffRecord:
        if not is_safe_http_url(request_spec.url):
            raise ValueError("Refusing to create handoff for unsafe target URL.")

        now = time.time()
        handoff_id = secrets.token_urlsafe(24)
        price_label = (
            f"{option.currency or ''} {option.price:,.2f}".strip()
            if option.price is not None
            else "Price confirmed on partner site"
        )
        safe_fallback = (
            fallback_search_url
            if fallback_search_url and is_safe_http_url(fallback_search_url)
            else None
        )
        exact_fields = (
            _extract_exact_form_fields(request_spec.post_data)
            if request_spec.method == "POST"
            else None
        )

        record = BookingHandoffRecord(
            handoff_id=handoff_id,
            owner_session_id=owner_session_id,
            partner_name=option.book_with,
            is_airline=option.is_airline,
            route_label=route_label,
            price_label=price_label,
            method=request_spec.method,
            target_url=request_spec.url,
            post_data=request_spec.post_data,
            exact_form_fields=exact_fields,
            fallback_search_url=safe_fallback,
            created_at_epoch=now,
            expires_at_epoch=now + self._ttl,
        )
        with self._lock:
            self._evict_locked(now)
            self._records[handoff_id] = record
            if self._db_path is not None:
                fields_json = (
                    json.dumps(exact_fields, ensure_ascii=False)
                    if exact_fields is not None
                    else None
                )
                with closing(self._connect()) as conn:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO booking_handoffs (
                            handoff_id, owner_session_id, partner_name, is_airline,
                            route_label, price_label, method, target_url, post_data,
                            exact_form_fields_json, fallback_search_url,
                            created_at_epoch, expires_at_epoch
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            record.handoff_id,
                            record.owner_session_id,
                            record.partner_name,
                            1 if record.is_airline else 0,
                            record.route_label,
                            record.price_label,
                            record.method,
                            record.target_url,
                            record.post_data,
                            fields_json,
                            record.fallback_search_url,
                            record.created_at_epoch,
                            record.expires_at_epoch,
                        ),
                    )
                    conn.commit()
                self._purge_db_expired(now)
        return record

    def _row_to_record(self, row: sqlite3.Row) -> BookingHandoffRecord:
        fields_raw = row["exact_form_fields_json"]
        parsed_fields = (
            [(str(k), str(v)) for k, v in json.loads(fields_raw)]
            if fields_raw
            else None
        )
        return BookingHandoffRecord(
            handoff_id=row["handoff_id"],
            owner_session_id=row["owner_session_id"],
            partner_name=row["partner_name"],
            is_airline=bool(row["is_airline"]),
            route_label=row["route_label"],
            price_label=row["price_label"],
            method=row["method"],
            target_url=row["target_url"],
            post_data=row["post_data"],
            exact_form_fields=parsed_fields,
            fallback_search_url=row["fallback_search_url"],
            created_at_epoch=float(row["created_at_epoch"]),
            expires_at_epoch=float(row["expires_at_epoch"]),
        )

    def get(self, handoff_id: str) -> tuple[BookingHandoffRecord | None, str]:
        """Return `(record, status)` where status is `'ok'`, `'expired'`, or `'not_found'`."""
        hid = (handoff_id or "").strip()
        if not hid:
            return None, "not_found"
        now = time.time()
        with self._lock:
            rec = self._records.get(hid)
            if rec is not None:
                if now >= rec.expires_at_epoch:
                    del self._records[hid]
                    if self._db_path is not None:
                        with closing(self._connect()) as conn:
                            conn.execute("DELETE FROM booking_handoffs WHERE handoff_id = ?", (hid,))
                            conn.commit()
                    return None, "expired"
                return rec, "ok"

            if self._db_path is not None:
                with closing(self._connect()) as conn:
                    row = conn.execute(
                        "SELECT * FROM booking_handoffs WHERE handoff_id = ?", (hid,)
                    ).fetchone()
                    if row is None:
                        return None, "not_found"
                    loaded = self._row_to_record(row)
                    if now >= loaded.expires_at_epoch:
                        conn.execute("DELETE FROM booking_handoffs WHERE handoff_id = ?", (hid,))
                        conn.commit()
                        return None, "expired"
                self._records[hid] = loaded
                return loaded, "ok"

            return None, "not_found"

    def count(self) -> int:
        now = time.time()
        with self._lock:
            self._evict_locked(now)
            if self._db_path is not None:
                self._purge_db_expired(now)
                with closing(self._connect()) as conn:
                    return int(conn.execute("SELECT COUNT(*) FROM booking_handoffs").fetchone()[0])
            return len(self._records)


def render_handoff_html(record: BookingHandoffRecord) -> str:
    """Render a secure, explicit-click HTML interstitial for a verified booking option."""
    partner = html.escape(record.partner_name)
    partner_type = "Airline" if record.is_airline else "Booking Partner (OTA)"
    route = html.escape(record.route_label)
    price = html.escape(record.price_label)
    target = html.escape(record.target_url, quote=True)
    remaining_secs = max(0, int(record.expires_at_epoch - time.time()))
    remaining_min = max(1, (remaining_secs + 59) // 60)

    if record.method == "GET":
        action_block = (
            f'<a class="btn" href="{target}" rel="noopener noreferrer">Continue to {partner}</a>'
            f'<p class="note">Direct HTTP GET booking link supplied by Google Flights.</p>'
        )
    elif record.exact_form_fields:
        inputs = "\n".join(
            f'<input type="hidden" name="{html.escape(k, quote=True)}" value="{html.escape(v, quote=True)}">'
            for k, v in record.exact_form_fields
        )
        action_block = (
            f'<form method="POST" action="{target}" enctype="application/x-www-form-urlencoded" rel="noopener noreferrer">'
            f"{inputs}"
            f'<button class="btn" type="submit">Continue to {partner}</button>'
            f"</form>"
            f'<p class="note">Provider requires an HTTP POST handoff. Exact verified payload preserved.</p>'
        )
    else:
        fallback_btn = ""
        if record.fallback_search_url:
            fb = html.escape(record.fallback_search_url, quote=True)
            fallback_btn = (
                f'<a class="btn" href="{fb}" rel="noopener noreferrer">'
                f"Open Google Flights Search (Fallback)</a>"
            )
        action_block = (
            '<div class="warn">'
            "The provider requires a raw POST payload whose exact byte encoding cannot be "
            "guaranteed through a standard browser form submission. To avoid corrupting the "
            "provider payload, please open the verified Google Flights search page below."
            "</div>"
            f"{fallback_btn}"
        )

    fallback_footer = ""
    if record.fallback_search_url and (record.method == "GET" or record.exact_form_fields):
        fb = html.escape(record.fallback_search_url, quote=True)
        fallback_footer = (
            f'<p class="fallback">Fallback if partner link expires: '
            f'<a href="{fb}" rel="noopener noreferrer">Open Google Flights search results</a></p>'
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="referrer" content="no-referrer">
<title>Booking Handoff — {partner}</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #f8fafc;
         display: flex; align-items: center; justify-content: center; min-height: 100vh; margin: 0; padding: 16px; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 14px; max-width: 480px;
           width: 100%; padding: 28px; box-shadow: 0 18px 40px rgba(0,0,0,0.4); }}
  h1 {{ font-size: 1.25rem; margin: 0 0 8px; }}
  .meta {{ color: #cbd5e1; font-size: 0.95rem; margin: 6px 0; }}
  .price {{ font-size: 1.4rem; font-weight: 700; color: #38bdf8; margin: 14px 0; }}
  .btn {{ display: inline-block; background: #0284c7; color: #fff; text-decoration: none; border: none;
          border-radius: 8px; padding: 12px 18px; font-size: 1rem; font-weight: 600; cursor: pointer; margin-top: 10px; }}
  .btn:hover {{ background: #0369a1; }}
  .note, .fallback {{ color: #94a3b8; font-size: 0.85rem; margin-top: 14px; line-height: 1.4; }}
  .fallback a {{ color: #7dd3fc; }}
  .warn {{ background: #451a03; border: 1px solid #b45309; color: #fde68a; border-radius: 8px;
           padding: 12px; font-size: 0.9rem; margin: 12px 0; line-height: 1.45; }}
  .badge {{ display: inline-block; background: #0f766e; color: #ccfbf1; font-size: 0.75rem;
            padding: 3px 8px; border-radius: 999px; margin-bottom: 10px; }}
</style>
</head>
<body>
  <div class="card">
    <span class="badge">{partner_type} &bull; Link expires in ~{remaining_min} min</span>
    <h1>{partner}</h1>
    <div class="meta">Route: <strong>{route}</strong></div>
    <div class="price">{price}</div>
    <p class="meta">Clicking below opens the booking partner page. No ticket is purchased automatically.</p>
    {action_block}
    {fallback_footer}
  </div>
</body>
</html>"""


def render_error_html(title: str, message: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="referrer" content="no-referrer">
<title>{html.escape(title)}</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #f8fafc;
         display: flex; align-items: center; justify-content: center; min-height: 100vh; margin: 0; padding: 16px; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 14px; max-width: 460px; width: 100%; padding: 28px; }}
  h1 {{ font-size: 1.2rem; margin: 0 0 10px; color: #f87171; }}
  p {{ color: #cbd5e1; font-size: 0.95rem; line-height: 1.5; }}
</style>
</head>
<body>
  <div class="card">
    <h1>{html.escape(title)}</h1>
    <p>{html.escape(message)}</p>
  </div>
</body>
</html>"""


HANDOFF_SECURITY_HEADERS: dict[str, str] = {
    "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
    "Pragma": "no-cache",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Content-Security-Policy": (
        "default-src 'none'; style-src 'unsafe-inline'; form-action https:; "
        "base-uri 'none'; frame-ancestors 'none'"
    ),
}
