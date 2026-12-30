"""Async SerpApi Account API monitor with shared 60s caching, coalescing, and quota warnings.

Uses only the existing `SERPAPI_API_KEY` via `SerpApiFlightClient.aget_account_info()`.
Account API calls consume ZERO flight search credits.
Strictly redacts all credentials and private account identifiers (`api_key`, `account_email`, `account_id`).
"""

from __future__ import annotations

import asyncio
import time
from datetime import datetime, timezone
from typing import Any

from app.flight_engine.client import SerpApiFlightClient
from app.flight_engine.exceptions import (
    AuthenticationError,
    NetworkError,
    ProviderError,
    QuotaExhaustedError,
    RateLimitError,
    RequestTimeoutError,
)
from app.flight_engine.security import redact_secrets

OFFICIAL_LINKS: dict[str, str] = {
    "dashboard": "https://serpapi.com/dashboard",
    "account_api": "https://serpapi.com/account-api",
    "google_flights_api": "https://serpapi.com/google-flights-api",
    "manage_api_key": "https://serpapi.com/manage-api-key",
}


def compute_quota_state(account: dict[str, Any] | None) -> dict[str, Any]:
    """Compute utilization percentage and warning level purely from real Account API data.

    Returns None values when fields are missing — never fabricates or hardcodes quotas.
    """
    if not account:
        return {
            "utilization_pct": None,
            "warning_level": "unknown",
            "warning_message": None,
            "is_exhausted": False,
        }

    limit = account.get("searches_per_month")
    used = account.get("this_month_usage")
    remaining = account.get("total_searches_left")
    if remaining is None:
        remaining = account.get("plan_searches_left")

    util_pct: float | None = None
    if isinstance(limit, (int, float)) and not isinstance(limit, bool) and limit > 0:
        if isinstance(used, (int, float)) and not isinstance(used, bool):
            util_pct = round(max(0.0, (float(used) / float(limit)) * 100.0), 1)
        elif isinstance(remaining, (int, float)) and not isinstance(remaining, bool):
            derived_used = max(0.0, float(limit) - float(remaining))
            util_pct = round((derived_used / float(limit)) * 100.0, 1)

    exhausted_by_left = (
        isinstance(remaining, (int, float))
        and not isinstance(remaining, bool)
        and remaining <= 0
    )
    exhausted_by_pct = util_pct is not None and util_pct >= 100.0

    if exhausted_by_left or exhausted_by_pct:
        return {
            "utilization_pct": 100.0 if (util_pct is None or util_pct >= 100.0) else util_pct,
            "warning_level": "exhausted",
            "warning_message": (
                "SerpApi search quota is exhausted (100%). Cached searches still work, "
                "but no new live searches can run until renewal. Credits are never purchased automatically."
            ),
            "is_exhausted": True,
        }
    if util_pct is not None and util_pct >= 90.0:
        return {
            "utilization_pct": util_pct,
            "warning_level": "critical_90",
            "warning_message": (
                f"Critical quota usage ({util_pct}%). Only {remaining} search credit(s) left this month."
            ),
            "is_exhausted": False,
        }
    if util_pct is not None and util_pct >= 75.0:
        return {
            "utilization_pct": util_pct,
            "warning_level": "warning_75",
            "warning_message": (
                f"High quota usage ({util_pct}%). {remaining} search credit(s) remaining this month."
            ),
            "is_exhausted": False,
        }
    return {
        "utilization_pct": util_pct,
        "warning_level": "ok" if util_pct is not None else "unknown",
        "warning_message": None,
        "is_exhausted": False,
    }


class SerpApiMonitor:
    """Shared async monitor caching official SerpApi Account API responses for 60 seconds."""

    def __init__(self, client: SerpApiFlightClient, *, cache_ttl_seconds: float = 60.0) -> None:
        self._client = client
        self._ttl = max(1.0, float(cache_ttl_seconds))
        self._lock = asyncio.Lock()
        self._account: dict[str, Any] | None = None
        self._last_sync_monotonic: float | None = None
        self._last_synced_at: str | None = None
        self._connection_status: str = "uninitialized"
        self._last_error: str | None = None

    def _is_cache_fresh(self) -> bool:
        if self._last_sync_monotonic is None or self._account is None:
            return False
        return (time.monotonic() - self._last_sync_monotonic) < self._ttl

    def _cache_age_seconds(self) -> float | None:
        if self._last_sync_monotonic is None:
            return None
        return round(max(0.0, time.monotonic() - self._last_sync_monotonic), 1)

    def _sanitize_error(self, msg: str) -> str:
        secrets = (self._client._api_key,) if self._client._api_key else ()
        return redact_secrets(msg, secrets)

    async def _sync_locked(self, *, force: bool = False) -> tuple[bool, bool]:
        """Returns (freshly_fetched, cache_hit). Caller must hold self._lock."""
        if not self._client.has_api_key:
            self._connection_status = "missing_key"
            self._last_error = "SERPAPI_API_KEY is not configured in environment or .env."
            return False, False

        if not force and self._is_cache_fresh():
            return False, True

        try:
            data = await self._client.aget_account_info(max_retries=1)
        except AuthenticationError as exc:
            self._connection_status = "auth_error"
            self._last_error = self._sanitize_error(str(exc))
            self._last_sync_monotonic = time.monotonic() - max(0.0, self._ttl - 20.0)
            return False, False
        except RateLimitError as exc:
            self._connection_status = "rate_limited"
            self._last_error = self._sanitize_error(str(exc))
            self._last_sync_monotonic = time.monotonic() - max(0.0, self._ttl - 20.0)
            return False, False
        except QuotaExhaustedError as exc:
            self._connection_status = "quota_exhausted"
            self._last_error = self._sanitize_error(str(exc))
            self._last_sync_monotonic = time.monotonic() - max(0.0, self._ttl - 20.0)
            return False, False
        except RequestTimeoutError as exc:
            self._connection_status = "timeout"
            self._last_error = self._sanitize_error(str(exc))
            self._last_sync_monotonic = time.monotonic() - max(0.0, self._ttl - 20.0)
            return False, False
        except NetworkError as exc:
            self._connection_status = "network_error"
            self._last_error = self._sanitize_error(str(exc))
            self._last_sync_monotonic = time.monotonic() - max(0.0, self._ttl - 20.0)
            return False, False
        except ProviderError as exc:
            self._connection_status = "error"
            self._last_error = self._sanitize_error(str(exc))
            self._last_sync_monotonic = time.monotonic() - max(0.0, self._ttl - 20.0)
            return False, False
        except Exception as exc:
            self._connection_status = "error"
            self._last_error = self._sanitize_error(f"Unexpected monitor error: {exc}")
            self._last_sync_monotonic = time.monotonic() - max(0.0, self._ttl - 20.0)
            return False, False

        self._account = data
        self._last_sync_monotonic = time.monotonic()
        self._last_synced_at = datetime.now(timezone.utc).isoformat()
        self._last_error = None
        quota = compute_quota_state(data)
        self._connection_status = "quota_exhausted" if quota["is_exhausted"] else "connected"
        return True, False

    async def ensure_synced(self, *, force: bool = False) -> tuple[bool, bool]:
        """Coalesced async sync honoring the 60-second Account API cache."""
        if not force and self._is_cache_fresh():
            return False, True
        async with self._lock:
            return await self._sync_locked(force=force)

    def _build_status(self, *, fetched: bool, cache_hit: bool) -> dict[str, Any]:
        acc = self._account or {}
        quota = compute_quota_state(self._account)
        return {
            "source": "serpapi_account_api",
            "api_key_configured": self._client.has_api_key,
            "masked_api_key": self._client.masked_api_key,
            "connection_status": self._connection_status,
            "account_status": acc.get("account_status"),
            "plan_id": acc.get("plan_id"),
            "plan_name": acc.get("plan_name"),
            "plan_monthly_price": acc.get("plan_monthly_price"),
            "plan_renewal_date": acc.get("plan_renewal_date"),
            "quota_warning_level": quota["warning_level"],
            "quota_warning_message": quota["warning_message"],
            "is_quota_exhausted": quota["is_exhausted"],
            "last_synced_at": self._last_synced_at,
            "last_error": self._last_error,
            "cached": cache_hit and not fetched,
            "cache_ttl_seconds": self._ttl,
            "cache_age_seconds": self._cache_age_seconds(),
            "latency_ms": acc.get("latency_ms"),
            "links": dict(OFFICIAL_LINKS),
        }

    def _build_usage(self, *, fetched: bool, cache_hit: bool) -> dict[str, Any]:
        acc = self._account or {}
        quota = compute_quota_state(self._account)
        return {
            "source": "serpapi_account_api",
            "connection_status": self._connection_status,
            "plan_name": acc.get("plan_name"),
            "searches_per_month": acc.get("searches_per_month"),
            "this_month_usage": acc.get("this_month_usage"),
            "plan_searches_left": acc.get("plan_searches_left"),
            "extra_credits": acc.get("extra_credits"),
            "total_searches_left": acc.get("total_searches_left"),
            "this_hour_searches": acc.get("this_hour_searches"),
            "last_hour_searches": acc.get("last_hour_searches"),
            "account_rate_limit_per_hour": acc.get("account_rate_limit_per_hour"),
            "plan_renewal_date": acc.get("plan_renewal_date"),
            "quota_utilization_pct": quota["utilization_pct"],
            "quota_warning_level": quota["warning_level"],
            "quota_warning_message": quota["warning_message"],
            "is_quota_exhausted": quota["is_exhausted"],
            "last_synced_at": self._last_synced_at,
            "last_error": self._last_error,
            "cached": cache_hit and not fetched,
            "cache_age_seconds": self._cache_age_seconds(),
            "links": dict(OFFICIAL_LINKS),
        }

    async def get_status(self, *, force_refresh: bool = False) -> dict[str, Any]:
        fetched, cache_hit = await self.ensure_synced(force=force_refresh)
        return self._build_status(fetched=fetched, cache_hit=cache_hit)

    async def get_usage(self, *, force_refresh: bool = False) -> dict[str, Any]:
        fetched, cache_hit = await self.ensure_synced(force=force_refresh)
        return self._build_usage(fetched=fetched, cache_hit=cache_hit)

    def get_analytics(self) -> dict[str, Any]:
        return self._client.get_analytics_snapshot()

    async def refresh(self) -> dict[str, Any]:
        # Perform exactly ONE Account API attempt even when upstream returns an error.
        fetched, cache_hit = await self.ensure_synced(force=True)
        return {
            "status": self._build_status(fetched=fetched, cache_hit=cache_hit),
            "usage": self._build_usage(fetched=fetched, cache_hit=cache_hit),
            "analytics": self.get_analytics(),
        }
