"""Automated tests for SerpApi Account API monitoring, analytics, quota protection, and security.

All tests here use injected mock transports (zero live SerpApi credits consumed).
Real live Account API verification is executed separately and reported honestly.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from fastapi.testclient import TestClient

import app.main as main_mod
from app.flight_engine.client import SerpApiFlightClient, mask_api_key
from app.flight_engine.exceptions import NetworkError, RequestTimeoutError
from app.flight_engine.serpapi_monitor import OFFICIAL_LINKS, SerpApiMonitor, compute_quota_state

FAKE_SECRET = "sk_test_supersecret_value_1234567890abcdef"
FAKE_EMAIL = "private-user@example.com"
FAKE_ACCOUNT_ID = "acc_998877665544"


def _sample_account_payload(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "account_id": FAKE_ACCOUNT_ID,
        "api_key": FAKE_SECRET,
        "account_email": FAKE_EMAIL,
        "account_status": "Active",
        "plan_id": "free",
        "plan_name": "Free Plan",
        "plan_monthly_price": 0.0,
        "plan_renewal_date": "2027-01-24",
        "searches_per_month": 250,
        "plan_searches_left": 200,
        "extra_credits": 15,
        "total_searches_left": 215,
        "this_month_usage": 50,
        "this_hour_searches": 3,
        "last_hour_searches": 5,
        "account_rate_limit_per_hour": 250,
    }
    data.update(overrides)
    return data


def _make_async_transport(handler):
    async def _tr(path: str, params: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any]]:
        return await handler(path, params, timeout)
    return _tr


class TestSerpApiMonitorStates:
    def test_valid_key_sync_maps_official_fields_and_redacts_secrets(self) -> None:
        calls = 0

        async def handler(path, params, timeout):
            nonlocal calls
            calls += 1
            assert path == "/account.json"
            assert params["api_key"] == FAKE_SECRET
            return 200, _sample_account_payload()

        client = SerpApiFlightClient(
            api_key=FAKE_SECRET,
            async_transport=_make_async_transport(handler),
            backoff_base_seconds=0.01,
        )
        monitor = SerpApiMonitor(client, cache_ttl_seconds=60.0)

        status = asyncio.run(monitor.get_status())
        usage = asyncio.run(monitor.get_usage())

        assert calls == 1  # second call served from shared 60s cache!
        assert status["connection_status"] == "connected"
        assert status["source"] == "serpapi_account_api"
        assert status["plan_name"] == "Free Plan"
        assert status["plan_id"] == "free"
        assert status["account_status"] == "Active"
        assert status["plan_renewal_date"] == "2027-01-24"
        assert status["masked_api_key"] == mask_api_key(FAKE_SECRET)
        assert status["cached"] is False
        assert status["links"] == OFFICIAL_LINKS

        assert usage["cached"] is True
        assert usage["searches_per_month"] == 250
        assert usage["this_month_usage"] == 50
        assert usage["plan_searches_left"] == 200
        assert usage["extra_credits"] == 15
        assert usage["total_searches_left"] == 215
        assert usage["this_hour_searches"] == 3
        assert usage["last_hour_searches"] == 5
        assert usage["account_rate_limit_per_hour"] == 250
        assert usage["quota_utilization_pct"] == 20.0
        assert usage["quota_warning_level"] == "ok"

        blob = json.dumps({"status": status, "usage": usage})
        assert FAKE_SECRET not in blob
        assert FAKE_EMAIL not in blob
        assert FAKE_ACCOUNT_ID not in blob

    def test_missing_api_key_makes_zero_http_calls(self) -> None:
        calls = 0

        async def handler(path, params, timeout):
            nonlocal calls
            calls += 1
            return 200, _sample_account_payload()

        client = SerpApiFlightClient(api_key="", async_transport=_make_async_transport(handler))
        monitor = SerpApiMonitor(client, cache_ttl_seconds=60.0)
        status = asyncio.run(monitor.get_status())

        assert calls == 0
        assert status["connection_status"] == "missing_key"
        assert status["api_key_configured"] is False
        assert status["masked_api_key"] is None
        assert status["plan_name"] is None

    @pytest.mark.parametrize("http_status", [401, 403])
    def test_invalid_api_key_no_retry_and_no_secret_leak(self, http_status: int) -> None:
        calls = 0

        async def handler(path, params, timeout):
            nonlocal calls
            calls += 1
            return http_status, {"error": f"Invalid API key: {FAKE_SECRET}"}

        client = SerpApiFlightClient(
            api_key=FAKE_SECRET,
            async_transport=_make_async_transport(handler),
            backoff_base_seconds=0.01,
        )
        monitor = SerpApiMonitor(client, cache_ttl_seconds=60.0)
        res = asyncio.run(monitor.refresh())

        assert calls == 1  # never retried auth failures AND refresh does single call!
        assert res["status"]["connection_status"] == "auth_error"
        assert FAKE_SECRET not in json.dumps(res)

    def test_rate_limit_retries_once_then_reports_rate_limited(self) -> None:
        calls = 0

        async def handler(path, params, timeout):
            nonlocal calls
            calls += 1
            return 429, {"error": f"Too many requests for key={FAKE_SECRET}"}

        client = SerpApiFlightClient(
            api_key=FAKE_SECRET,
            async_transport=_make_async_transport(handler),
            backoff_base_seconds=0.01,
        )
        monitor = SerpApiMonitor(client, cache_ttl_seconds=60.0)
        status = asyncio.run(monitor.get_status())

        assert calls == 2  # initial + 1 bounded retry
        assert status["connection_status"] == "rate_limited"
        assert FAKE_SECRET not in json.dumps(status)

    def test_network_failure_and_timeout_handled_gracefully(self) -> None:
        async def net_handler(path, params, timeout):
            raise NetworkError(f"Connection reset for {FAKE_SECRET}", extra_secrets=(FAKE_SECRET,))

        async def to_handler(path, params, timeout):
            raise RequestTimeoutError("Timed out after 10s")

        c_net = SerpApiFlightClient(
            api_key=FAKE_SECRET,
            async_transport=_make_async_transport(net_handler),
            backoff_base_seconds=0.01,
        )
        st_net = asyncio.run(SerpApiMonitor(c_net).get_status())
        assert st_net["connection_status"] == "network_error"
        assert FAKE_SECRET not in json.dumps(st_net)

        c_to = SerpApiFlightClient(
            api_key=FAKE_SECRET,
            async_transport=_make_async_transport(to_handler),
            backoff_base_seconds=0.01,
        )
        st_to = asyncio.run(SerpApiMonitor(c_to).get_status())
        assert st_to["connection_status"] == "timeout"

    def test_missing_response_fields_stay_none_never_fabricated(self) -> None:
        async def handler(path, params, timeout):
            return 200, {"plan_name": "Custom Plan"}

        client = SerpApiFlightClient(api_key=FAKE_SECRET, async_transport=_make_async_transport(handler))
        usage = asyncio.run(SerpApiMonitor(client).get_usage())

        assert usage["plan_name"] == "Custom Plan"
        assert usage["searches_per_month"] is None
        assert usage["this_month_usage"] is None
        assert usage["total_searches_left"] is None
        assert usage["plan_renewal_date"] is None
        assert usage["quota_utilization_pct"] is None
        assert usage["quota_warning_level"] == "unknown"

    @pytest.mark.parametrize(
        ("used", "limit", "left", "expected_level", "expected_exhausted"),
        [
            (100, 250, 150, "ok", False),
            (188, 250, 62, "warning_75", False),
            (225, 250, 25, "critical_90", False),
            (250, 250, 0, "exhausted", True),
            (260, 250, 0, "exhausted", True),
        ],
    )
    def test_quota_warnings_at_75_90_100(self, used, limit, left, expected_level, expected_exhausted) -> None:
        q = compute_quota_state({
            "searches_per_month": limit,
            "this_month_usage": used,
            "total_searches_left": left,
            "plan_searches_left": left,
        })
        assert q["warning_level"] == expected_level
        assert q["is_exhausted"] is expected_exhausted

    def test_concurrent_refresh_coalesces_to_single_upstream_call(self) -> None:
        calls = 0

        async def handler(path, params, timeout):
            nonlocal calls
            calls += 1
            await asyncio.sleep(0.05)
            return 200, _sample_account_payload(this_month_usage=25, total_searches_left=225)

        client = SerpApiFlightClient(api_key=FAKE_SECRET, async_transport=_make_async_transport(handler))
        monitor = SerpApiMonitor(client, cache_ttl_seconds=60.0)

        async def _run():
            return await asyncio.gather(
                monitor.get_status(),
                monitor.get_usage(),
                monitor.get_status(),
            )

        asyncio.run(_run())
        assert calls == 1


class TestLocalFlightAnalytics:
    def test_tracks_cache_hits_misses_latency_errors_and_redacts_activity(self) -> None:
        call_num = 0

        def sync_handler(path, params, timeout):
            nonlocal call_num
            call_num += 1
            if call_num == 1:
                return 200, {"best_flights": [], "other_flights": []}
            if call_num == 2:
                raise RequestTimeoutError("timeout")
            return 429, {"error": f"rate limit {FAKE_SECRET}"}

        client = SerpApiFlightClient(
            api_key=FAKE_SECRET,
            sync_transport=sync_handler,
            max_retries=0,
            min_request_interval_seconds=0.0,
        )
        p_ok = {"engine": "google_flights", "departure_id": "DEL", "arrival_id": "BKK", "outbound_date": "2027-03-10", "type": "2"}
        client.search_flights(p_ok)  # miss -> ok
        client.search_flights(p_ok)  # cache hit!
        with pytest.raises(RequestTimeoutError):
            client.search_flights({**p_ok, "outbound_date": "2027-03-11"})
        with pytest.raises(Exception):
            client.search_flights({**p_ok, "outbound_date": "2027-03-12"})

        snap = client.get_analytics_snapshot()
        assert snap["source"] == "local_runtime_metrics"
        assert snap["cache_hits"] == 1
        assert snap["cache_misses"] == 3
        assert snap["cache_hit_pct"] == 25.0
        assert snap["estimated_credits_saved"] == 1
        assert snap["successful_requests"] == 1
        assert snap["failed_requests"] == 2
        assert snap["timeout_errors"] == 1
        assert snap["rate_limit_errors"] == 1
        assert snap["last_latency_ms"] >= 0.0
        assert len(snap["recent_activity"]) == 4
        assert FAKE_SECRET not in json.dumps(snap)
        assert all("api_key" not in a for a in snap["recent_activity"])


class TestSerpApiRoutesAndSecurity:
    def test_endpoints_require_token_when_admin_token_configured(self, monkeypatch) -> None:
        async def handler(path, params, timeout):
            return 200, _sample_account_payload()

        fake_client = SerpApiFlightClient(api_key=FAKE_SECRET, async_transport=_make_async_transport(handler))
        fake_monitor = SerpApiMonitor(fake_client, cache_ttl_seconds=60.0)
        monkeypatch.setattr(main_mod, "serpapi_monitor", fake_monitor)
        monkeypatch.setenv("ADMIN_API_TOKEN", "my-admin-secret-xyz")

        client = TestClient(main_mod.app)
        for method, path in [
            ("GET", "/api/serpapi/status"),
            ("GET", "/api/serpapi/usage"),
            ("GET", "/api/serpapi/analytics"),
            ("POST", "/api/serpapi/refresh"),
        ]:
            r_no_auth = client.request(method, path)
            assert r_no_auth.status_code == 401
            r_bad_auth = client.request(method, path, headers={"Authorization": "Bearer wrong"})
            assert r_bad_auth.status_code == 401

        r_bearer = client.get("/api/serpapi/status", headers={"Authorization": "Bearer my-admin-secret-xyz"})
        assert r_bearer.status_code == 200
        assert r_bearer.json()["connection_status"] == "connected"
        assert FAKE_SECRET not in r_bearer.text

        r_header = client.post("/api/serpapi/refresh", headers={"X-Admin-Token": "my-admin-secret-xyz"})
        assert r_header.status_code == 200
        assert FAKE_SECRET not in r_header.text
        assert FAKE_EMAIL not in r_header.text

    def test_remote_client_blocked_with_403_when_no_admin_token(self, monkeypatch) -> None:
        monkeypatch.delenv("ADMIN_API_TOKEN", raising=False)
        remote_client = TestClient(main_mod.app, client=("203.0.113.99", 50000))
        r = remote_client.get("/api/serpapi/status")
        assert r.status_code == 403

    def test_dashboard_html_contains_serpapi_monitor_and_preserves_existing_routes(self, monkeypatch) -> None:
        monkeypatch.delenv("ADMIN_API_TOKEN", raising=False)
        client = TestClient(main_mod.app)
        r = client.get("/")
        assert r.status_code == 200
        assert "SerpApi Account &amp; Quota Monitor" in r.text
        assert "https://serpapi.com/dashboard" in r.text
        assert "https://serpapi.com/account-api" in r.text
        assert FAKE_SECRET not in r.text
        assert client.get("/health").status_code == 200
        assert client.get("/api/engine/status").status_code == 200
        assert client.get("/api/flights").status_code == 200
        assert client.get("/api/bookings").status_code == 200
        assert client.get("/api/sms-log").status_code == 200
