"""P0/P1 production-hardening regression tests (zero live Twilio or SerpApi credits).

Covers:
- Admin auth (401/200/403) across /api/bookings, /api/sms-log, /api/engine/status, /api/flights*, and /api/serpapi/*
- PII masking and secret redaction in /api/sms-log and /api/bookings
- Sliding-window rate limiting (429 + Retry-After) on search, SMS, and refresh endpoints
- Twilio /twiml X-Twilio-Signature validation (strict mode + local loopback-only fallback)
- Programmatic user-facing error, empty, loading, and round-trip states (mocked transports)
- Sole active local Qwen3 verification (gemini_active=False when AI_PROVIDER_MODE=local)
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from twilio.request_validator import RequestValidator

import app.main as main_mod
from app.flight_engine.client import SerpApiFlightClient
from app.flight_engine.exceptions import (
    AmbiguousLocationError,
    NetworkError,
    QuotaExhaustedError,
    RequestTimeoutError,
)
from app.flight_engine.live_board import LiveFlightBoard
from app.flight_engine.service import GlobalFlightSearchEngine
from app.llm_router import LLMRouter

TEST_TOKEN = "hardening_test_admin_token_xyz_987"
FAKE_TWILIO_TOKEN = "fake_twilio_auth_token_for_sig_test_1234"
FUTURE_DEP = (date.today() + timedelta(days=25)).isoformat()
FUTURE_RET = (date.today() + timedelta(days=32)).isoformat()
PAST_DATE = (date.today() - timedelta(days=5)).isoformat()


@pytest.fixture(autouse=True)
def _reset_rate_limiter() -> Any:
    main_mod.rate_limiter.reset()
    yield
    main_mod.rate_limiter.reset()


def _make_mock_engine(handler):
    client = SerpApiFlightClient(
        api_key="unit_test_serp_key_only",
        async_transport=handler,
        max_retries=0,
        min_request_interval_seconds=0.0,
    )
    return GlobalFlightSearchEngine(client=client)


def _sensitive_endpoints() -> list[tuple[str, str, dict[str, Any] | None]]:
    return [
        ("GET", "/api/bookings", None),
        ("GET", "/api/sms-log", None),
        ("GET", "/api/engine/status", None),
        ("GET", "/api/flights", None),
        ("GET", "/api/serpapi/status", None),
        ("GET", "/api/serpapi/usage", None),
        ("GET", "/api/serpapi/analytics", None),
        ("POST", "/api/serpapi/refresh", None),
        ("POST", "/api/flights/reset", {"session_id": "auth_check"}),
        (
            "POST",
            "/api/flights/search",
            {"origin": "DEL", "destination": "BOM", "departure_date": FUTURE_DEP, "session_id": "auth_check"},
        ),
        (
            "POST",
            "/api/flights/select-return",
            {"outbound_offer_id": "missing", "session_id": "auth_check"},
        ),
        (
            "POST",
            "/api/flights/booking-options",
            {"offer_id": "missing", "session_id": "auth_check"},
        ),
        (
            "POST",
            "/api/flights/send-sms",
            {
                "phone": "+10000000000",
                "route": "DEL -> BOM",
                "provider_name": "IndiGo",
                "handoff_url": "http://127.0.0.1:8000/book/abc",
                "consent": False,
            },
        ),
    ]


class TestEndpointAuthAndAuthorization:
    @pytest.mark.parametrize("method,path,body", _sensitive_endpoints())
    def test_token_configured_blocks_missing_and_wrong_token(
        self, monkeypatch, method: str, path: str, body: dict[str, Any] | None
    ) -> None:
        monkeypatch.setenv("ADMIN_API_TOKEN", TEST_TOKEN)
        client = TestClient(main_mod.app)

        resp_missing = client.request(method, path, json=body)
        assert resp_missing.status_code == 401, f"{method} {path} allowed without token"

        resp_wrong = client.request(method, path, json=body, headers={"Authorization": "Bearer wrong-token"})
        assert resp_wrong.status_code == 401, f"{method} {path} allowed with wrong token"

        resp_x_wrong = client.request(method, path, json=body, headers={"X-Admin-Token": "wrong-token"})
        assert resp_x_wrong.status_code == 401

    @pytest.mark.parametrize("method,path,body", _sensitive_endpoints())
    def test_token_configured_accepts_bearer_and_header(
        self, monkeypatch, method: str, path: str, body: dict[str, Any] | None
    ) -> None:
        monkeypatch.setenv("ADMIN_API_TOKEN", TEST_TOKEN)
        monkeypatch.setattr(main_mod, "live_board", LiveFlightBoard())

        async def _no_live_search(_req, force_refresh=False):
            raise NetworkError("mocked_in_auth_test")

        async def _no_live_serp(*_args, **_kwargs):
            return {"connection_status": "mocked", "status": {"connection_status": "mocked"}, "usage": {}, "analytics": {}}

        monkeypatch.setattr(main_mod.flight_engine, "asearch", _no_live_search)
        monkeypatch.setattr(main_mod.serpapi_monitor, "get_status", _no_live_serp)
        monkeypatch.setattr(main_mod.serpapi_monitor, "get_usage", _no_live_serp)
        monkeypatch.setattr(main_mod.serpapi_monitor, "refresh", _no_live_serp)

        client = TestClient(main_mod.app)

        r_bearer = client.request(method, path, json=body, headers={"Authorization": f"Bearer {TEST_TOKEN}"})
        assert r_bearer.status_code not in (401, 403), f"{method} {path} rejected valid Bearer"

        r_hdr = client.request(method, path, json=body, headers={"X-Admin-Token": TEST_TOKEN})
        assert r_hdr.status_code not in (401, 403), f"{method} {path} rejected valid X-Admin-Token"

    @pytest.mark.parametrize("method,path,body", _sensitive_endpoints())
    def test_token_unset_blocks_remote_non_loopback_clients(
        self, monkeypatch, method: str, path: str, body: dict[str, Any] | None
    ) -> None:
        monkeypatch.delenv("ADMIN_API_TOKEN", raising=False)
        client = TestClient(main_mod.app, client=("203.0.113.42", 54321))
        resp = client.request(method, path, json=body)
        assert resp.status_code == 403, f"{method} {path} allowed remote client without token"


class TestPiiAndSecretMasking:
    def test_sms_log_masks_phone_and_redacts_secrets(self, monkeypatch) -> None:
        monkeypatch.setenv("ADMIN_API_TOKEN", TEST_TOKEN)
        monkeypatch.setenv("SERPAPI_API_KEY", "sk_live_secret_value_abc123")
        raw_phone = "+919876543210"
        monkeypatch.setattr(
            main_mod,
            "sms_log",
            [
                {
                    "to": raw_phone,
                    "body": "Link: https://example.com/x?api_key=sk_live_secret_value_abc123",
                    "kind": "handoff",
                    "mode": "mock",
                }
            ],
        )
        client = TestClient(main_mod.app)
        resp = client.get("/api/sms-log", headers={"Authorization": f"Bearer {TEST_TOKEN}"})
        assert resp.status_code == 200
        msg = resp.json()["messages"][0]
        assert raw_phone not in msg["to"]
        assert "*" in msg["to"]
        assert msg["to"].endswith("3210")
        assert "sk_live_secret_value_abc123" not in msg["body"]
        # Ensure original in-memory entry was not mutated unexpectedly.
        assert main_mod.sms_log[0]["to"] == raw_phone

    def test_bookings_masks_phone(self, monkeypatch) -> None:
        monkeypatch.setenv("ADMIN_API_TOKEN", TEST_TOKEN)
        monkeypatch.setattr(
            main_mod,
            "_read_db",
            lambda _q, _p=(): [
                {
                    "pnr": "PNR123",
                    "flight_id": "6E-201",
                    "passenger_name": "Test User",
                    "passengers": 1,
                    "phone": "+919811223344",
                    "total_price": 5500,
                    "status": "CONFIRMED",
                    "created_at": "2026-12-26T10:00:00Z",
                }
            ],
        )
        client = TestClient(main_mod.app)
        resp = client.get("/api/bookings", headers={"X-Admin-Token": TEST_TOKEN})
        assert resp.status_code == 200
        row = resp.json()["bookings"][0]
        assert "+919811223344" not in row["phone"]
        assert "*" in row["phone"]
        assert row["phone"].endswith("3344")


class TestRateLimiting:
    def test_rate_limit_sms_returns_429_with_retry_after(self, monkeypatch) -> None:
        monkeypatch.delenv("ADMIN_API_TOKEN", raising=False)
        monkeypatch.setenv("RATE_LIMIT_SMS_PER_MIN", "2")
        client = TestClient(main_mod.app)
        payload = {
            "phone": "+10000000000",
            "route": "DEL -> BOM",
            "provider_name": "IndiGo",
            "handoff_url": "http://127.0.0.1:8000/book/x",
            "consent": False,
        }
        assert client.post("/api/flights/send-sms", json=payload).status_code == 400
        assert client.post("/api/flights/send-sms", json=payload).status_code == 400
        limited = client.post("/api/flights/send-sms", json=payload)
        assert limited.status_code == 429
        assert int(limited.headers["Retry-After"]) >= 1

    def test_rate_limit_search_returns_429_with_retry_after(self, monkeypatch) -> None:
        monkeypatch.delenv("ADMIN_API_TOKEN", raising=False)
        monkeypatch.setenv("RATE_LIMIT_SEARCH_PER_MIN", "2")
        client = TestClient(main_mod.app)
        bad_payload = {
            "origin": "DEL",
            "destination": "BOM",
            "departure_date": FUTURE_DEP,
            "trip_type": "round_trip",
            "session_id": "rl_test",
        }
        assert client.post("/api/flights/search", json=bad_payload).status_code == 400
        assert client.post("/api/flights/search", json=bad_payload).status_code == 400
        limited = client.post("/api/flights/search", json=bad_payload)
        assert limited.status_code == 429
        assert int(limited.headers["Retry-After"]) >= 1

    def test_rate_limit_serpapi_refresh_returns_429(self, monkeypatch) -> None:
        monkeypatch.delenv("ADMIN_API_TOKEN", raising=False)
        monkeypatch.setenv("RATE_LIMIT_REFRESH_PER_MIN", "1")

        async def _fake_refresh():
            return {"status": {"connection_status": "ok"}, "usage": {}, "analytics": {}}

        monkeypatch.setattr(main_mod.serpapi_monitor, "refresh", _fake_refresh)
        client = TestClient(main_mod.app)
        assert client.post("/api/serpapi/refresh").status_code == 200
        limited = client.post("/api/serpapi/refresh")
        assert limited.status_code == 429
        assert int(limited.headers["Retry-After"]) >= 1


class TestTwilioWebhookSignatureValidation:
    def test_strict_mode_rejects_missing_and_invalid_signature(self, monkeypatch) -> None:
        monkeypatch.setenv("TWILIO_VALIDATE_SIGNATURE", "true")
        monkeypatch.setenv("TWILIO_AUTH_TOKEN", FAKE_TWILIO_TOKEN)
        monkeypatch.setenv("PUBLIC_BASE_URL", "https://voice.example.test")

        client = TestClient(main_mod.app)
        assert client.post("/twiml", data={"CallSid": "CA123"}).status_code == 403
        assert (
            client.post(
                "/twiml",
                data={"CallSid": "CA123"},
                headers={"X-Twilio-Signature": "bad_signature"},
            ).status_code
            == 403
        )

    def test_strict_mode_accepts_valid_twilio_signature(self, monkeypatch) -> None:
        monkeypatch.setenv("TWILIO_VALIDATE_SIGNATURE", "true")
        monkeypatch.setenv("TWILIO_AUTH_TOKEN", FAKE_TWILIO_TOKEN)
        monkeypatch.setenv("PUBLIC_BASE_URL", "https://voice.example.test")

        params = {"CallSid": "CA_TEST_VALID_001", "From": "+15551234567"}
        sig = RequestValidator(FAKE_TWILIO_TOKEN).compute_signature("https://voice.example.test/twiml", params)

        client = TestClient(main_mod.app, client=("54.172.60.1", 443))
        resp = client.post("/twiml", data=params, headers={"X-Twilio-Signature": sig})
        assert resp.status_code == 200
        assert "ConversationRelay" in resp.text

    def test_strict_mode_without_auth_token_fails_closed(self, monkeypatch) -> None:
        monkeypatch.setenv("TWILIO_VALIDATE_SIGNATURE", "true")
        monkeypatch.delenv("TWILIO_AUTH_TOKEN", raising=False)
        client = TestClient(main_mod.app)
        resp = client.post("/twiml", data={"CallSid": "CA123"}, headers={"X-Twilio-Signature": "anything"})
        assert resp.status_code == 403

    def test_local_mode_allows_loopback_blocks_remote(self, monkeypatch) -> None:
        monkeypatch.setenv("TWILIO_VALIDATE_SIGNATURE", "false")
        local_client = TestClient(main_mod.app)
        assert local_client.post("/twiml", data={"CallSid": "CA123"}).status_code == 200

        remote_client = TestClient(main_mod.app, client=("198.51.100.10", 50000))
        assert remote_client.post("/twiml", data={"CallSid": "CA123"}).status_code == 403


class TestDashboardErrorEmptyAndRoundTripStates:
    def test_empty_state_and_error_mappings(self, monkeypatch) -> None:
        monkeypatch.delenv("ADMIN_API_TOKEN", raising=False)
        monkeypatch.setattr(main_mod, "live_board", LiveFlightBoard())
        client = TestClient(main_mod.app)

        # Empty state
        empty = client.get("/api/flights?session_id=fresh_tab")
        assert empty.status_code == 200
        assert empty.json()["status"] == "empty"
        assert empty.json()["flights"] == []

        # Past date -> 400
        r_past = client.post(
            "/api/flights/search",
            json={"origin": "DEL", "destination": "BOM", "departure_date": PAST_DATE, "session_id": "err_s"},
        )
        assert r_past.status_code == 400
        assert r_past.json()["error_code"] == "invalid_request"

        # Invalid airport -> 400
        r_air = client.post(
            "/api/flights/search",
            json={"origin": "ZZZINVALID", "destination": "BOM", "departure_date": FUTURE_DEP, "session_id": "err_s"},
        )
        assert r_air.status_code == 400
        assert r_air.json()["error_code"] == "invalid_airport"

        # Ambiguous location -> 409
        async def _raise_ambig(_req, force_refresh=False):
            raise AmbiguousLocationError(
                "Which city in Thailand?",
                query="Thailand",
                candidates=[{"city": "Bangkok", "iata": "BKK"}],
            )

        monkeypatch.setattr(main_mod.flight_engine, "asearch", _raise_ambig)
        r_amb = client.post(
            "/api/flights/search",
            json={"origin": "DEL", "destination": "Thailand", "departure_date": FUTURE_DEP, "session_id": "err_s"},
        )
        assert r_amb.status_code == 409
        assert r_amb.json()["error_code"] == "ambiguous_location"

        # Quota exhausted -> 429
        async def _raise_quota(_req, force_refresh=False):
            raise QuotaExhaustedError("Monthly quota reached.")

        monkeypatch.setattr(main_mod.flight_engine, "asearch", _raise_quota)
        r_q = client.post(
            "/api/flights/search",
            json={"origin": "DEL", "destination": "BOM", "departure_date": FUTURE_DEP, "session_id": "err_s"},
        )
        assert r_q.status_code == 429
        assert r_q.json()["error_code"] == "quota_exhausted"

        # Timeout -> 504
        async def _raise_timeout(_req, force_refresh=False):
            raise RequestTimeoutError("Provider timed out.")

        monkeypatch.setattr(main_mod.flight_engine, "asearch", _raise_timeout)
        r_t = client.post(
            "/api/flights/search",
            json={"origin": "DEL", "destination": "BOM", "departure_date": FUTURE_DEP, "session_id": "err_s"},
        )
        assert r_t.status_code == 504
        assert r_t.json()["error_code"] == "timeout"

        # Network error -> 502
        async def _raise_net(_req, force_refresh=False):
            raise NetworkError("Upstream unreachable.")

        monkeypatch.setattr(main_mod.flight_engine, "asearch", _raise_net)
        r_n = client.post(
            "/api/flights/search",
            json={"origin": "DEL", "destination": "BOM", "departure_date": FUTURE_DEP, "session_id": "err_s"},
        )
        assert r_n.status_code == 502
        assert r_n.json()["error_code"] == "network_error"

    def test_html_uses_admin_headers_and_detail_error_fallback(self) -> None:
        html = TestClient(main_mod.app).get("/").text
        assert 'fetch("/api/bookings", { headers: adminHeaders() })' in html
        assert 'fetch("/api/sms-log", { headers: adminHeaders() })' in html
        assert "data.message || data.detail" in html
        assert "No flights searched yet" in html
        assert "Searching live Google Flights via SerpApi..." in html
        assert "Fetching real returning flight options" in html
        assert "Fetching verified booking options" in html
        assert "Admin token required" in html


class TestLocalOnlyQwenConfiguration:
    def test_local_mode_never_activates_gemini(self, monkeypatch) -> None:
        monkeypatch.setenv("AI_PROVIDER_MODE", "local")
        monkeypatch.setenv("AUTO_PRIMARY_PROVIDER", "gemini")
        monkeypatch.setenv("LOCAL_LLM_MODEL", "qwen3:4b-instruct-2507-q4_K_M")
        router = LLMRouter()
        snap = router.status_snapshot()
        assert snap["provider_mode"] == "local"
        assert snap["default_provider"] == "local"
        assert snap["gemini_active"] is False
        assert snap["local_model"] == "qwen3:4b-instruct-2507-q4_K_M"
