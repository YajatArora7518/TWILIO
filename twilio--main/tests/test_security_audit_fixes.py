"""Security audit regression tests: WS auth, single-use tickets, trusted proxies, CSWSH, session IDs."""

from __future__ import annotations

import re

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from twilio.request_validator import RequestValidator

import app.main as main_mod

TEST_TOKEN = "audit_admin_token_super_secret_001"
FAKE_TWILIO_TOKEN = "audit_twilio_auth_token_998877"


@pytest.fixture(autouse=True)
def _reset_stores() -> None:
    main_mod.rate_limiter.reset()
    main_mod.ws_ticket_store.reset()
    yield
    main_mod.rate_limiter.reset()
    main_mod.ws_ticket_store.reset()


class TestWebSocketAuthorizationAndCSWSH:
    def test_ws_rejects_missing_and_wrong_token_when_admin_token_set(self, monkeypatch) -> None:
        monkeypatch.setenv("ADMIN_API_TOKEN", TEST_TOKEN)
        client = TestClient(main_mod.app)

        with pytest.raises(WebSocketDisconnect) as exc1:
            with client.websocket_connect("/ws"):
                pass
        assert exc1.value.code == 1008

        with pytest.raises(WebSocketDisconnect) as exc2:
            with client.websocket_connect("/ws?token=wrong"):
                pass
        assert exc2.value.code == 1008

    def test_ws_accepts_valid_admin_token_via_bearer_and_query(self, monkeypatch) -> None:
        monkeypatch.setenv("ADMIN_API_TOKEN", TEST_TOKEN)
        client = TestClient(main_mod.app)

        with client.websocket_connect("/ws", headers={"Authorization": f"Bearer {TEST_TOKEN}"}) as ws:
            ws.send_text("[]")
            buf = ""
            for _ in range(20):
                d = ws.receive_json()
                buf += d.get("token", "")
                if d.get("last"):
                    break
            assert "Invalid message payload" in buf

        with client.websocket_connect(f"/ws?token={TEST_TOKEN}") as ws:
            ws.send_text("[]")
            assert ws.receive_json()["token"]

    def test_ws_rejects_remote_peer_when_admin_token_unset(self, monkeypatch) -> None:
        monkeypatch.delenv("ADMIN_API_TOKEN", raising=False)
        client = TestClient(main_mod.app, client=("203.0.113.77", 51234))
        with pytest.raises(WebSocketDisconnect) as exc:
            with client.websocket_connect("/ws"):
                pass
        assert exc.value.code == 1008

    def test_ws_rejects_untrusted_cross_site_origin(self, monkeypatch) -> None:
        monkeypatch.delenv("ADMIN_API_TOKEN", raising=False)
        monkeypatch.setenv("PUBLIC_BASE_URL", "https://assistant.example.test")
        client = TestClient(main_mod.app)
        with pytest.raises(WebSocketDisconnect) as exc:
            with client.websocket_connect("/ws", headers={"Origin": "https://evil.example.com"}):
                pass
        assert exc.value.code == 1008

    def test_twiml_mints_single_use_ws_ticket_and_blocks_replay(self, monkeypatch) -> None:
        monkeypatch.setenv("TWILIO_VALIDATE_SIGNATURE", "true")
        monkeypatch.setenv("TWILIO_AUTH_TOKEN", FAKE_TWILIO_TOKEN)
        monkeypatch.setenv("ADMIN_API_TOKEN", TEST_TOKEN)
        monkeypatch.setenv("PUBLIC_BASE_URL", "https://voice.example.test")

        params = {"CallSid": "CA_TICKET_LOCK_01", "From": "+15550001111"}
        sig = RequestValidator(FAKE_TWILIO_TOKEN).compute_signature("https://voice.example.test/twiml", params)

        client = TestClient(main_mod.app, client=("54.172.60.1", 443))
        resp = client.post("/twiml", data=params, headers={"X-Twilio-Signature": sig})
        assert resp.status_code == 200
        m = re.search(r'url="wss://voice\.example\.test/ws\?ticket=([^"]+)"', resp.text)
        assert m is not None
        ticket = m.group(1)

        # First use succeeds even without ADMIN_API_TOKEN
        with client.websocket_connect(f"/ws?ticket={ticket}") as ws:
            ws.send_text("[]")
            assert ws.receive_json()["token"]

        # Replay of the same ticket is rejected
        with pytest.raises(WebSocketDisconnect) as exc_replay:
            with client.websocket_connect(f"/ws?ticket={ticket}"):
                pass
        assert exc_replay.value.code == 1008

    def test_ws_message_rate_limit(self, monkeypatch) -> None:
        monkeypatch.delenv("ADMIN_API_TOKEN", raising=False)
        monkeypatch.setenv("WS_MAX_MSGS_PER_MIN", "5")
        client = TestClient(main_mod.app)
        with client.websocket_connect("/ws") as ws:
            for _ in range(5):
                ws.send_text("{}")  # ignored silently, counts toward rate limit
            ws.send_text("{}")
            buf = ""
            for _ in range(30):
                d = ws.receive_json()
                buf += d.get("token", "")
                if d.get("last"):
                    break
            assert "too quickly" in buf.lower()


class TestTrustedProxyAndRateLimitBypass:
    def test_spoofed_xff_ignored_when_trust_proxy_false(self, monkeypatch) -> None:
        monkeypatch.delenv("ADMIN_API_TOKEN", raising=False)
        monkeypatch.setenv("TRUST_PROXY_HEADERS", "false")
        monkeypatch.setenv("RATE_LIMIT_SMS_PER_MIN", "2")
        client = TestClient(main_mod.app)
        payload = {
            "phone": "+10000000000",
            "route": "DEL -> BOM",
            "provider_name": "IndiGo",
            "handoff_url": "http://127.0.0.1:8000/book/x",
            "consent": False,
        }
        assert client.post("/api/flights/send-sms", json=payload, headers={"X-Forwarded-For": "10.0.0.1"}).status_code == 400
        assert client.post("/api/flights/send-sms", json=payload, headers={"X-Forwarded-For": "10.0.0.2"}).status_code == 400
        # Different spoofed XFF must STILL be blocked because peer IP is unchanged!
        limited = client.post("/api/flights/send-sms", json=payload, headers={"X-Forwarded-For": "10.0.0.3"})
        assert limited.status_code == 429

    def test_spoofed_xff_cannot_impersonate_loopback(self, monkeypatch) -> None:
        monkeypatch.delenv("ADMIN_API_TOKEN", raising=False)
        monkeypatch.setenv("TRUST_PROXY_HEADERS", "true")
        monkeypatch.setenv("TRUSTED_PROXY_IPS", "127.0.0.1,::1")
        remote_client = TestClient(main_mod.app, client=("198.51.100.99", 40000))
        resp = remote_client.get("/api/bookings", headers={"X-Forwarded-For": "127.0.0.1"})
        assert resp.status_code == 403

    def test_trusted_proxy_uses_rightmost_untrusted_hop(self, monkeypatch) -> None:
        monkeypatch.setenv("ADMIN_API_TOKEN", TEST_TOKEN)
        monkeypatch.setenv("TRUST_PROXY_HEADERS", "true")
        monkeypatch.setenv("TRUSTED_PROXY_IPS", "127.0.0.1,testclient")
        monkeypatch.setenv("RATE_LIMIT_SMS_PER_MIN", "1")
        client = TestClient(main_mod.app)
        hdrs = {"Authorization": f"Bearer {TEST_TOKEN}"}
        payload = {
            "phone": "+10000000000",
            "route": "DEL -> BOM",
            "provider_name": "IndiGo",
            "handoff_url": "http://127.0.0.1:8000/book/x",
            "consent": False,
        }
        # Attacker prepends fake IP "1.1.1.1" before real IP "203.0.113.5"
        assert client.post("/api/flights/send-sms", json=payload, headers={**hdrs, "X-Forwarded-For": "1.1.1.1, 203.0.113.5"}).status_code == 400
        # Changing spoofed leftmost IP while real IP stays 203.0.113.5 must STILL rate limit!
        assert client.post("/api/flights/send-sms", json=payload, headers={**hdrs, "X-Forwarded-For": "2.2.2.2, 203.0.113.5"}).status_code == 429
        # Different real client IP gets its own bucket.
        assert client.post("/api/flights/send-sms", json=payload, headers={**hdrs, "X-Forwarded-For": "203.0.113.6"}).status_code == 400


class TestSessionValidationAndHeaders:
    @pytest.mark.parametrize("bad_sid", ["__voice__", "__default__", "../escape", "bad sid", "<script>"])
    def test_dashboard_rejects_reserved_or_malformed_session_ids(self, monkeypatch, bad_sid: str) -> None:
        monkeypatch.delenv("ADMIN_API_TOKEN", raising=False)
        client = TestClient(main_mod.app)
        assert client.get("/api/flights", params={"session_id": bad_sid}).status_code == 400
        assert client.post("/api/flights/reset", json={"session_id": bad_sid}).status_code == 400

    def test_dashboard_sets_x_frame_options_deny(self) -> None:
        resp = TestClient(main_mod.app).get("/")
        assert resp.headers.get("X-Frame-Options") == "DENY"
        assert resp.headers.get("X-Content-Type-Options") == "nosniff"
        assert resp.headers.get("Referrer-Policy") == "no-referrer"

    def test_sms_rejects_invalid_phone_format(self, monkeypatch) -> None:
        monkeypatch.delenv("ADMIN_API_TOKEN", raising=False)
        resp = TestClient(main_mod.app).post(
            "/api/flights/send-sms",
            json={
                "phone": "not-a-phone!",
                "route": "DEL -> BOM",
                "provider_name": "IndiGo",
                "handoff_url": "http://127.0.0.1:8000/book/x",
                "consent": True,
            },
        )
        assert resp.status_code == 400
        assert resp.json()["error_code"] == "invalid_phone"

    def test_twiml_escapes_malicious_host_header(self, monkeypatch) -> None:
        monkeypatch.setenv("TWILIO_VALIDATE_SIGNATURE", "false")
        monkeypatch.delenv("PUBLIC_BASE_URL", raising=False)
        resp = TestClient(main_mod.app).post(
            "/twiml",
            headers={"Host": 'evil.test"><injected'},
        )
        assert resp.status_code == 200
        assert "<injected" not in resp.text
        assert '"><' not in resp.text
