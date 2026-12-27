"""Regression tests for QA Iteration 1 P0/P1 repairs."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import app.main as main_mod
from app.flight_engine.airports import COUNTRY_NAME_TO_CODE, AirportIndex
from app.flight_engine.guards import extract_explicit_budget
from app.llm_router import is_unsupported_language, normalize_speech_text
from app.sms import _send_sms, reset_sms_dedup, sms_log


@pytest.mark.parametrize(
    "utterance",
    [
        "Hola, quiero un vuelo a Madrid.",
        "Bonjour, je cherche un vol pour Paris.",
        "Hallo, ich brauche einen Flug nach Berlin.",
        "Ciao, voglio volare a Roma domani.",
        "Obrigado, quero um voo para Lisboa.",
        "Konnichiwa, Tokyo made no hikouki.",
        "Annyeonghaseyo, Seoul hanggongpyeon.",
        "Privet, mne nuzhen bilet v Moskvu.",
        "Salam, uridu rihla ila Dubai.",
        "Merhaba, Istanbul ucuslari ariyorum.",
        "Czesc, szukam lotu do Warszawy.",
        "Xin chao, toi can ve may bay di Hanoi.",
        "Halo, saya mau tiket ke Jakarta.",
        "Hej, jag vill flyga till Stockholm.",
    ],
)
def test_unsupported_language_detection(utterance: str) -> None:
    assert is_unsupported_language(utterance) is True


def test_english_not_flagged_as_unsupported() -> None:
    assert is_unsupported_language("Find flights from Delhi to Mumbai tomorrow") is False
    assert is_unsupported_language("Hello, what is a layover?") is False


def test_dublin_and_romania_resolved_cleanly() -> None:
    db = AirportIndex()
    dub = db.resolve("Dublin")
    assert dub.status == "resolved" and "DUB" in dub.codes
    aus = db.resolve("Austin")
    assert aus.status == "resolved" and "AUS" in aus.codes
    las = db.resolve("Las Vegas")
    assert las.status == "resolved" and "LAS" in las.codes
    assert "romania" in COUNTRY_NAME_TO_CODE
    assert "finland" in COUNTRY_NAME_TO_CODE


def test_english_with_foreign_names_not_flagged_unsupported() -> None:
    assert is_unsupported_language("Search Air France flights from Nice to Lyon") is False
    assert is_unsupported_language("Find Lufthansa flights from Munich to Frankfurt") is False
    assert is_unsupported_language("Salam, uridu tazkira ila Jeddah.") is True
    assert is_unsupported_language("Halo, saya butuh penerbangan ke Bali.") is True


def test_spelled_out_budget_extraction() -> None:
    assert extract_explicit_budget("Flights under fifteen thousand rupees") == 15000.0
    assert extract_explicit_budget("Budget of twenty five thousand") == 25000.0
    assert extract_explicit_budget("Under 6000 rupees") == 6000.0


def test_voice_ux_5701_and_24h_clock() -> None:
    assert "five thousand seven hundred and one rupees" in normalize_speech_text("INR 5,701").lower()
    assert normalize_speech_text("24h clock") == "24h clock"


def test_sms_api_never_falsely_reports_duplicate_as_sent(monkeypatch) -> None:
    monkeypatch.delenv("ADMIN_API_TOKEN", raising=False)
    monkeypatch.delenv("TWILIO_ACCOUNT_SID", raising=False)
    monkeypatch.delenv("TWILIO_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("TWILIO_PHONE_NUMBER", raising=False)
    main_mod.rate_limiter.reset()
    reset_sms_dedup()
    client = TestClient(main_mod.app)
    from app.flight_engine.models import BookingOption, BookingRequestSpec
    spec = BookingRequestSpec(url="https://partner.example/book", method="GET")
    rec = main_mod.handoff_store.create(
        owner_session_id="test_qa_dup",
        option=BookingOption(book_with="IndiGo", is_airline=True, price=5600, currency="INR", booking_request=spec),
        request_spec=spec,
        route_label="DEL -> BOM",
    )
    payload = {
        "phone": "+15550007777",
        "route": "DEL -> BOM",
        "provider_name": "IndiGo",
        "handoff_url": f"http://127.0.0.1:8000/book/{rec.handoff_id}",
        "consent": True,
    }
    r1 = client.post("/api/flights/send-sms", json=payload)
    assert r1.status_code == 200 and r1.json()["sent"] is True
    r2 = client.post("/api/flights/send-sms", json=payload)
    assert r2.status_code == 200
    assert r2.json()["sent"] is False
    assert r2.json()["duplicate"] is True
    main_mod.rate_limiter.reset()


def test_sms_dedup_only_records_after_successful_send(monkeypatch) -> None:
    reset_sms_dedup()
    monkeypatch.setenv("TWILIO_ACCOUNT_SID", "AC_test_dummy")
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "tok_test_dummy")
    monkeypatch.setenv("TWILIO_PHONE_NUMBER", "+15550000000")

    class _BoomMessages:
        def create(self, **kwargs):
            raise RuntimeError("simulated Twilio failure")

    class _BoomClient:
        def __init__(self, *a, **k):
            self.messages = _BoomMessages()

    import twilio.rest
    monkeypatch.setattr(twilio.rest, "Client", _BoomClient)
    with pytest.raises(RuntimeError):
        _send_sms("+15550006666", "hello", kind="handoff")

    # After failed send, retry MUST NOT be suppressed as duplicate!
    monkeypatch.delenv("TWILIO_ACCOUNT_SID", raising=False)
    monkeypatch.delenv("TWILIO_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("TWILIO_PHONE_NUMBER", raising=False)
    r = _send_sms("+15550006666", "hello", kind="handoff")
    assert r["sent"] is True
