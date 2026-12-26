"""Regression tests for defects discovered during the 200-case ConversationRelay runtime audit.

1. 'USA' resolves as an ambiguous country (NOT Concord-Padgett Regional Airport KJQF).
2. Promise-to-search narration ('Let me search for that...') triggers one bounded tool-call retry.
"""

from __future__ import annotations

import asyncio
import json
from datetime import date, timedelta
from types import SimpleNamespace

from app.flight_engine import GlobalFlightSearchEngine, SerpApiFlightClient
from app.flight_engine.airports import AirportIndex
from app.llm import VoiceSession
from app.llm_router import LLMRouter

FUTURE = (date.today() + timedelta(days=25)).isoformat()


def test_usa_triggers_country_clarification_instead_of_concord_regional() -> None:
    res = AirportIndex().resolve("USA")
    assert res.status == "ambiguous"
    assert res.country == "US"
    assert res.clarification_question is not None
    assert "New York" in res.clarification_question
    assert "Concord" not in res.clarification_question


def test_promise_to_search_triggers_bounded_tool_call_retry() -> None:
    calls = {"stream": 0, "nudge": 0, "search": 0}

    def handler(_p, params, _t):
        calls["search"] += 1
        return 200, {
            "best_flights": [{
                "flights": [{"departure_airport": {"id": "DEL", "time": f"{FUTURE} 08:00"}, "arrival_airport": {"id": "BOM", "time": f"{FUTURE} 10:15"}, "duration": 135, "airline": "IndiGo", "flight_number": "6E 201"}],
                "total_duration": 135, "price": 5700, "booking_token": "bk_nudge",
            }],
            "other_flights": [],
        }

    class _FakeStream:
        def __init__(self, items):
            self._items = items
        def __aiter__(self):
            self._i = 0
            return self
        async def __anext__(self):
            if self._i >= len(self._items):
                raise StopAsyncIteration
            v = self._items[self._i]
            self._i += 1
            return v

    class _FakeClient:
        @property
        def chat(self):
            class _C:
                async def create(self, **kwargs):
                    if kwargs.get("stream"):
                        calls["stream"] += 1
                        return _FakeStream([
                            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="I'll help you find flights. Let me search for that for you.", tool_calls=None))])
                        ])
                    calls["nudge"] += 1
                    assert kwargs.get("tool_choice") == "required"
                    tc = SimpleNamespace(
                        id="tc_nudge_1",
                        type="function",
                        function=SimpleNamespace(
                            name="search_live_flights",
                            arguments=json.dumps({"origin": "Delhi", "destination": "Mumbai", "departure_date": FUTURE}),
                        ),
                    )
                    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=[tc], content=""))])
            return SimpleNamespace(completions=_C())

    async def ahandler(_p, params, _t):
        return handler(_p, params, _t)

    eng = GlobalFlightSearchEngine(client=SerpApiFlightClient(api_key="unit_nudge", sync_transport=handler, async_transport=ahandler, max_retries=0, min_request_interval_seconds=0.0))
    router = LLMRouter(mode="local", async_client_factory=lambda _ep: _FakeClient())
    sess = VoiceSession(session_id="nudge_retry_test", engine=eng, router=router, response_format="voice")

    async def _run():
        return "".join([c async for c in sess.achat_stream(f"One-way flight from Delhi to Mumbai on {FUTURE}")])

    out = asyncio.run(_run())
    assert calls["stream"] == 1
    assert calls["nudge"] == 1
    assert calls["search"] == 1
    assert "five thousand seven hundred rupees" in out.lower()
