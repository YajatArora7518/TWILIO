"""Regression tests for confirmed defects found by the 60-case behavioral & extended tests.

Covers:
1. One-way flight selection when LLM invokes select_return_flights on a one-way search
2. CANCEL intent deterministically clears engine session, last_search_results, and fences prior history
3. reset_flight_search prunes stale offer messages so no prior fares leak after reset
4. get_live_flight_status rejects bare 3-letter airport codes (e.g. JFK) with a clarification prompt
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

from app.flight_engine import GlobalFlightSearchEngine, SerpApiFlightClient
from app.llm import VoiceSession

FUTURE_DEP = (date.today() + timedelta(days=25)).isoformat()


def _mock_one_way_engine() -> GlobalFlightSearchEngine:
    def handler(_path: str, params: dict[str, Any], _timeout: float):
        dt = params.get("outbound_date", FUTURE_DEP)
        return 200, {
            "best_flights": [
                {
                    "flights": [
                        {
                            "departure_airport": {"id": "DEL", "time": f"{dt} 08:00"},
                            "arrival_airport": {"id": "BOM", "time": f"{dt} 10:15"},
                            "duration": 135,
                            "airline": "IndiGo",
                            "flight_number": "6E 201",
                        }
                    ],
                    "total_duration": 135,
                    "price": 5600,
                    "booking_token": "bk_ow_6e",
                }
            ],
            "other_flights": [],
        }

    return GlobalFlightSearchEngine(
        client=SerpApiFlightClient(
            api_key="unit_test_only",
            sync_transport=handler,
            max_retries=0,
            min_request_interval_seconds=0.0,
        )
    )


def test_select_return_flights_gracefully_selects_one_way_offer() -> None:
    sess = VoiceSession(session_id="ow_sel_fix", engine=_mock_one_way_engine())
    sess.execute_tool(
        "search_live_flights",
        {"origin": "DEL", "destination": "BOM", "departure_date": FUTURE_DEP},
        user_text=f"DEL to BOM on {FUTURE_DEP}",
    )
    res = sess.execute_tool("select_return_flights", {"selection": "1"}, user_text="Select option 1")
    assert res["status"] == "ok"
    assert res["selected_one_way"] is True
    assert res["airline"] == "IndiGo"
    assert "return date is required" not in res["message"].lower()


def test_cancel_clears_results_and_fences_history() -> None:
    sess = VoiceSession(session_id="cancel_fence_fix", engine=_mock_one_way_engine())
    sess.execute_tool(
        "search_live_flights",
        {"origin": "DEL", "destination": "BOM", "departure_date": FUTURE_DEP},
        user_text=f"DEL to BOM on {FUTURE_DEP}",
    )
    sess.messages.append({"role": "assistant", "content": "IndiGo 6E 201 is INR 5,600."})
    assert len(sess.last_search_results) == 1

    reply = sess.chat("Cancel")
    assert "canceled" in reply.lower() or "cleared" in reply.lower()
    assert sess.last_search_results == []
    assert sess.engine.sessions.get_or_create("cancel_fence_fix").last_search_result is None
    # Stale fare message MUST be fenced out of history!
    history_blob = " ".join(str(m.get("content", "")) for m in sess.messages)
    assert "INR 5,600" not in history_blob


def test_reset_tool_prunes_stale_offer_history() -> None:
    sess = VoiceSession(session_id="reset_prune_fix", engine=_mock_one_way_engine())
    sess.execute_tool(
        "search_live_flights",
        {"origin": "DEL", "destination": "BOM", "departure_date": FUTURE_DEP},
        user_text=f"DEL to BOM on {FUTURE_DEP}",
    )
    sess.messages.append({"role": "assistant", "content": "Cheapest is Akasa Air QP 112 for INR 4,800."})
    res = sess.execute_tool("reset_flight_search", {}, user_text="Reset my flight search")
    assert res["status"] == "ok"
    assert sess.last_search_results == []
    history_blob = " ".join(str(m.get("content", "")) for m in sess.messages)
    assert "Akasa Air" not in history_blob
    assert "4,800" not in history_blob


def test_flight_status_rejects_bare_airport_code() -> None:
    sess = VoiceSession(session_id="airport_code_fix", engine=_mock_one_way_engine())
    res = sess.execute_tool(
        "get_live_flight_status",
        {"flight_number": "JFK"},
        user_text="Show departures from JFK",
    )
    assert res["status"] == "clarification_needed"
    assert "airport code" in res["message"].lower()
    assert "destination" in res["message"].lower() or "where" in res["message"].lower()


def test_achat_cancellation_raises_cancelled_error_and_rolls_back() -> None:
    import asyncio
    from app.llm_router import LLMRouter

    class _SlowClient:
        @property
        def chat(self):
            class _C:
                async def create(self, **_kwargs):
                    await asyncio.sleep(10)
            return type("Chat", (), {"completions": _C()})()

    router = LLMRouter(mode="local", async_client_factory=lambda _ep: _SlowClient())
    sess = VoiceSession(session_id="cancel_nameerror_fix", engine=_mock_one_way_engine(), router=router)
    before_len = len(sess.messages)

    async def _run() -> None:
        task = asyncio.create_task(sess.achat("What is a layover?"))
        await asyncio.sleep(0.05)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            return
        raise AssertionError("Expected CancelledError")

    asyncio.run(_run())
    assert len(sess.messages) == before_len
