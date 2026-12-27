"""Phase 3 tests: local LLM routing, fallbacks, streaming, fast-path, language, and voice formatting."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import date, timedelta
from types import SimpleNamespace
from typing import Any

import pytest

from app.flight_engine import GlobalFlightSearchEngine, SerpApiFlightClient
from app.flight_engine.handoff import BookingHandoffStore
from app.llm import VoiceSession
from app.llm_router import (
    LLMRouter,
    ProviderEndpoint,
    compact_history,
    detect_user_language,
    format_for_voice,
    try_fast_followup_reply,
)

FUTURE_DEP = (date.today() + timedelta(days=30)).isoformat()


def _mock_engine() -> GlobalFlightSearchEngine:
    def handler(path: str, params: dict[str, Any], timeout: float):
        if params.get("booking_token"):
            return 200, {
                "selected_flights": [
                    {
                        "flights": [
                            {
                                "flight_number": "6E 201",
                                "departure_airport": {"id": "DEL"},
                                "arrival_airport": {"id": "BOM"},
                            }
                        ]
                    }
                ],
                "booking_options": [
                    {
                        "together": {
                            "book_with": "IndiGo",
                            "airline": True,
                            "price": 4900,
                            "booking_request": {
                                "url": "https://www.google.com/travel/clk/f",
                                "post_data": "u=1&p=2",
                            },
                        }
                    }
                ],
                "search_metadata": {"google_flights_url": "https://www.google.com/travel/flights"},
            }
        dep = params.get("departure_id", "DEL").split(",")[0]
        arr = params.get("arrival_id", "BOM").split(",")[0]
        return 200, {
            "best_flights": [
                {
                    "flights": [
                        {
                            "departure_airport": {"id": dep, "time": f"{FUTURE_DEP} 07:00"},
                            "arrival_airport": {"id": arr, "time": f"{FUTURE_DEP} 09:15"},
                            "duration": 135,
                            "airline": "IndiGo",
                            "flight_number": "6E 201",
                            "travel_class": "Economy",
                        }
                    ],
                    "total_duration": 135,
                    "price": 5200,
                    "booking_token": "bk_6e_201",
                },
                {
                    "flights": [
                        {
                            "departure_airport": {"id": dep, "time": f"{FUTURE_DEP} 18:00"},
                            "arrival_airport": {"id": arr, "time": f"{FUTURE_DEP} 20:05"},
                            "duration": 125,
                            "airline": "Air India",
                            "flight_number": "AI 805",
                            "travel_class": "Economy",
                        }
                    ],
                    "total_duration": 125,
                    "price": 6500,
                    "booking_token": "bk_ai_805",
                },
            ],
            "other_flights": [],
        }

    async def async_h(path: str, params: dict[str, Any], timeout: float):
        return handler(path, params, timeout)

    return GlobalFlightSearchEngine(
        client=SerpApiFlightClient(
            api_key="mock_serp_key_0001",
            sync_transport=handler,
            async_transport=async_h,
            min_request_interval_seconds=0.0,
        )
    )


def _ep(name: str, model: str, extra_body: dict[str, Any] | None = None) -> ProviderEndpoint:
    return ProviderEndpoint(
        name=name,
        base_url="http://mock.local/v1",
        api_key="mock_key_123456",
        model=model,
        timeout_seconds=10.0,
        extra_body=extra_body or {},
    )


class _FakeSyncClient:
    def __init__(self, handler):
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=handler))


class _FakeAsyncClient:
    def __init__(self, handler):
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=handler))


# ---------------------------------------------------------------------------
# 1. Provider routing, local tool calling, and bidirectional fallback
# ---------------------------------------------------------------------------


class TestLLMRouterAndFallbacks:
    def test_gemini_to_local_fallback_and_circuit_breaker(self) -> None:
        gemini_calls = 0
        local_calls = 0

        def factory(ep: ProviderEndpoint):
            def create(**kwargs):
                nonlocal gemini_calls, local_calls
                if ep.name == "gemini":
                    gemini_calls += 1
                    raise TimeoutError("Gemini timed out")
                local_calls += 1
                assert kwargs.get("extra_body", {}).get("options", {}).get("num_ctx") == 4096
                msg = SimpleNamespace(role="assistant", content="Local reply OK", tool_calls=None)
                return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

            return _FakeSyncClient(create)

        router = LLMRouter(
            mode="auto",
            primary="gemini",
            gemini_endpoint=_ep("gemini", "gemini-3.5-flash-lite"),
            local_endpoint=_ep("local", "qwen3:4b", {"options": {"num_ctx": 4096}, "keep_alive": "5m"}),
            cooldown_seconds=60.0,
            sync_client_factory=factory,
        )
        # First turn hits Gemini (fails), falls back to local.
        resp1, ep1, fell_back1 = router.complete_sync(
            messages=[{"role": "user", "content": "hi"}], tools=[]
        )
        assert ep1.name == "local"
        assert fell_back1 is True
        assert gemini_calls == 1 and local_calls == 1
        assert resp1.choices[0].message.content == "Local reply OK"

        # Second turn skips open-circuit Gemini immediately -> 0 extra Gemini calls!
        _, ep2, fell_back2 = router.complete_sync(
            messages=[{"role": "user", "content": "hi again"}], tools=[]
        )
        assert ep2.name == "local"
        assert fell_back2 is False
        assert gemini_calls == 1 and local_calls == 2

    def test_local_to_gemini_fallback(self) -> None:
        def factory(ep: ProviderEndpoint):
            def create(**kwargs):
                if ep.name == "local":
                    raise ConnectionError("Ollama down")
                msg = SimpleNamespace(role="assistant", content="Gemini fallback OK", tool_calls=None)
                return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

            return _FakeSyncClient(create)

        router = LLMRouter(
            mode="auto",
            primary="local",
            gemini_endpoint=_ep("gemini", "gemini-3.5-flash-lite"),
            local_endpoint=_ep("local", "qwen3:4b"),
            sync_client_factory=factory,
        )
        resp, ep, fell_back = router.complete_sync(
            messages=[{"role": "user", "content": "hello"}], tools=[]
        )
        assert ep.name == "gemini"
        assert fell_back is True
        assert resp.choices[0].message.content == "Gemini fallback OK"

    def test_strict_mode_does_not_silently_fallback(self) -> None:
        def factory(ep: ProviderEndpoint):
            def create(**kwargs):
                raise ConnectionError("Provider unreachable")

            return _FakeSyncClient(create)

        router = LLMRouter(
            mode="local",
            gemini_endpoint=_ep("gemini", "gemini-3.5-flash-lite"),
            local_endpoint=_ep("local", "qwen3:4b"),
            sync_client_factory=factory,
        )
        with pytest.raises(ConnectionError):
            router.complete_sync(messages=[{"role": "user", "content": "hi"}], tools=[])

    def test_local_tool_calling_and_malformed_json_args(self) -> None:
        step = {"n": 0}
        seen_tool_msgs: list[dict[str, Any]] = []

        def factory(ep: ProviderEndpoint):
            def create(**kwargs):
                step["n"] += 1
                for m in kwargs["messages"]:
                    if m.get("role") == "tool":
                        seen_tool_msgs.append(m)
                if step["n"] == 1:
                    tc = SimpleNamespace(
                        id="c1",
                        type="function",
                        function=SimpleNamespace(name="search_live_flights", arguments="{BAD JSON"),
                        model_dump=lambda exclude_none=True: {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "search_live_flights", "arguments": "{BAD JSON"},
                        },
                    )
                    msg = SimpleNamespace(
                        role="assistant",
                        content=None,
                        tool_calls=[tc],
                        model_dump=lambda exclude_none=True: {
                            "role": "assistant",
                            "tool_calls": [tc.model_dump()],
                        },
                    )
                elif step["n"] == 2:
                    good_args = json.dumps(
                        {"origin": "Delhi", "destination": "Mumbai", "departure_date": FUTURE_DEP}
                    )
                    tc = SimpleNamespace(
                        id="c2",
                        type="function",
                        function=SimpleNamespace(name="search_live_flights", arguments=good_args),
                        model_dump=lambda exclude_none=True: {
                            "id": "c2",
                            "type": "function",
                            "function": {"name": "search_live_flights", "arguments": good_args},
                        },
                    )
                    msg = SimpleNamespace(
                        role="assistant",
                        content=None,
                        tool_calls=[tc],
                        model_dump=lambda exclude_none=True: {
                            "role": "assistant",
                            "tool_calls": [tc.model_dump()],
                        },
                    )
                else:
                    msg = SimpleNamespace(
                        role="assistant",
                        content="IndiGo 6E 201 is the cheapest matching offer at INR 5,200.",
                        tool_calls=None,
                    )
                return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

            return _FakeSyncClient(create)

        router = LLMRouter(
            mode="local",
            local_endpoint=_ep("local", "qwen3:4b"),
            sync_client_factory=factory,
        )
        sess = VoiceSession(
            session_id="local_s1",
            engine=_mock_engine(),
            router=router,
            enable_deterministic_replies=False,
        )
        reply = sess.chat("Find Delhi to Mumbai flights")
        assert "IndiGo 6E 201" in reply
        assert sess.last_turn_metrics["provider"] == "local"
        assert any("invalid_tool_arguments" in m["content"] for m in seen_tool_msgs)


# ---------------------------------------------------------------------------
# 2. Language consistency, voice mode, fast-path, history windowing, streaming
# ---------------------------------------------------------------------------


class TestConversationIntelligenceAndLatency:
    @pytest.mark.parametrize(
        "text,expected",
        [
            ("Find me flights from Delhi to Bangkok", "en"),
            ("Which flight is the cheapest?", "en"),
            ("Sabse sasti flight kaunsi hai?", "hinglish"),
            ("Delhi se Mumbai kal morning ki flight batao", "hinglish"),
            ("दिल्ली से मुंबई की सबसे सस्ती फ्लाइट बताओ", "hi"),
        ],
    )
    def test_language_detection(self, text: str, expected: str) -> None:
        assert detect_user_language(text) == expected

    def test_voice_mode_strips_markdown(self) -> None:
        raw = (
            "### Top Option\n"
            "- **IndiGo (`6E 201`)** — INR 5,200\n"
            "- [Book via IndiGo](http://localhost:8000/book/abc)"
        )
        spoken = format_for_voice(raw)
        assert "**" not in spoken
        assert "`" not in spoken
        assert "###" not in spoken
        assert "IndiGo (6E 201)" in spoken
        assert "http://" not in spoken  # Raw URLs must not be read aloud in voice mode
        assert "link available" in spoken

    def test_fast_path_cached_followups_zero_llm_and_low_latency(self) -> None:
        engine = _mock_engine()
        sess = VoiceSession(session_id="fp1", engine=engine, mode="live")
        sess.execute_tool(
            "search_live_flights",
            {"origin": "Delhi", "destination": "Mumbai", "departure_date": FUTURE_DEP},
        )

        # Must NEVER call LLM client (passing crashing client proves 0 LLM calls!).
        def boom(**kwargs):
            raise AssertionError("LLM should NOT be called for fast-path follow-ups!")

        crash_client = _FakeSyncClient(boom)

        t0 = time.perf_counter()
        en_reply = sess.chat("Which is cheapest?", client=crash_client)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 50.0  # Latency regression guard
        assert "IndiGo" in en_reply and "5,200" in en_reply
        assert sess.last_turn_metrics["fast_path"] is True

        hi_reply = sess.chat("Sabse sasti flight kaunsi hai?", client=crash_client)
        assert "English only" in hi_reply and "IndiGo" not in hi_reply
        assert sess.last_turn_metrics["tool_calls"] == 0

        fast_reply = sess.chat("fastest flight?", client=crash_client)
        assert "Air India" in fast_reply and "6,500" in fast_reply

        # Voice mode fast-path also stays clean plain text.
        sess.response_format = "voice"
        v_reply = sess.chat("best overall", client=crash_client)
        assert "**" not in v_reply and "IndiGo" in v_reply

    def test_compact_history_never_orphans_tool_messages(self) -> None:
        msgs: list[dict[str, Any]] = [{"role": "system", "content": "sys"}]
        for i in range(8):
            msgs.append({"role": "user", "content": f"q{i}"})
            msgs.append(
                {
                    "role": "assistant",
                    "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "f", "arguments": "{}"}}],
                }
            )
            msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": "{}"})
            msgs.append({"role": "assistant", "content": f"a{i}"})

        compacted = compact_history(msgs, max_tail_messages=10)
        assert compacted[0]["role"] == "system"
        assert compacted[1]["role"] == "user"
        assert len(compacted) <= 11

    def test_streaming_preserves_extra_content_and_streams_tokens(self) -> None:
        step = {"n": 0}
        seen_sig: list[str] = []

        def make_chunk(content=None, tool_call_dict=None):
            delta = SimpleNamespace(content=content, tool_calls=None)
            if tool_call_dict is not None:
                delta.tool_calls = [
                    SimpleNamespace(index=0, model_dump=lambda exclude_none=True, d=tool_call_dict: d)
                ]
            return SimpleNamespace(choices=[SimpleNamespace(delta=delta)])

        async def async_iter(items):
            for it in items:
                yield it

        def factory(ep: ProviderEndpoint):
            async def create(**kwargs):
                step["n"] += 1
                if step["n"] == 1:
                    return async_iter(
                        [
                            make_chunk(
                                tool_call_dict={
                                    "id": "sc1",
                                    "type": "function",
                                    "function": {"name": "search_live_flights", "arguments": '{"origin":"DEL",'},
                                    "extra_content": {"google": {"thought_signature": "stream_sig_42"}},
                                }
                            ),
                            make_chunk(
                                tool_call_dict={
                                    "function": {
                                        "arguments": f'"destination":"BOM","departure_date":"{FUTURE_DEP}"' + "}"
                                    }
                                }
                            ),
                        ]
                    )
                for m in kwargs["messages"]:
                    if m.get("tool_calls"):
                        seen_sig.append(m["tool_calls"][0]["extra_content"]["google"]["thought_signature"])
                return async_iter([make_chunk(content="IndiGo "), make_chunk(content="6E 201 is INR 5,200.")])

            return _FakeAsyncClient(create)

        router = LLMRouter(
            mode="gemini",
            gemini_endpoint=_ep("gemini", "gemini-3.5-flash-lite"),
            async_client_factory=factory,
        )
        sess = VoiceSession(
            session_id="str1", engine=_mock_engine(), router=router, enable_deterministic_replies=False
        )

        async def run():
            out = []
            async for ch in sess.achat_stream("DEL to BOM"):
                out.append(ch)
            return out

        chunks = asyncio.run(run())
        assert chunks == ["IndiGo ", "6E 201 is INR 5,200."]
        assert seen_sig == ["stream_sig_42"]
        assert sess.last_turn_metrics["tool_calls"] == 1

    def test_fare_change_summary_and_concurrent_isolation(self) -> None:
        engine = _mock_engine()
        store = BookingHandoffStore()
        s_a = VoiceSession(session_id="conc_a", engine=engine, handoff_store=store)
        s_b = VoiceSession(session_id="conc_b", engine=engine, handoff_store=store)

        s_a.execute_tool(
            "search_live_flights",
            {"origin": "DEL", "destination": "BOM", "departure_date": FUTURE_DEP},
        )
        bk = s_a.execute_tool("get_booking_options", {"selection": "1"})
        assert bk["fare_change_summary"] is not None
        assert "decreased" in bk["fare_change_summary"]
        assert "300.00" in bk["fare_change_summary"]

        s_b.execute_tool(
            "search_live_flights",
            {"origin": "JFK", "destination": "CDG", "departure_date": FUTURE_DEP, "currency": "USD"},
        )
        assert s_a.last_search_results[0]["origin_airport"] == "DEL"
        assert s_b.last_search_results[0]["origin_airport"] == "JFK"
        assert s_b.last_search_results[0]["currency"] == "USD"

    def test_bounded_json_repair_and_truncated_pool_pinning(self) -> None:
        from app.llm import _parse_tool_arguments, _serialize_search_result

        # Fenced + trailing comma + prose-wrapped JSON
        parsed, err = _parse_tool_arguments(
            'Sure! ```json\n{"origin": "DEL", "destination": "BKK",}\n```'
        )
        assert err is None and parsed == {"origin": "DEL", "destination": "BKK"}

        # Irrecoverably broken JSON still safely errors
        bad, bad_err = _parse_tool_arguments("{not valid json")
        assert bad is None and bad_err is not None

        # Truncated slice regression: fastest flight past index 8 MUST stay pinned!
        def big_handler(path: str, params: dict[str, Any], timeout: float):
            fillers = [
                {
                    "flights": [
                        {
                            "departure_airport": {"id": "DEL", "time": f"{FUTURE_DEP} 09:00"},
                            "arrival_airport": {"id": "BKK", "time": f"{FUTURE_DEP} 15:00"},
                            "duration": 300 + i * 5,
                            "airline": "FillerAir",
                            "flight_number": f"FA {100 + i}",
                            "travel_class": "Economy",
                        }
                    ],
                    "total_duration": 300 + i * 5,
                    "price": 12000 + i * 100,
                    "booking_token": f"bk_f_{i}",
                }
                for i in range(10)
            ]
            # Fast but expensive -> ranks past #8 under 60/40 best score
            fillers.append(
                {
                    "flights": [
                        {
                            "departure_airport": {"id": "DEL", "time": f"{FUTURE_DEP} 11:00"},
                            "arrival_airport": {"id": "BKK", "time": f"{FUTURE_DEP} 14:00"},
                            "duration": 180,
                            "airline": "THAI",
                            "flight_number": "TG 324",
                            "travel_class": "Economy",
                        }
                    ],
                    "total_duration": 180,
                    "price": 40000,
                    "booking_token": "bk_tg_fast",
                }
            )
            return 200, {"best_flights": fillers, "other_flights": []}

        engine = GlobalFlightSearchEngine(
            client=SerpApiFlightClient(
                api_key="mock_key_0001", sync_transport=big_handler, min_request_interval_seconds=0.0
            )
        )
        res = engine.search(
            {"origin": "DEL", "destination": "BKK", "departure_date": FUTURE_DEP}
        )
        assert res.fastest is not None and res.fastest.airline == "THAI"
        payload, _ = _serialize_search_result(res, limit=5)
        assert any(o["airline"] == "THAI" and "fastest" in o["labels"] for o in payload["offers"])
        assert "THAI" in payload["ranking_guardrails"]["fastest"]

    def test_security_headers_middleware_on_api(self) -> None:
        from fastapi.testclient import TestClient
        import app.main as main_mod

        client = TestClient(main_mod.app)
        resp = client.get("/api/engine/status")
        assert resp.status_code == 200
        assert resp.headers.get("x-content-type-options") == "nosniff"
        assert resp.headers.get("referrer-policy") == "no-referrer"
