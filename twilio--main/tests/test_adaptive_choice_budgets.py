"""Regression tests for Phase 1 adaptive choice budgets, repetition loops, and metric separation."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

from app.llm import VoiceSession, _choice_token_budgets, _has_repetition_loop
from app.llm_router import LLMRouter


def test_choice_token_budgets_scale_up_never_down(monkeypatch) -> None:
    monkeypatch.delenv("CHOICE_INITIAL_MAX_TOKENS", raising=False)
    monkeypatch.delenv("CHOICE_RETRY_MAX_TOKENS", raising=False)

    init_s, retry_s = _choice_token_budgets("A or B? Answer one letter.")
    assert init_s == 512 and retry_s == 1024 and retry_s >= init_s

    long_q = "Hypothetical trip: " + ("constraint details " * 15) + "Answer one letter: A, B, C, D."
    init_l, retry_l = _choice_token_budgets(long_q)
    assert init_l == 768 and retry_l == 1024 and retry_l >= init_l

    monkeypatch.setenv("CHOICE_INITIAL_MAX_TOKENS", "1024")
    monkeypatch.setenv("CHOICE_RETRY_MAX_TOKENS", "256")
    init_o, retry_o = _choice_token_budgets("A or B?")
    assert init_o == 1024 and retry_o >= init_o


def test_repetition_loop_detector() -> None:
    loop = ("the fastest option is clearly better " * 4).strip()
    assert _has_repetition_loop(loop) is True
    normal = "The cheapest nonstop flight departs Delhi at 07:10 and arrives Mumbai at 09:25 for 5,400 rupees."
    assert _has_repetition_loop(normal) is False


def test_achat_stream_choice_retries_with_larger_budget_and_records_metrics() -> None:
    seen_max_tokens: list[int] = []

    class _FakeStream:
        def __init__(self, chunks):
            self._chunks = chunks

        def __aiter__(self):
            self._i = 0
            return self

        async def __anext__(self):
            if self._i >= len(self._chunks):
                raise StopAsyncIteration
            v = self._chunks[self._i]
            self._i += 1
            return v

    class _FakeClient:
        def __init__(self):
            self.calls = 0

        @property
        def chat(self):
            outer = self

            class _C:
                async def create(self, **kwargs):
                    outer.calls += 1
                    seen_max_tokens.append(int(kwargs.get("max_tokens", 0)))
                    if outer.calls == 1:
                        # Simulate truncated reasoning draft (finish_reason='length')
                        return _FakeStream([
                            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Thinking about A and B", tool_calls=None), finish_reason=None)]),
                            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="...", tool_calls=None), finish_reason="length")]),
                        ])
                    # Retry succeeds cleanly with Final answer: B
                    return SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(content="Checked all rules.\nFinal answer: B", tool_calls=None), finish_reason="stop")]
                    )

            return SimpleNamespace(completions=_C())

    router = LLMRouter(mode="local", async_client_factory=lambda _ep: _FakeClient())
    sess = VoiceSession(session_id="adaptive_choice_1", router=router, response_format="voice")

    async def _run() -> str:
        out = []
        async for ch in sess.achat_stream("Pick the valid choice: A yes, B no. Answer one letter."):
            out.append(ch)
        return "".join(out)

    reply = asyncio.run(_run())
    assert reply.strip() == "B"
    assert len(seen_max_tokens) == 2
    assert seen_max_tokens[0] >= 512
    assert seen_max_tokens[1] >= seen_max_tokens[0]
    m = sess.last_turn_metrics
    assert m["retried_format"] is True
    assert m["finish_reason"] == "length"
    assert m["format_valid"] is True
    assert m["format_failure_kind"] == "none"
    assert m["first_model_token_ms"] is not None
    assert m["first_meaningful_ms"] is not None
