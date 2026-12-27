"""Regression tests for bounded, supersession-safe ConversationRelay turns."""
import asyncio
import json
from types import SimpleNamespace

from fastapi import WebSocketDisconnect

import app.main as main


class FakeWebSocket:
    def __init__(self):
        self.incoming = asyncio.Queue()
        self.outgoing = asyncio.Queue()
        self.closed = asyncio.Event()
        self.close_code = None

    async def accept(self):
        pass

    async def close(self, *, code, reason):
        self.close_code = code
        self.closed.set()
        self.incoming.put_nowait(None)

    async def receive_text(self):
        item = await self.incoming.get()
        if item is None:
            raise WebSocketDisconnect(1000)
        return item

    async def send_text(self, text):
        self.outgoing.put_nowait(json.loads(text))

    def send_msg(self, **message):
        self.incoming.put_nowait(json.dumps(message))

    def prompt(self, text):
        self.send_msg(type="prompt", voicePrompt=text)

    async def receive(self):
        return await asyncio.wait_for(self.outgoing.get(), timeout=1)

    async def finish_turn(self):
        frames = []
        while not frames or not frames[-1]["last"]:
            frames.append(await self.receive())
        return frames

    async def disconnect(self, handler):
        self.incoming.put_nowait(None)
        await asyncio.wait_for(handler, timeout=1)


def _prepare(monkeypatch, stream):
    session = SimpleNamespace(
        session_id="lifecycle_test",
        mode="local",
        response_format="voice",
        last_search_results=[],
        achat_stream=stream,
    )
    monkeypatch.setattr(main, "_authorize_websocket", lambda _: (True, ""))
    monkeypatch.setattr(main, "_get_client_ip", lambda _: "ws-test")
    monkeypatch.setattr(main, "_build_ws_session", lambda *args, **kwargs: session)
    monkeypatch.setenv("WS_TURN_TIMEOUT_SECONDS", "0.15")
    monkeypatch.setenv("WS_CANCEL_GRACE_SECONDS", "0.05")
    main.rate_limiter.reset()


def test_timeout_emits_single_terminal_and_allows_next_turn(monkeypatch):
    async def scenario():
        stopped = asyncio.Event()

        async def stream(prompt):
            if prompt == "slow":
                try:
                    await asyncio.Event().wait()
                finally:
                    stopped.set()
            else:
                yield "New response."

        _prepare(monkeypatch, stream)
        ws = FakeWebSocket()
        handler = asyncio.create_task(main.conversation_relay_ws(ws))
        try:
            ws.prompt("slow")
            got = await ws.finish_turn()
            assert len(got) == 1 and got[0]["last"]
            assert "took too long" in got[0]["token"]
            assert stopped.is_set()
            ws.prompt("next")
            got = await ws.finish_turn()
            assert "".join(f["token"] for f in got) == "New response."
            assert sum(f["last"] for f in got) == 1
            assert ws.close_code is None
            assert ws.outgoing.empty()
        finally:
            await ws.disconnect(handler)

        assert id(ws) not in main._ws_send_locks

    asyncio.run(scenario())


def test_interrupt_fences_old_turn_without_a_spurious_terminal(monkeypatch):
    async def scenario():
        stopped = asyncio.Event()

        async def stream(prompt):
            if prompt == "first":
                try:
                    yield "Old partial."
                    await asyncio.Event().wait()
                finally:
                    stopped.set()
            else:
                yield "New response."

        _prepare(monkeypatch, stream)
        ws = FakeWebSocket()
        handler = asyncio.create_task(main.conversation_relay_ws(ws))
        try:
            ws.prompt("first")
            assert await ws.receive() == {"type": "text", "token": "Old partial.", "last": False}
            ws.send_msg(type="interrupt", utteranceUntilInterrupt="Old")
            ws.prompt("second")
            got = await ws.finish_turn()
            assert stopped.is_set()
            assert "".join(f["token"] for f in got) == "New response."
            assert sum(f["last"] for f in got) == 1
            assert ws.outgoing.empty()
        finally:
            await ws.disconnect(handler)

    asyncio.run(scenario())


def test_cancelling_a_suspended_stream_closes_the_generator(monkeypatch):
    async def scenario():
        stopped = asyncio.Event()
        blocked_send = asyncio.Event()

        async def stream(prompt):
            if prompt == "first":
                try:
                    yield "Old blocked send."
                    yield "Must not escape."
                finally:
                    stopped.set()
            else:
                yield "New response."

        _prepare(monkeypatch, stream)
        ws = FakeWebSocket()
        original_send = ws.send_text

        async def send_text(text):
            frame = json.loads(text)
            if frame["token"] == "Old blocked send.":
                blocked_send.set()
                await asyncio.Event().wait()
            await original_send(text)

        ws.send_text = send_text
        handler = asyncio.create_task(main.conversation_relay_ws(ws))
        try:
            ws.prompt("first")
            await asyncio.wait_for(blocked_send.wait(), timeout=1)
            ws.prompt("second")
            got = await ws.finish_turn()
            assert stopped.is_set()
            assert "".join(f["token"] for f in got) == "New response."
            assert sum(f["last"] for f in got) == 1
            assert ws.outgoing.empty()
        finally:
            await ws.disconnect(handler)

    asyncio.run(scenario())


def test_cancellation_resistant_provider_closes_instead_of_reusing_session(monkeypatch):
    async def scenario():
        worker_started = asyncio.Event()
        release_worker = asyncio.Event()
        prompts = []

        async def stream(prompt):
            prompts.append(prompt)
            worker_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                # Simulate a provider suppressing cancellation.
                while not release_worker.is_set():
                    try:
                        await release_worker.wait()
                    except asyncio.CancelledError:
                        pass
                yield "Must not escape."

        _prepare(monkeypatch, stream)
        ws = FakeWebSocket()
        handler = asyncio.create_task(main.conversation_relay_ws(ws))
        try:
            ws.prompt("first")
            await asyncio.wait_for(worker_started.wait(), timeout=1)
            ws.send_msg(type="interrupt")
            ws.prompt("second")
            await asyncio.wait_for(ws.closed.wait(), timeout=0.5)
            assert ws.close_code == 1011
            assert prompts == ["first"]
        finally:
            release_worker.set()
            await asyncio.wait_for(handler, timeout=1)
            await asyncio.sleep(0)

        assert ws.outgoing.empty()
        assert id(ws) not in main._ws_send_locks

    asyncio.run(scenario())


def test_timeout_of_cancellation_resistant_provider_terminates_then_closes(monkeypatch):
    async def scenario():
        release_worker = asyncio.Event()

        async def stream(_):
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                while not release_worker.is_set():
                    try:
                        await release_worker.wait()
                    except asyncio.CancelledError:
                        pass
                yield "Must not escape."

        _prepare(monkeypatch, stream)
        ws = FakeWebSocket()
        handler = asyncio.create_task(main.conversation_relay_ws(ws))
        try:
            ws.prompt("slow")
            got = await ws.finish_turn()
            assert len(got) == 1 and got[0]["last"]
            assert "took too long" in got[0]["token"]
            await asyncio.wait_for(ws.closed.wait(), timeout=0.5)
            assert ws.close_code == 1011
        finally:
            release_worker.set()
            await asyncio.wait_for(handler, timeout=1)
            await asyncio.sleep(0)

        assert ws.outgoing.empty()
        assert id(ws) not in main._ws_send_locks

    asyncio.run(scenario())


def test_invalid_frame_replaces_active_partial_turn_without_interleaving(monkeypatch):
    async def scenario():
        async def stream(_):
            yield "Partial"
            await asyncio.Event().wait()

        _prepare(monkeypatch, stream)
        # The direct error reply uses paced word-by-word streaming.
        monkeypatch.setenv("WS_TURN_TIMEOUT_SECONDS", "1.0")
        ws = FakeWebSocket()
        handler = asyncio.create_task(main.conversation_relay_ws(ws))
        try:
            ws.prompt("first")
            assert (await ws.receive())["token"] == "Partial"
            ws.incoming.put_nowait("{invalid")
            got = await ws.finish_turn()
            assert "".join(f["token"] for f in got) == "Invalid message format. Please try again."
            assert sum(f["last"] for f in got) == 1
            assert ws.outgoing.empty()
        finally:
            await ws.disconnect(handler)

    asyncio.run(scenario())
