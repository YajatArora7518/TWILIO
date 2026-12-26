"""Tiny terminal simulator for testing WS /ws before connecting Twilio.

Usage:
    1. Start the server: uvicorn app.main:app --reload
    2. Run this script:  python test_ws.py

Commands inside the prompt:
    <any text>      -> sends a "prompt" event
    /dtmf <digit>   -> sends a "dtmf" event (e.g., /dtmf 1, /dtmf 0)
    /interrupt      -> sends an "interrupt" event
    /quit           -> exits
"""

import argparse
import asyncio
import json
import sys
import uuid

import websockets

WS_URL = "ws://localhost:8000/ws"
CALLER_PHONE = "+919876543210"


async def receive_loop(ws) -> None:
    try:
        async for raw in ws:
            msg = json.loads(raw)
            if msg.get("type") == "text":
                print(msg.get("token", ""), end="", flush=True)
                if msg.get("last"):
                    print("\n")
            else:
                print(f"\n[server] {msg}\n")
    except websockets.ConnectionClosed:
        print("\n[connection closed]")


async def send_loop(ws, ws_url: str, session_id: str, phone: str) -> None:
    await ws.send(
        json.dumps(
            {
                "type": "setup",
                "callSid": session_id,
                "from": phone,
            }
        )
    )
    print(f"Connected to {ws_url} (session={session_id}) as {phone}.")
    print("Type a message, /dtmf 1, /dtmf 0, /interrupt, or /quit.\n")

    loop = asyncio.get_running_loop()
    while True:
        user_input = await loop.run_in_executor(None, input, "You> ")
        text = user_input.strip()
        if not text:
            continue

        if text == "/quit":
            await ws.close()
            break

        if text == "/interrupt":
            await ws.send(json.dumps({"type": "interrupt", "utteranceUntilInterrupt": ""}))
            print("[sent interrupt]")
            continue

        if text.startswith("/dtmf"):
            parts = text.split(maxsplit=1)
            digit = parts[1].strip() if len(parts) > 1 else ""
            await ws.send(json.dumps({"type": "dtmf", "digit": digit}))
            continue

        await ws.send(json.dumps({"type": "prompt", "voicePrompt": text}))


async def main() -> None:
    parser = argparse.ArgumentParser(description="Local WebSocket simulator for the live flight assistant")
    parser.add_argument("--url", default=WS_URL, help="WebSocket server URL")
    parser.add_argument("--session-id", default=f"local_{uuid.uuid4().hex[:8]}", help="Isolated session ID")
    parser.add_argument("--phone", default=CALLER_PHONE, help="Caller phone label")
    args = parser.parse_args()

    async with websockets.connect(args.url) as ws:
        recv_task = asyncio.create_task(receive_loop(ws))
        try:
            await send_loop(ws, args.url, args.session_id, args.phone)
        finally:
            recv_task.cancel()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        sys.exit(0)
