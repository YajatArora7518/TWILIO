"""Interactive terminal chat with the live TWILIO Flight AI Assistant.

Uses local Ollama (`qwen3:4b-instruct-2507-q4_K_M`) through `VoiceSession`
with streaming replies, structured memory, local knowledge, and deterministic
flight/math reasoning.

Usage:
    cd twilio--main
    ..\\.venv\\Scripts\\python.exe talk.py

Commands:
    /reset   Clear current trip state and conversation history
    exit     Quit
"""
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")
os.environ.setdefault("AI_PROVIDER_MODE", "local")
os.environ.setdefault("LOCAL_LLM_BASE_URL", "http://127.0.0.1:11434/v1")
os.environ.setdefault("LOCAL_LLM_MODEL", "qwen3:4b-instruct-2507-q4_K_M")

from app.llm import VoiceSession


async def main() -> None:
    session = VoiceSession(mode="live", response_format="voice", enable_fast_path=True)
    print("=" * 56)
    print("  SkyLine Flight AI Assistant — Terminal Live Chat")
    print(f"  Model: {os.environ['LOCAL_LLM_MODEL']}")
    print("  Type 'exit' to quit, '/reset' to clear trip state.")
    print("=" * 56)

    while True:
        try:
            user_text = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not user_text:
            continue
        if user_text.lower() in {"exit", "quit", "bye"}:
            print("Assistant: Goodbye! Have a safe trip.")
            break
        if user_text.lower() == "/reset":
            session = VoiceSession(mode="live", response_format="voice", enable_fast_path=True)
            print("Assistant: Session cleared. Ready for a new trip!")
            continue

        print("Assistant: ", end="", flush=True)
        async for chunk in session.achat_stream(user_text):
            print(chunk, end="", flush=True)
        print()


if __name__ == "__main__":
    asyncio.run(main())
