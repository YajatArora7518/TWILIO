"""AI provider configuration, health checking, fallback routing, language detection, and voice formatting."""

from __future__ import annotations

import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import requests
from openai import AsyncOpenAI, OpenAI

from app.flight_engine.models import FlightOffer, FlightSearchResult
from app.flight_engine.security import redact_secrets

DEFAULT_LOCAL_BASE_URL = "http://127.0.0.1:11434/v1"
DEFAULT_LOCAL_MODEL = "qwen3:4b-instruct-2507-q4_K_M"
DEFAULT_LOCAL_HEALTH_URL = "http://127.0.0.1:11434/api/tags"
DEFAULT_OLLAMA_NUM_CTX = 4096
DEFAULT_OLLAMA_KEEP_ALIVE = "5m"

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_HINGLISH_MARKERS = frozenset(
    {
        "hai", "hain", "kya", "kaunsi", "kaunsa", "kitna", "kitne", "sasti", "sasta",
        "batao", "bataiye", "dikhao", "chahiye", "muje", "mujhe", "mera", "meri", "mere",
        "aaj", "kal", "parso", "subah", "shaam", "raat", "kaha", "kahan", "kab",
        "nahi", "nahin", "aur", "ya", "mein", "me", "se", "ko", "ke", "ki", "ka",
        "wala", "wali", "wale", "karo", "kar", "kijiye", "dijiye", "please", "bhai",
        "accha", "acha", "theek", "thik", "abhi", "jaldi", "sabse", "bina", "ruk",
    }
)
_HINGLISH_STRONG = _HINGLISH_MARKERS - {"please", "me"}

_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")
_BARE_URL_RE = re.compile(r"https?://\S+")
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_ITALIC_RE = re.compile(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)")
_BACKTICK_RE = re.compile(r"`([^`]+)`")
_BULLET_RE = re.compile(r"^\s*[-*•]\s+", re.MULTILINE)
_NUMBERED_RE = re.compile(r"^\s*\d+[.)]\s+", re.MULTILINE)
_HEADER_RE = re.compile(r"^\s*#{1,6}\s+", re.MULTILINE)

# Zero-LLM fast-path intent patterns for cached follow-up questions.
_FAST_CHEAPEST_RE = re.compile(
    r"^\s*(?:which(?:\s+one|\s+flight)?\s+is\s+(?:the\s+)?cheapest|cheapest(?:\s+flight|\s+one)?|"
    r"lowest\s+(?:fare|price)(?:\s+flight)?|sabse\s+sasti(?:\s+flight)?(?:\s+kaunsi(?:\s+hai)?)?|"
    r"sabse\s+sasta(?:\s+flight)?(?:\s+kaunsa(?:\s+hai)?)?|"
    r"सबसे\s+सस्ती(?:\s+फ्लाइट)?(?:\s+कौन\s*सी(?:\s+है)?)?)"
    r"(?:\s*[?.!]+|\s+(?:time\s+aur\s+airline\s+batao|batao|details?|please))*\s*[?.!]*\s*$",
    re.IGNORECASE,
)
_FAST_FASTEST_RE = re.compile(
    r"^\s*(?:which(?:\s+one|\s+flight)?\s+is\s+(?:the\s+)?fastest|fastest(?:\s+flight|\s+one)?|"
    r"shortest(?:\s+flight|\s+duration)?|sabse\s+(?:fast|tez|jaldi)(?:\s+flight)?(?:\s+kaunsi(?:\s+hai)?)?|"
    r"सबसे\s+(?:तेज़|तेज)(?:\s+फ्लाइट)?(?:\s+कौन\s*सी(?:\s+है)?)?)"
    r"(?:\s*[?.!]+|\s+(?:time\s+aur\s+airline\s+batao|batao|details?|please))*\s*[?.!]*\s*$",
    re.IGNORECASE,
)
_FAST_BEST_RE = re.compile(
    r"^\s*(?:which(?:\s+one|\s+flight)?\s+is\s+(?:the\s+)?best(?:\s+overall)?|"
    r"best\s+(?:flight|overall|option)|recommend(?:ed)?\s+flight|"
    r"sabse\s+acch[ia](?:\s+flight)?(?:\s+kaunsi(?:\s+hai)?)?|"
    r"सबसे\s+अच्छी(?:\s+फ्लाइट)?(?:\s+कौन\s*सी(?:\s+है)?)?)"
    r"(?:\s*[?.!]+|\s+(?:batao|details?|please))*\s*[?.!]*\s*$",
    re.IGNORECASE,
)


def get_ai_provider_mode() -> str:
    """Return configured AI provider mode: `local` (default), `gemini`, or `auto`."""
    raw = os.getenv("AI_PROVIDER_MODE", "local").strip().lower()
    if raw in ("local", "gemini", "auto"):
        return raw
    return "local"


def get_auto_primary_provider() -> str:
    raw = os.getenv("AUTO_PRIMARY_PROVIDER", "gemini").strip().lower()
    return "local" if raw == "local" else "gemini"


def get_response_format() -> str:
    """Return response formatting mode: `chat` (default) or `voice` (plain spoken text)."""
    raw = os.getenv("RESPONSE_FORMAT", "chat").strip().lower()
    return "voice" if raw == "voice" else "chat"


@dataclass(frozen=True)
class ProviderEndpoint:
    name: str  # "gemini" | "local"
    base_url: str | None
    api_key: str
    model: str
    timeout_seconds: float
    extra_body: dict[str, Any] = field(default_factory=dict)


def build_gemini_endpoint() -> ProviderEndpoint:
    return ProviderEndpoint(
        name="gemini",
        base_url=os.getenv("LLM_BASE_URL", "").strip() or None,
        api_key=os.getenv("LLM_API_KEY", "").strip(),
        model=os.getenv("LLM_MODEL", "").strip(),
        timeout_seconds=float(os.getenv("GEMINI_TIMEOUT_SECONDS", "25")),
    )


def build_local_endpoint() -> ProviderEndpoint:
    num_ctx = int(os.getenv("OLLAMA_NUM_CTX", str(DEFAULT_OLLAMA_NUM_CTX)))
    keep_alive = os.getenv("OLLAMA_KEEP_ALIVE", DEFAULT_OLLAMA_KEEP_ALIVE).strip() or DEFAULT_OLLAMA_KEEP_ALIVE
    base_url = os.getenv("LOCAL_LLM_BASE_URL", DEFAULT_LOCAL_BASE_URL).strip() or DEFAULT_LOCAL_BASE_URL
    model = os.getenv("LOCAL_LLM_MODEL", DEFAULT_LOCAL_MODEL).strip() or DEFAULT_LOCAL_MODEL
    timeout = float(os.getenv("LOCAL_LLM_TIMEOUT_SECONDS", "45"))
    return ProviderEndpoint(
        name="local",
        base_url=base_url,
        # Ollama ignores the key but OpenAI SDK requires a non-empty string.
        api_key=os.getenv("LOCAL_LLM_API_KEY", "ollama").strip() or "ollama",
        model=model,
        timeout_seconds=timeout,
        extra_body={"options": {"num_ctx": num_ctx}, "keep_alive": keep_alive},
    )


def detect_user_language(text: str) -> str:
    """Deterministically detect English (`en`), Hindi Devanagari (`hi`), or Hinglish (`hinglish`)."""
    cleaned = (text or "").strip()
    if not cleaned:
        return "en"
    if _DEVANAGARI_RE.search(cleaned):
        return "hi"
    tokens = re.findall(r"[a-zA-Z]+", cleaned.lower())
    if not tokens:
        return "en"
    hits = sum(1 for tok in tokens if tok in _HINGLISH_STRONG)
    if hits >= 2 or (hits == 1 and len(tokens) <= 5):
        return "hinglish"
    return "en"


def language_instruction(lang: str) -> str:
    if lang == "hi":
        return "Reply strictly in Hindi (Devanagari script). Keep codes, numbers, and URLs exact."
    if lang == "hinglish":
        return "Reply naturally in Hinglish (Roman Hindi/English mix). Keep codes, numbers, and URLs exact."
    return "Reply strictly in English."


def format_for_voice(text: str, *, strip_urls: bool = True) -> str:
    """Convert Markdown chat text into clean, concise spoken plain text without raw URLs."""
    out = (text or "").strip()
    if not out:
        return out
    if strip_urls:
        out = _MARKDOWN_LINK_RE.sub(r"\1 (link available)", out)
        out = _BARE_URL_RE.sub("link available", out)
    else:
        out = _MARKDOWN_LINK_RE.sub(r"\1 at \2", out)
    out = _BOLD_RE.sub(r"\1", out)
    out = _ITALIC_RE.sub(r"\1", out)
    out = _BACKTICK_RE.sub(r"\1", out)
    out = _HEADER_RE.sub("", out)
    out = _BULLET_RE.sub("", out)
    out = _NUMBERED_RE.sub("", out)
    # Collapse excessive newlines/spaces for natural TTS pacing.
    out = re.sub(r"\n{2,}", ". ", out)
    out = re.sub(r"\n", ". ", out)
    out = re.sub(r"\.\s*\.", ".", out)
    out = re.sub(r"[ \t]{2,}", " ", out)
    return out.strip()


def _fmt_duration(minutes: int) -> str:
    hours, rem = divmod(minutes, 60)
    return f"{hours}h {rem}m" if hours else f"{rem}m"


def _extract_hhmm(value: str | None) -> str:
    if not value:
        return "N/A"
    m = re.search(r"(\d{2}:\d{2})", value)
    return m.group(1) if m else value


def _format_offer_fast(offer: FlightOffer, *, label: str, lang: str, voice: bool) -> str:
    airline = offer.airline or "Unknown airline"
    fno = offer.flight_numbers[0] if offer.flight_numbers else ""
    fno_part = f" ({fno})" if fno else ""
    dep = _extract_hhmm(offer.departure_time)
    arr = _extract_hhmm(offer.arrival_time)
    dur = _fmt_duration(offer.total_duration_minutes)
    stops = "nonstop" if offer.stops == 0 else f"{offer.stops} stop"
    price = f"{offer.currency} {offer.price:,.2f}" if (offer.price % 1) else f"{offer.currency} {offer.price:,.0f}"

    if lang == "hi":
        base = (
            f"Google Flights से मिली सबसे {label} फ्लाइट {airline}{fno_part} है: "
            f"{offer.origin_airport} से {dep} पर प्रस्थान, {offer.destination_airport} पर {arr} पर आगमन, "
            f"कुल समय {dur} ({stops}), किराया {price}।"
        )
    elif lang == "hinglish":
        base = (
            f"Google Flights se mili sabse {label} flight {airline}{fno_part} hai: "
            f"{dep} ({offer.origin_airport}) se departure, {arr} ({offer.destination_airport}) par arrival, "
            f"duration {dur} ({stops}), aur price {price}."
        )
    else:
        base = (
            f"The {label} matching flight returned by Google Flights is {airline}{fno_part}: "
            f"departs {offer.origin_airport} at {dep}, arrives {offer.destination_airport} at {arr}, "
            f"{dur} ({stops}), for {price}."
        )
    return format_for_voice(base) if voice else base


def try_fast_followup_reply(
    user_text: str,
    last_result: FlightSearchResult | None,
    *,
    lang: str,
    voice: bool = False,
) -> str | None:
    """Answer unambiguous cached follow-ups (`cheapest`, `fastest`, `best`) in ~1 ms with 0 LLM tokens."""
    if last_result is None or not last_result.offers:
        return None
    text = (user_text or "").strip()
    if _FAST_CHEAPEST_RE.match(text) and last_result.cheapest:
        lbl = {"hi": "सस्ती", "hinglish": "sasti"}.get(lang, "cheapest")
        return _format_offer_fast(last_result.cheapest, label=lbl, lang=lang, voice=voice)
    if _FAST_FASTEST_RE.match(text) and last_result.fastest:
        lbl = {"hi": "तेज़", "hinglish": "fastest"}.get(lang, "fastest")
        return _format_offer_fast(last_result.fastest, label=lbl, lang=lang, voice=voice)
    if _FAST_BEST_RE.match(text) and last_result.best_overall:
        lbl = {"hi": "अच्छी", "hinglish": "best overall"}.get(lang, "best overall")
        return _format_offer_fast(last_result.best_overall, label=lbl, lang=lang, voice=voice)
    return None


def compact_history(messages: list[dict[str, Any]], max_tail_messages: int = 12) -> list[dict[str, Any]]:
    """Keep system message + bounded recent history without ever splitting tool-call pairs."""
    if len(messages) <= max_tail_messages + 1:
        return list(messages)

    system_msg = messages[0]
    tail = messages[1:]
    cut = max(0, len(tail) - max_tail_messages)

    # Walk forward to a safe boundary (`user` message) so we never orphan `tool` or `assistant(tool_calls)`.
    while cut < len(tail) and tail[cut].get("role") != "user":
        cut += 1

    if cut >= len(tail):
        return [system_msg] + tail[-min(4, len(tail)) :]
    return [system_msg] + tail[cut:]


class ProviderCircuitBreaker:
    """Brief cooldown cache so unavailable providers don't stall every turn in `auto` mode."""

    def __init__(self, cooldown_seconds: float = 30.0) -> None:
        self._cooldown = max(1.0, float(cooldown_seconds))
        self._open_until: dict[str, float] = {}
        self._lock = threading.Lock()

    def is_open(self, provider: str) -> bool:
        with self._lock:
            until = self._open_until.get(provider, 0.0)
            if until <= time.monotonic():
                self._open_until.pop(provider, None)
                return False
            return True

    def record_failure(self, provider: str) -> None:
        with self._lock:
            self._open_until[provider] = time.monotonic() + self._cooldown

    def record_success(self, provider: str) -> None:
        with self._lock:
            self._open_until.pop(provider, None)


def is_local_ollama_healthy(base_url: str | None = None, timeout_seconds: float = 1.5) -> bool:
    """Fast non-blocking check whether Ollama is reachable locally."""
    url = base_url or os.getenv("LOCAL_LLM_BASE_URL", DEFAULT_LOCAL_BASE_URL)
    health_url = re.sub(r"/v1/?$", "/api/tags", url.rstrip("/"))
    if not health_url.endswith("/api/tags"):
        health_url = DEFAULT_LOCAL_HEALTH_URL
    try:
        resp = requests.get(health_url, timeout=timeout_seconds)
        return resp.status_code == 200
    except requests.RequestException:
        return False


def _sanitize_error(exc: BaseException, endpoint: ProviderEndpoint) -> str:
    extra = (
        endpoint.api_key,
        os.getenv("LLM_API_KEY", ""),
        os.getenv("SERPAPI_API_KEY", ""),
    )
    return redact_secrets(f"{type(exc).__name__}: {exc}", extra)


class LLMRouter:
    """Routes chat & streaming calls across Gemini, local Ollama, or auto fallback."""

    def __init__(
        self,
        *,
        mode: str | None = None,
        primary: str | None = None,
        gemini_endpoint: ProviderEndpoint | None = None,
        local_endpoint: ProviderEndpoint | None = None,
        cooldown_seconds: float = 30.0,
        sync_client_factory=None,
        async_client_factory=None,
    ) -> None:
        self.mode = (mode or get_ai_provider_mode()).strip().lower()
        if self.mode not in ("local", "gemini", "auto"):
            self.mode = "local"
        self.primary = (primary or get_auto_primary_provider()).strip().lower()
        if self.primary not in ("gemini", "local"):
            self.primary = "gemini"

        self.gemini = gemini_endpoint or build_gemini_endpoint()
        self.local = local_endpoint or build_local_endpoint()
        self._breaker = ProviderCircuitBreaker(cooldown_seconds=cooldown_seconds)
        self._sync_factory = sync_client_factory or (
            lambda ep: OpenAI(
                api_key=ep.api_key,
                base_url=ep.base_url,
                timeout=ep.timeout_seconds,
                max_retries=1,
            )
        )
        self._async_factory = async_client_factory or (
            lambda ep: AsyncOpenAI(
                api_key=ep.api_key,
                base_url=ep.base_url,
                timeout=ep.timeout_seconds,
                max_retries=1,
            )
        )
        self._sync_clients: dict[str, Any] = {}
        self._async_clients: dict[str, Any] = {}

    def _endpoint(self, name: str) -> ProviderEndpoint:
        return self.local if name == "local" else self.gemini

    def _is_configured(self, ep: ProviderEndpoint) -> bool:
        if ep.name == "gemini":
            return bool(ep.api_key and ep.model)
        return bool(ep.base_url and ep.model)

    def candidate_providers(self) -> list[ProviderEndpoint]:
        if self.mode == "gemini":
            return [self.gemini]
        if self.mode == "local":
            return [self.local]

        # `auto` mode: primary first, then secondary fallback; skip open circuits unless both are open.
        order = [self.local, self.gemini] if self.primary == "local" else [self.gemini, self.local]
        configured = [ep for ep in order if self._is_configured(ep)]
        if not configured:
            return order[:1]
        healthy = [ep for ep in configured if not self._breaker.is_open(ep.name)]
        return healthy if healthy else configured

    def get_sync_client(self, ep: ProviderEndpoint) -> Any:
        client = self._sync_clients.get(ep.name)
        if client is None:
            client = self._sync_factory(ep)
            self._sync_clients[ep.name] = client
        return client

    def get_async_client(self, ep: ProviderEndpoint) -> Any:
        client = self._async_clients.get(ep.name)
        if client is None:
            client = self._async_factory(ep)
            self._async_clients[ep.name] = client
        return client

    def complete_sync(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        temperature: float = 0.2,
    ) -> tuple[Any, ProviderEndpoint, bool]:
        """Execute a completion with automatic fallback when `mode == 'auto'`."""
        candidates = self.candidate_providers()
        errors: list[str] = []
        for idx, ep in enumerate(candidates):
            if not self._is_configured(ep):
                errors.append(f"{ep.name}: not configured")
                continue
            try:
                client = self.get_sync_client(ep)
                kwargs: dict[str, Any] = {
                    "model": ep.model,
                    "messages": messages,
                    "tools": tools,
                    "tool_choice": "auto",
                    "temperature": temperature,
                }
                if ep.extra_body:
                    kwargs["extra_body"] = ep.extra_body
                resp = client.chat.completions.create(**kwargs)
                self._breaker.record_success(ep.name)
                return resp, ep, idx > 0
            except Exception as exc:
                self._breaker.record_failure(ep.name)
                errors.append(f"{ep.name}: {_sanitize_error(exc, ep)}")
                if self.mode != "auto":
                    raise
        raise RuntimeError(f"All AI providers failed: {'; '.join(errors)}")

    async def complete_async(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        temperature: float = 0.2,
    ) -> tuple[Any, ProviderEndpoint, bool]:
        """Async completion with automatic fallback when `mode == 'auto'`."""
        candidates = self.candidate_providers()
        errors: list[str] = []
        for idx, ep in enumerate(candidates):
            if not self._is_configured(ep):
                errors.append(f"{ep.name}: not configured")
                continue
            try:
                client = self.get_async_client(ep)
                kwargs: dict[str, Any] = {
                    "model": ep.model,
                    "messages": messages,
                    "tools": tools,
                    "tool_choice": "auto",
                    "temperature": temperature,
                }
                if ep.extra_body:
                    kwargs["extra_body"] = ep.extra_body
                resp = await client.chat.completions.create(**kwargs)
                self._breaker.record_success(ep.name)
                return resp, ep, idx > 0
            except Exception as exc:
                self._breaker.record_failure(ep.name)
                errors.append(f"{ep.name}: {_sanitize_error(exc, ep)}")
                if self.mode != "auto":
                    raise
        raise RuntimeError(f"All AI providers failed: {'; '.join(errors)}")

    def warmup_local_model(self) -> bool:
        """Warm up local Ollama model into VRAM without blocking server readiness."""
        if self.mode not in ("local", "auto") or not self._is_configured(self.local):
            return False
        if not is_local_ollama_healthy(self.local.base_url, timeout_seconds=1.5):
            return False
        try:
            client = self.get_sync_client(self.local)
            kwargs: dict[str, Any] = {
                "model": self.local.model,
                "messages": [{"role": "user", "content": "ok"}],
                "max_tokens": 1,
                "temperature": 0.0,
            }
            if self.local.extra_body:
                kwargs["extra_body"] = self.local.extra_body
            client.chat.completions.create(**kwargs)
            self._breaker.record_success("local")
            return True
        except Exception:
            return False

    def status_snapshot(self) -> dict[str, Any]:
        return {
            "provider_mode": self.mode,
            "default_provider": "local" if self.mode == "local" else self.primary,
            "gemini_active": self.mode in ("gemini", "auto"),
            "auto_primary": self.primary if self.mode == "auto" else None,
            "gemini_configured": self._is_configured(self.gemini),
            "gemini_model": self.gemini.model or None,
            "local_model": self.local.model,
            "local_base_url": self.local.base_url,
            "gemini_circuit_open": self._breaker.is_open("gemini"),
            "local_circuit_open": self._breaker.is_open("local"),
        }
