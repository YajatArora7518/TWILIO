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

from app.flight_engine.exceptions import FlightEngineError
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


_UNSUPPORTED_LANG_CUES_RE = re.compile(
    r"^\s*(?:hola|bonjour|hallo|ciao|obrigad[oa]|konn?ichiwa|annyeong(?:haseyo)?|privet|merhaba|czesc|xin\s+chao|hej|salam\b|namaste\b)\b"
    r"|\b(?:quiero\s+un\s+vuelo|necesito\s+un\s+boleto|je\s+cherche\s+un\s+vol|je\s+voudrais\s+un\s+billet|"
    r"ich\s+brauche\s+einen\s+flug|ich\s+suche\s+einen\s+flug|voglio\s+volare|vorrei\s+prenotare|quero\s+um\s+voo|"
    r"preciso\s+de\s+um\s+voo|made\s+no\s+hikouki|hanggongpyeon|mne\s+nuzhen\s+(?:bilet|reys)|uridu\s+(?:rihla|tazkira)|"
    r"ik\s+(?:wil\s+vliegen|zoek\s+een\s+vlucht)|ucus(?:lari| bileti)\s+ariyorum|szukam\s+lotu|potrzebuje\s+lotu|"
    r"toi\s+(?:can|muon)\s+(?:ve|dat\s+ve)|saya\s+(?:mau|butuh)\s+(?:tiket|penerbangan)|jag\s+(?:vill\s+flyga|letar\s+efter\s+flyg))\b",
    re.IGNORECASE,
)


def is_unsupported_language(text: str) -> bool:
    """Detect non-English greetings/phrases in English-only mode so callers get a polite English redirect."""
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    # Require meaningful evidence for transliterated Hindi; airport and city names
    # can otherwise collide with single short tokens such as "se" or "ka".
    roman_hindi = re.findall(r"[a-zA-Z]+", cleaned.lower())
    strong = {"mujhe", "muje", "dikhao", "chahiye", "batao", "bataiye",
              "kijiye", "dijiye", "kaunsi", "kaunsa", "kitna", "kitne",
              "nahi", "nahin", "sasti", "sabse", "parso"}
    non_latin = re.findall(r"[\u0900-\u097f\u0400-\u052f\u0600-\u06ff\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]", cleaned)
    return bool(_UNSUPPORTED_LANG_CUES_RE.search(cleaned)
                or (len(non_latin) >= 2 and len(non_latin) >= sum(c.isascii() and c.isalpha() for c in cleaned))
                or (set(roman_hindi) & strong and detect_user_language(cleaned) != "en"))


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
    return "Reply strictly in English. Keep codes, numbers, and URLs exact."


_ONES = (
    "", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
)
_TENS = (
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
)


def _under_thousand_words(n: int) -> str:
    parts: list[str] = []
    if n >= 100:
        parts.append(f"{_ONES[n // 100]} hundred")
        n %= 100
        if n > 0:
            parts.append("and")
    if n >= 20:
        parts.append(_TENS[n // 10])
        if n % 10:
            parts.append(_ONES[n % 10])
    elif n > 0:
        parts.append(_ONES[n])
    return " ".join(parts)


def number_to_words(n: int) -> str:
    """Convert a non-negative integer (0..999,999,999) into natural spoken English words."""
    if n < 0:
        return f"minus {number_to_words(-n)}"
    if n == 0:
        return "zero"
    if n >= 1_000_000_000:
        return str(n)
    parts: list[str] = []
    millions, rem = divmod(n, 1_000_000)
    thousands, ones = divmod(rem, 1_000)
    if millions:
        parts.append(f"{_under_thousand_words(millions)} million")
    if thousands:
        parts.append(f"{_under_thousand_words(thousands)} thousand")
    if ones:
        parts.append(_under_thousand_words(ones))
    return " ".join(parts)


_CURRENCY_SPEECH: dict[str, tuple[str, str, str, str]] = {
    "INR": ("rupee", "rupees", "paisa", "paise"),
    "₹": ("rupee", "rupees", "paisa", "paise"),
    "RS": ("rupee", "rupees", "paisa", "paise"),
    "RS.": ("rupee", "rupees", "paisa", "paise"),
    "USD": ("dollar", "dollars", "cent", "cents"),
    "$": ("dollar", "dollars", "cent", "cents"),
    "EUR": ("euro", "euros", "cent", "cents"),
    "€": ("euro", "euros", "cent", "cents"),
    "GBP": ("pound", "pounds", "penny", "pence"),
    "£": ("pound", "pounds", "penny", "pence"),
    "AED": ("dirham", "dirhams", "fils", "fils"),
    "THB": ("baht", "baht", "satang", "satang"),
    "SGD": ("Singapore dollar", "Singapore dollars", "cent", "cents"),
    "JPY": ("yen", "yen", "sen", "sen"),
}

_CURRENCY_AMOUNT_RE = re.compile(
    r"(?<!\w)(₹|\$|€|£|(?:INR|USD|EUR|GBP|AED|THB|SGD|JPY|Rs\.?)\s*)(\d{1,3}(?:,\d{2,3})*|\d+)(?:\.(\d{1,2}))?(?!\d)",
    re.IGNORECASE,
)
_DURATION_HM_RE = re.compile(r"\b(\d{1,2})h\s+(\d{1,2})m\b", re.IGNORECASE)
_DURATION_H_RE = re.compile(r"\b(\d{1,2})h\b(?!\s*clock\b)", re.IGNORECASE)
_DURATION_M_RE = re.compile(r"\b(\d{1,3})m\b", re.IGNORECASE)
_PENDING_SPEECH_TAIL_RE = re.compile(
    r"(?:₹|\$|€|£|\b(?:INR|USD|EUR|GBP|AED|THB|SGD|JPY|Rs\.?))[\s\d,.]*$|\b\d{1,2}h\s*$|https?://\S*$",
    re.IGNORECASE,
)


def _speak_currency_match(match: re.Match[str]) -> str:
    raw_cur = match.group(1).strip()
    key = raw_cur.upper()
    if key == "RS.":
        key = "RS."
    unit_info = _CURRENCY_SPEECH.get(key) or _CURRENCY_SPEECH.get(raw_cur)
    if unit_info is None:
        return match.group(0)
    sing, plur, sub_sing, sub_plur = unit_info
    int_val = int(match.group(2).replace(",", ""))
    words = f"{number_to_words(int_val)} {sing if int_val == 1 else plur}"
    frac_str = match.group(3)
    if frac_str is not None:
        frac_val = int(frac_str.ljust(2, "0"))
        if frac_val > 0:
            words += f" and {number_to_words(frac_val)} {sub_sing if frac_val == 1 else sub_plur}"
    return words


def normalize_speech_text(text: str) -> str:
    """Normalize currency amounts, durations, markdown links/URLs, and symbols for natural TTS speech."""
    if not text:
        return text
    out = _MARKDOWN_LINK_RE.sub(r"\1", text)
    out = _BARE_URL_RE.sub("", out)
    out = _HEADER_RE.sub("", out)
    out = _BULLET_RE.sub("", out)
    out = _CURRENCY_AMOUNT_RE.sub(_speak_currency_match, out)
    # Compact flight durations: "2h 15m" -> "2 hours and 15 minutes"
    def _hm(m: re.Match[str]) -> str:
        h, mins = int(m.group(1)), int(m.group(2))
        h_lbl = f"{h} {'hour' if h == 1 else 'hours'}"
        if mins == 0:
            return h_lbl
        return f"{h_lbl} and {mins} {'minute' if mins == 1 else 'minutes'}"

    out = _DURATION_HM_RE.sub(_hm, out)
    out = _DURATION_H_RE.sub(lambda m: f"{int(m.group(1))} {'hour' if int(m.group(1)) == 1 else 'hours'}", out)
    out = _DURATION_M_RE.sub(lambda m: f"{int(m.group(1))} {'minute' if int(m.group(1)) == 1 else 'minutes'}", out)
    out = out.replace("<->", " round trip to ").replace("↔", " round trip to ").replace("→", " to ")
    out = re.sub(r"\s*\|\s*", ", ", out)
    out = re.sub(r"[ \t]{2,}", " ", out)
    return out


class VoiceStreamBuffer:
    """Low-latency streaming normalizer that preserves word spacing & cross-token currency speech.

    Normal prose flushes immediately on every token (0 ms extra TTFT). Only an incomplete
    currency prefix/amount or duration suffix is held briefly until its delimiter arrives.
    """

    def __init__(self, max_hold_chars: int = 36) -> None:
        self._buf = ""
        self._max_hold = max_hold_chars

    def push(self, raw_delta: str) -> str:
        cleaned = format_voice_chunk(raw_delta)
        if not cleaned:
            return ""
        self._buf += cleaned
        if len(self._buf) <= self._max_hold:
            m = _PENDING_SPEECH_TAIL_RE.search(self._buf)
            if m:
                head = self._buf[: m.start()]
                self._buf = self._buf[m.start() :]
                return normalize_speech_text(head) if head else ""
        # Check tail even if total buffer exceeds max_hold (emit safely before match)
        m = _PENDING_SPEECH_TAIL_RE.search(self._buf)
        if m and (len(self._buf) - m.start()) <= self._max_hold:
            head = self._buf[: m.start()]
            self._buf = self._buf[m.start() :]
            return normalize_speech_text(head) if head else ""
        out = normalize_speech_text(self._buf)
        self._buf = ""
        return out

    def flush(self) -> str:
        if not self._buf:
            return ""
        out = normalize_speech_text(self._buf)
        self._buf = ""
        return out


def format_voice_chunk(chunk: str) -> str:
    """Sanitize a single streamed token for TTS WITHOUT stripping word-boundary spaces."""
    if not chunk:
        return ""
    out = chunk.replace("**", "").replace("`", "")
    # Strip isolated markdown bullets/headings only when they aren't ordinary punctuation.
    if out.strip() in {"*", "•", "#", "##", "###"}:
        return " " if (" " in out) else ""
    out = out.replace("*", "")
    return out


# ── Explicit 11-intent classifier (lightweight deterministic routing hint) ──
INTENTS_WITHOUT_TOOLS = frozenset(
    {"GENERAL_CONVERSATION", "FLIGHT_KNOWLEDGE", "GOODBYE", "CANCEL", "REASONING_QUERY"}
)

_FLIGHT_NUMBER_RE = re.compile(r"\b(?:[A-Z]{2}|[0-9][A-Z]|[A-Z][0-9])\s*-?\s*\d{2,4}\b", re.IGNORECASE)
_ROUTE_CUE_RE = re.compile(r"\b(?:from\s+[a-z]{2,}\s+to\s+[a-z]{2,}|flights?\s+(?:from|to|between|on)|fly(?:ing)?\s+(?:from|to))\b", re.IGNORECASE)
_DATE_CUE_RE = re.compile(
    r"\b(?:20\d{2}-\d{2}-\d{2}|tomorrow|tom|today|day\s+after\s+tomorrow|next\s+(?:week|month|mon(?:day)?|tue(?:sday)?|wed(?:nesday)?|thu(?:rsday)?|fri(?:day)?|sat(?:urday)?|sun(?:day)?)|"
    r"\d{1,2}\s*(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)|"
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s*\d{0,2}|"
    r"may\s+\d{1,2}|in\s+may|during\s+may|kal|parso|aaj)\b",
    re.IGNORECASE,
)
_BOOKING_CUE_RE = re.compile(r"\b(?:book(?:ing)?|booking\s+link|buy|purchase|checkout|reserve|reservation|handoff|partner\s+link|url|link\s+for)\b", re.IGNORECASE)
_SMS_CUE_RE = re.compile(r"\b(?:sms|text\s+me|send\s+(?:me\s+)?(?:a\s+)?(?:text|message)|whatsapp|bhej\s+do|bhejo)\b", re.IGNORECASE)
_SELECTION_CUE_RE = re.compile(r"\b(?:select|choose|pick|option\s*[1-9]\d*|first\s+(?:flight|one)|second\s+(?:flight|one)|third\s+(?:flight|one)|return\s+flight)\b", re.IGNORECASE)
_COMPARE_CUE_RE = re.compile(r"\b(?:cheapest|fastest|best\s+(?:flight|option|overall)|compare|shortest|lowest\s+(?:fare|price)|difference\s+between|sabse\s+sast[ia]|sabse\s+tez)\b", re.IGNORECASE)
_PREF_CUE_RE = re.compile(
    r"\b(?:nonstop|non-stop|direct\s+only|connecting|max\s+stops?|under\s+\d+|below\s+\d+|budget|business\s+class|economy|first\s+class|premium\s+economy|"
    r"one[\s-]?way|round[\s-]?trip|return\s+trip|ek\s+tarfa|aana\s+jaana|wapas|"
    r"\d+\s+(?:adults?|passengers?|people|log|yatri)|morning\s+flights?|evening\s+flights?|seedhi\s+flight|sast[ia]\s+flight)\b",
    re.IGNORECASE,
)
_SHORT_CONSENT_RE = re.compile(
    r"^\s*(?:yes|yeah|yep|yup|sure|ok(?:ay)?|please|go\s+ahead|send\s+it|text\s+it|text\s+me|haan|han|haa|ji|bhej\s+do|no|nope|nah|nahi|no\s+thanks|don'?t|do\s+not|mat\s+bhejo)[!.?\s]*$",
    re.IGNORECASE,
)
_PENDING_SLOT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("sms_consent", re.compile(r"\b(?:by\s+sms|via\s+sms|send\s+(?:the\s+|full\s+)?(?:details|itinerary|link)|text\s+(?:you|the\s+details|me)|consent\s+(?:to|for)\s+(?:sms|text))\b", re.IGNORECASE)),
    ("trip_type", re.compile(r"\b(?:one[\s-]?way.{0,24}round[\s-]?trip|round[\s-]?trip.{0,24}one[\s-]?way)\b", re.IGNORECASE)),
    ("return_date", re.compile(r"\b(?:return\s+date|when\s+(?:would\s+you\s+like\s+to|do\s+you)\s+return|returning\s+on)\b", re.IGNORECASE)),
    ("departure_date", re.compile(r"\b(?:departure\s+date|travel\s+date|what\s+date|which\s+date|when\s+would\s+you\s+like\s+to\s+(?:fly|travel|depart))\b", re.IGNORECASE)),
    ("origin", re.compile(r"\b(?:departure\s+(?:city|airport)|origin\s+(?:city|airport)|flying\s+from|departing\s+from|leaving\s+from|where\s+are\s+you\s+(?:flying|departing|leaving)\s+from)\b", re.IGNORECASE)),
    ("airport", re.compile(r"\b(?:which\s+airport|multiple\s+airports|choose\s+an\s+airport|prefer\s+(?:[A-Z]{3})\s+or\s+(?:[A-Z]{3}))\b", re.IGNORECASE)),
    ("destination", re.compile(r"\b(?:destination|which\s+city|arrival\s+(?:city|airport)|where\s+would\s+you\s+like\s+to\s+(?:fly|go|travel))\b", re.IGNORECASE)),
    ("passengers", re.compile(r"\b(?:how\s+many\s+(?:passengers|adults|people|travelers|seats))\b", re.IGNORECASE)),
    ("cabin", re.compile(r"\b(?:which\s+cabin|travel\s+class|economy.{0,24}business|business.{0,24}economy)\b", re.IGNORECASE)),
    ("budget", re.compile(r"\b(?:maximum\s+budget|price\s+range|what\s+budget|how\s+much.{0,20}spend)\b", re.IGNORECASE)),
    ("stops", re.compile(r"\b(?:nonstop|non-stop|how\s+many\s+stops|stops?\s+(?:are\s+acceptable|okay|ok|fine)|connecting\s+flights?)\b", re.IGNORECASE)),
    ("time", re.compile(r"\b(?:time\s+of\s+day|morning\s+or\s+evening|preferred\s+(?:departure\s+)?time)\b", re.IGNORECASE)),
    ("selection", re.compile(r"\b(?:which\s+(?:flight|option)|select\s+an?\s+option|option\s+number)\b", re.IGNORECASE)),
)
_FLIGHT_TOPIC_QUESTION_RE = re.compile(
    r"\b(?:flight|trip|date|city|airport|one[\s-]?way|round[\s-]?trip|cabin|budget|stops?|option|sms|booking|passengers?|adults?|airline)\b",
    re.IGNORECASE,
)


def detect_pending_clarification(last_assistant_text: str) -> str | None:
    """Detect what slot (if any) the assistant just asked the caller to clarify."""
    txt = (last_assistant_text or "").strip()
    if not txt or "?" not in txt:
        return None
    for slot, pat in _PENDING_SLOT_PATTERNS:
        if pat.search(txt):
            return slot
    if _FLIGHT_TOPIC_QUESTION_RE.search(txt):
        return "any_clarification"
    return None
_GOODBYE_RE = re.compile(
    r"^\s*(?:bye|goodbye|good\s+bye|see\s+you|take\s+care|have\s+a\s+(?:good|nice|great)\s+day|alvida|khuda\s+hafiz|that'?s\s+all|nothing\s+else)"
    r"(?:[\s,!.]*(?:bye|goodbye|good\s+bye|see\s+you|take\s+care|have\s+a\s+(?:good|nice|great)\s+day|thanks|thank\s+you))*[!.?\s]*$",
    re.IGNORECASE,
)
_CANCEL_RE = re.compile(
    r"^\s*(?:(?:please|kindly)\s+|(?:can|could|would)\s+you\s+|i\s+(?:want|would\s+like)\s+to\s+)?"
    r"(?:cancel|stop|never\s*mind|nevermind|forget\s+it|reset|start\s+over|clear\s+search|abort"
    r"|(?:cancel|stop|abort|clear|reset)\s+(?:(?:this|my|the|our|current)\s+){0,2}(?:flight\s+)?search)"
    r"(?:\s*,?\s*please)?[!.?\s]*$", re.IGNORECASE,
)
_SELF_CONTAINED_RE = re.compile(
    r"\b(?:hypothetical(?:ly)?|fictional|(?:made[- ]up|invented|imaginary)\s+(?:flight|airline|scenario|example|problem)|(?:reasoning|logic|logical|math|arithmetic)\s+(?:quiz|puzzle|problem|exercise|question)"
    r"|self[- ]contained|(?:do\s+not|don['’]t|no\s+need\s+to)\s+(?:search|look\s+up|use\s+(?:the\s+)?(?:flight\s+)?tools))\b",
    re.IGNORECASE,
)


def is_self_contained_reasoning(text: str) -> bool:
    """Recognize explicit reasoning-only requests, even with an active flight search."""
    from app.reasoning import requested_choice_labels
    return bool(_SELF_CONTAINED_RE.search(text or "") or requested_choice_labels(text or ""))


_KNOWLEDGE_CUE_RE = re.compile(
    r"\b(?:what\s+(?:is|are|does|do)|explain|meaning\s+of|define|difference\s+between|how\s+(?:does|do|early|long\s+before)|"
    r"layover|stopover|red[- ]eye|boarding\s+pass|check[- ]?in|baggage\s+allowance|carry[- ]?on|checked\s+bag|"
    r"pnr|iata|nonstop\s+vs|direct\s+vs|codeshare|connecting\s+flight|terminal|gate\s+change|tsa|immigration|customs|"
    r"visa|refund(?:able)?|basic\s+economy|economy\s+vs\s+business|cabin\s+class|airport\s+code|jet\s+lag|turbulence|"
    r"open[- ]jaw|multi[- ]city|one[- ]way\s+vs\s+round[- ]trip|hand\s+luggage|overbooking|standby)\b",
    re.IGNORECASE,
)
_GENERAL_CHAT_RE = re.compile(
    r"^\s*(?:hi|hello|hey|good\s+(?:morning|afternoon|evening)|how\s+are\s+you|who\s+are\s+you|what'?s\s+your\s+name|"
    r"what\s+can\s+you\s+(?:do|help)|help|thank(?:s|\s+you)|ok(?:ay)?|got\s+it|great|awesome|cool|nice|sure|sounds\s+good|"
    r"please|sorry|excuse\s+me|are\s+you\s+(?:there|an?\s+ai|real)|how'?s\s+it\s+going|namaste|salam)\b",
    re.IGNORECASE,
)
_SEARCH_ACTION_RE = re.compile(
    r"\b(?:search|find|show|check|look\s+up|get\s+me|need\s+a\s+(?:\w+\s+)?flight|want\s+to\s+fly|tickets?|flights?|chahiye|dikhao|batao|dhundh?o|jaana|jana|udna)\b",
    re.IGNORECASE,
)


def classify_turn_intent(
    user_text: str,
    *,
    has_active_results: bool = False,
    has_selected_offer: bool = False,
    has_booking_handoff: bool = False,
    last_assistant_text: str = "",
    pending_slot: str | None = None,
    has_partial_request: bool = False,
) -> str:
    """Deterministically, statefully classify a user turn into one of the 11 intents.

    Crucially, short contextual answers to a pending clarification question
    (e.g. 'One way, please.', 'Tomorrow', '2 adults', 'Mumbai', 'Yes, send it')
    MUST keep tools enabled instead of falling back to GENERAL_CONVERSATION.
    """
    text = (user_text or "").strip()
    if not text:
        return "CLARIFICATION"
    if _GOODBYE_RE.match(text):
        return "GOODBYE"
    if _CANCEL_RE.match(text):
        return "CANCEL"
    if is_self_contained_reasoning(text):
        return "REASONING_QUERY"
    if _SMS_CUE_RE.search(text):
        return "SMS_CONSENT"

    resolved_pending = pending_slot or detect_pending_clarification(last_assistant_text)

    # Pure aviation terminology / general flight Q&A — NO tools needed (even mid-conversation!).
    has_route = bool(_ROUTE_CUE_RE.search(text))
    has_date = bool(_DATE_CUE_RE.search(text))
    has_fno = bool(_FLIGHT_NUMBER_RE.search(text))
    has_search_verb = bool(_SEARCH_ACTION_RE.search(text))
    has_booking = bool(_BOOKING_CUE_RE.search(text))
    has_pref = bool(_PREF_CUE_RE.search(text))

    if _KNOWLEDGE_CUE_RE.search(text) and not has_route and not has_date and not has_fno:
        return "FLIGHT_KNOWLEDGE"

    # Contextual SMS consent reply ("Yes", "Haan bhej do", "No thanks")
    if resolved_pending == "sms_consent" and _SHORT_CONSENT_RE.match(text):
        return "SMS_CONSENT"

    # Clear flight-status / search / booking / selection requests always keep tools enabled.
    if has_booking and (has_active_results or has_selected_offer or has_booking_handoff):
        return "BOOKING_LINK"
    if has_fno and not re.search(r"\b(?:what\s+is|meaning|explain)\b", text, re.IGNORECASE):
        return "FLIGHT_SEARCH"
    if has_route and (has_date or has_search_verb):
        return "FLIGHT_SEARCH"
    if has_active_results and _COMPARE_CUE_RE.search(text):
        return "FLIGHT_COMPARISON"
    if (has_active_results or resolved_pending == "selection") and _SELECTION_CUE_RE.search(text) and not _KNOWLEDGE_CUE_RE.search(text):
        return "FLIGHT_SELECTION"
    if (has_active_results or has_partial_request or resolved_pending is not None) and has_pref and not _KNOWLEDGE_CUE_RE.search(text):
        return "PREFERENCE_UPDATE" if has_active_results else "FLIGHT_SEARCH"

    # Stateful pending-clarification answer: keep tools enabled so the LLM updates state & searches!
    if resolved_pending is not None:
        is_pure_greeting_only = bool(re.match(r"^\s*(?:hi|hello|hey|namaste|salam|who\s+are\s+you|how\s+are\s+you|what\s+can\s+you\s+do)[!.?\s]*$", text, re.IGNORECASE))
        if not is_pure_greeting_only:
            if resolved_pending == "sms_consent":
                return "SMS_CONSENT"
            if resolved_pending == "selection" and has_active_results:
                return "FLIGHT_SELECTION"
            return "FLIGHT_SEARCH"

    # Pure greetings, introductions, small talk, capabilities, thanks, acknowledgments — NO tools needed!
    if _GENERAL_CHAT_RE.search(text) and not has_route and not has_date and not has_search_verb and not has_booking and not has_fno and not has_pref:
        return "GENERAL_CONVERSATION"

    # Short search request missing route/date -> clarification / search (tools kept ON if partial state exists).
    if has_route or has_date or has_search_verb or has_booking or has_pref:
        if has_partial_request or (has_route and has_date):
            return "FLIGHT_SEARCH"
        return "CLARIFICATION"

    return "GENERAL_CONVERSATION"


def classify_runtime_error(exc: BaseException) -> tuple[str, str]:
    """Map runtime exceptions to `(error_code, honest_user_message)` without exposing secrets."""
    name = type(exc).__name__.lower()
    msg = str(exc).lower()

    if isinstance(exc, FlightEngineError) or "serpapi" in msg or "flightengine" in name or "requesttimeouterror" in name or "quota" in msg or "rate limit" in msg:
        return (
            "flight_provider_unavailable",
            "The live flight search provider is temporarily unavailable. No demo flights were shown. Please try again shortly.",
        )
    if "timeout" in name or "timed out" in msg:
        return (
            "model_timeout",
            "The local language model took too long to respond. Please try again in a moment.",
        )
    if (
        "connection" in name
        or "connecterror" in name
        or "refused" in msg
        or "unreachable" in msg
        or "no ai provider available" in msg
    ):
        return (
            "model_unavailable",
            "The local language model (Ollama) is currently unavailable. Please make sure Ollama is running and try again.",
        )
    if "json" in name or "validation" in name or "empty response" in msg or "invalid" in msg:
        return (
            "invalid_model_response",
            "I received an incomplete response while answering that. Could you please repeat your question?",
        )
    return (
        "internal_error",
        "I ran into an unexpected error while processing that request. Please try again.",
    )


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
    out = normalize_speech_text(out)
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


_FAST_OPTION_NUM_RE = re.compile(
    r"^\s*(?:tell\s+me\s+about|what\s+about|details?\s+(?:for|of|on)|show(?:\s+me)?|check|repeat)?\s*(?:flight\s+|option\s+#?\s*)([1-9]\d*)[?.!\s]*$",
    re.IGNORECASE,
)


def try_fast_followup_reply(
    user_text: str,
    last_result: FlightSearchResult | None,
    *,
    lang: str,
    voice: bool = False,
) -> str | None:
    """Answer unambiguous cached follow-ups (`cheapest`, `fastest`, `best`, `option N`) in ~1 ms.

    Strictly enforces active `max_budget` so out-of-budget offers are never recommended.
    """
    if last_result is None or not last_result.offers:
        return None
    text = (user_text or "").strip()
    max_b = last_result.request.max_budget
    valid_offers = [o for o in last_result.offers if max_b is None or o.price <= max_b]
    if not valid_offers:
        return None

    m_opt = _FAST_OPTION_NUM_RE.match(text)
    if m_opt:
        idx = int(m_opt.group(1))
        if 1 <= idx <= len(valid_offers):
            return _format_offer_fast(valid_offers[idx - 1], label=f"option {idx}", lang=lang, voice=voice)
        return f"Only {len(valid_offers)} matching flight option(s) are available in this search. Please choose a number from 1 to {len(valid_offers)}."

    def _within(offer: FlightOffer | None) -> bool:
        return offer is not None and (max_b is None or offer.price <= max_b)

    if _FAST_CHEAPEST_RE.match(text) and _within(last_result.cheapest):
        lbl = {"hi": "सस्ती", "hinglish": "sasti"}.get(lang, "cheapest")
        return _format_offer_fast(last_result.cheapest, label=lbl, lang=lang, voice=voice)
    if _FAST_FASTEST_RE.match(text) and _within(last_result.fastest):
        lbl = {"hi": "तेज़", "hinglish": "fastest"}.get(lang, "fastest")
        return _format_offer_fast(last_result.fastest, label=lbl, lang=lang, voice=voice)
    if _FAST_BEST_RE.match(text) and _within(last_result.best_overall):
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
        for index in range(len(tail) - 1, -1, -1):
            if tail[index].get("role") == "user":
                return [system_msg] + tail[index:]
        return list(messages)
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
        os.getenv("TWILIO_AUTH_TOKEN", ""),
        os.getenv("TWILIO_ACCOUNT_SID", ""),
        os.getenv("ADMIN_API_TOKEN", ""),
        os.getenv("AVIATIONSTACK_API_KEY", ""),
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
        self.local_inference_verified: bool = False
        self.local_last_warmup_error: str | None = None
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

    async def aclose(self) -> None:
        clients = tuple(self._async_clients.values())
        self._async_clients.clear()
        first_error = None
        for client in clients:
            close = getattr(client, "aclose", None) or getattr(client, "close", None)
            if close is None:
                continue
            try:
                await close()
            except Exception as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error

    def complete_sync(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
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
                    "temperature": temperature,
                }
                if tools is not None:
                    kwargs.update(tools=tools, tool_choice="auto")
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
        tools: list[dict[str, Any]] | None,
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
                    "temperature": temperature,
                }
                if tools is not None:
                    kwargs.update(tools=tools, tool_choice="auto")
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
            self.local_inference_verified = False
            self.local_last_warmup_error = "local provider not enabled or not configured"
            return False
        if not is_local_ollama_healthy(self.local.base_url, timeout_seconds=1.5):
            self.local_inference_verified = False
            self.local_last_warmup_error = "Ollama HTTP endpoint unreachable"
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
            resp = client.chat.completions.create(**kwargs)
            if not getattr(resp, "choices", None):
                self.local_inference_verified = False
                self.local_last_warmup_error = "empty choices returned by local model"
                return False
            self._breaker.record_success("local")
            self.local_inference_verified = True
            self.local_last_warmup_error = None
            return True
        except Exception as exc:
            self.local_inference_verified = False
            self.local_last_warmup_error = _sanitize_error(exc, self.local)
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
            "local_inference_verified": self.local_inference_verified,
            "local_last_warmup_error": self.local_last_warmup_error,
            "gemini_circuit_open": self._breaker.is_open("gemini"),
            "local_circuit_open": self._breaker.is_open("local"),
        }
