"""Conversational flight assistant powered by Gemini / Local Ollama + GlobalFlightSearchEngine.

Modes:
- `FLIGHT_SEARCH_MODE`: `live` (default, real SerpApi) or `mock` (explicit testing mode).
- `AI_PROVIDER_MODE`: `gemini` (default), `local` (Ollama), or `auto` (automatic fallback).
- `RESPONSE_FORMAT`: `chat` (default) or `voice` (plain spoken sentences, no Markdown).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
import uuid
from collections.abc import AsyncIterator
from datetime import datetime
from typing import Any, Callable

from dotenv import load_dotenv
from openai import AsyncOpenAI, OpenAI
from pydantic import ValidationError as PydanticValidationError

from app.flight_engine.exceptions import (
    AirportResolutionError,
    AmbiguousLocationError,
    FlightEngineError,
    ValidationError,
)
from app.flight_engine.airports import COUNTRY_NAME_TO_CODE
from app.flight_engine.guards import (
    coerce_search_args,
    extract_booking_selection,
    extract_budget_preference,
    extract_budget_exclusive,
    extract_duration_preference,
    extract_flight_time_updates,
    extract_compound_updates,
    extract_explicit_adults,
    extract_explicit_budget,
    extract_explicit_currency,
    extract_origin_change,
    extract_stop_preference,
    format_deterministic_booking_reply,
    format_deterministic_search_reply,
    format_missing_date_prompt,
    resolve_relative_date,
    has_booking_intent,
    has_explicit_date_cue,
    is_allowed_live_tool,
    recover_user_city_from_text,
    resolve_explicit_relative_date,
)
from app.flight_engine.handoff import BookingHandoffStore
from app.flight_engine.models import BookingOptionsResult, FlightOffer, FlightSearchResult, SortBy
from app.flight_engine.security import redact_secrets
from app.flight_engine.service import GlobalFlightSearchEngine
from app.flights import book_flight, get_live_flight_status, search_flights
from app.llm_router import (
    INTENTS_WITHOUT_TOOLS,
    LLMRouter,
    VoiceStreamBuffer,
    classify_turn_intent,
    compact_history,
    detect_pending_clarification,
    detect_user_language,
    format_for_voice,
    format_voice_chunk,
    get_response_format,
    is_unsupported_language,
    is_self_contained_reasoning,
    language_instruction,
    try_fast_followup_reply,
)
from app.reasoning import (ReasoningState, try_reasoning_reply, requested_choice_labels,
                           requested_word_limit, spoken_word_count, normalize_choice_answer)
from app.sms import send_booking_sms, send_options_sms

load_dotenv()

DEFAULT_PUBLIC_BASE_URL = "http://localhost:8000"


def _choice_token_budgets(user_text: str) -> tuple[int, int]:
    """Return adaptive (initial_max_tokens, retry_max_tokens) for choice reasoning.

    Retry budget is ALWAYS >= initial budget (never shrink after truncation).
    """
    raw_len = len((user_text or "").strip())
    default_init = 512 if raw_len < 160 else 768
    try:
        init_b = max(256, int(os.getenv("CHOICE_INITIAL_MAX_TOKENS", str(default_init))))
    except ValueError:
        init_b = default_init
    try:
        retry_b = max(init_b, int(os.getenv("CHOICE_RETRY_MAX_TOKENS", "1024")))
    except ValueError:
        retry_b = max(init_b, 1024)
    return init_b, retry_b


def _has_repetition_loop(text: str) -> bool:
    """Detect degenerate repetition loops without false-positiving on structured option tables.

    Structured 4-option flight comparisons legitimately reuse short phrases (e.g.
    "total cost = base + fee") once per option across paragraphs. Genuine loops
    repeat a 6-word phrase 3+ times within a tight 60-word window OR repeat an
    8-word phrase 4+ times anywhere in the response.
    """
    cleaned = re.sub(r"\s+", " ", (text or "").strip().lower())
    if len(cleaned) < 60:
        return False
    words = cleaned.split()
    if len(words) < 18:
        return False
    positions: dict[tuple[str, ...], list[int]] = {}
    for i in range(len(words) - 5):
        gram = tuple(words[i : i + 6])
        hits = positions.setdefault(gram, [])
        hits.append(i)
        if len(hits) >= 3 and (hits[-1] - hits[-3]) <= 60:
            return True
    if len(words) >= 32:
        seen8: dict[tuple[str, ...], int] = {}
        for i in range(len(words) - 7):
            g8 = tuple(words[i : i + 8])
            c8 = seen8.get(g8, 0) + 1
            if c8 >= 4:
                return True
            seen8[g8] = c8
    return False


_CHOICE_FALLBACK_RE = re.compile(r"\bFinal\s+answer\s*:\s*([A-Z])\b", re.I)

# Compact, high-signal prompt (~45% smaller than Phase 2 to reduce TTFT & token cost).
SYSTEM_PROMPT = """You are an accurate, concise live flight assistant.
Today: {today}. Mode: {mode_label}.
Style: {style_rule}

Rules:
- Reply in English only, not Hindi or Hinglish. Keep airport codes, flight numbers, prices, times, and URLs exact.
- Convert relative dates ("tomorrow", "20 January") to future YYYY-MM-DD.
- For real flights, NEVER invent prices, airlines, schedules, durations, stops, baggage, or booking URLs. Only cite tool outputs.
- For self-contained hypothetical questions or puzzles, use only supplied facts, do not call flight tools, and distinguish hypothetical figures from real offers.
- Check all conditions before choosing an option, verify arithmetic and units, state missing assumptions rather than guessing. Give a brief checkable explanation when asked. In yes/no questions, make the verdict consistent with the explanation; never give contradictory verdicts.
- Describe cheapest/fastest/best as matching offers returned by Google Flights, never the entire market.
- Never claim a ticket is purchased. Never display raw booking tokens as URLs.
- Always state fare changes (`fare_change_summary`) when present, and clearly separate `fallback_search_url` from verified booking/handoff links.
- Ask briefly only for missing fields (origin, destination, departure_date) or when `status == "needs_clarification"`. NEVER default a missing departure date to today — ask the user first.
- Preserve unchanged preferences across turns. When changing one field, pass ONLY that field. Use `clear_fields` to remove constraints (e.g. ["max_stops"], ["max_budget"], ["return_date"]).
- Map "nonstop"/"direct"/"no halt" to `max_stops: 0`. Windows: morning 05:00-11:59, afternoon 12:00-16:59, evening 17:00-21:59, night 21:00-23:59.
- ALWAYS call `get_booking_options` when the user asks for a booking link, URL, or how to book; NEVER claim links are unavailable or invent a Google Flights / airline URL without calling it first.
- Round-trip: call `select_return_flights` on an outbound flight with `has_departure_token: true`, then `get_booking_options` on the chosen return flight.
- On provider errors or quota exhaustion, explain honestly without mock fallbacks."""

LIVE_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_live_flights",
            "description": (
                "Search live worldwide flights via Google Flights (SerpApi) and update saved criteria. "
                "Omit unchanged fields to keep previous preferences. Use `clear_fields` to remove constraints."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "origin": {"type": "string", "description": "Origin city or airport name exactly as the user wrote it (e.g., 'Mumbai', 'Reykjavik', 'London'). Do NOT guess 3-letter IATA codes unless the user typed one."},
                    "destination": {"type": "string", "description": "Destination city or airport name exactly as the user wrote it (e.g., 'Bangkok', 'Queenstown, NZ'). Do NOT guess 3-letter IATA codes unless the user typed one."},
                    "departure_date": {"type": "string", "description": "Future YYYY-MM-DD date."},
                    "return_date": {"type": "string", "description": "YYYY-MM-DD return date for round-trip."},
                    "trip_type": {"type": "string", "enum": ["one_way", "round_trip"]},
                    "adults": {"type": "integer", "minimum": 1, "maximum": 9},
                    "children": {"type": "integer", "minimum": 0, "maximum": 8},
                    "infants_in_seat": {"type": "integer", "minimum": 0, "maximum": 8},
                    "infants_on_lap": {"type": "integer", "minimum": 0, "maximum": 9},
                    "cabin_class": {"type": "string", "enum": ["economy", "premium_economy", "business", "first"]},
                    "max_stops": {"type": "integer", "enum": [0, 1, 2], "description": "0=nonstop, 1<=1 stop, 2<=2 stops."},
                    "max_budget": {"type": "number", "description": "Max total fare in selected currency."},
                    "max_budget_exclusive": {"type": "boolean", "description": "True only if the user explicitly requires strictly below the budget."},
                    "max_duration_minutes": {"type": "integer", "minimum": 0, "description": "Maximum elapsed duration in minutes per leg, inclusive."},
                    "currency": {"type": "string", "description": "3-letter ISO currency (default INR)."},
                    "departure_time_from": {"type": "string", "description": "HH:MM (24h)."},
                    "departure_time_to": {"type": "string", "description": "HH:MM (24h)."},
                    "arrival_time_from": {"type": "string", "description": "HH:MM (24h)."},
                    "arrival_time_to": {"type": "string", "description": "HH:MM (24h)."},
                    "preferred_airlines": {"type": "array", "items": {"type": "string"}},
                    "excluded_airlines": {"type": "array", "items": {"type": "string"}},
                    "sort_by": {"type": "string", "enum": ["best", "cheapest", "fastest"]},
                    "clear_fields": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "select_return_flights",
            "description": "Select a round-trip outbound flight (`has_departure_token: true`) to fetch return flights.",
            "parameters": {
                "type": "object",
                "properties": {
                    "selection": {"type": "string", "description": "1-based rank, 'cheapest', 'fastest', 'best', or offer_id."}
                },
                "required": ["selection"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_booking_options",
            "description": "Fetch verified booking partners, revalidated prices, baggage, and safe booking links for a selected flight.",
            "parameters": {
                "type": "object",
                "properties": {
                    "selection": {"type": "string", "description": "1-based rank, 'cheapest', 'fastest', 'best', or offer_id."}
                },
                "required": ["selection"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "reset_flight_search",
            "description": "Clear saved flight search criteria and results.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_live_flight_status",
            "description": "Check live flight status, delay, terminal, and gate for a specific flight number.",
            "parameters": {
                "type": "object",
                "properties": {"flight_number": {"type": "string"}},
                "required": ["flight_number"],
            },
        },
    },
]

MOCK_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_mock_flights",
            "description": "MOCK TESTING ONLY: Search local SQLite sample flights (not live fares).",
            "parameters": {
                "type": "object",
                "properties": {
                    "origin": {"type": "string"},
                    "dest": {"type": "string"},
                    "date": {"type": "string"},
                    "time_window": {"type": "string", "enum": ["morning", "afternoon", "evening"]},
                    "nonstop_only": {"type": "boolean"},
                    "origin_airport": {"type": "string"},
                    "sort_by": {"type": "string", "enum": ["price", "departure", "earliest", "stops"]},
                },
                "required": ["origin", "dest", "date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "book_mock_flight",
            "description": "MOCK TESTING ONLY: Simulate a booking in local SQLite.",
            "parameters": {
                "type": "object",
                "properties": {
                    "flight_id": {"type": "string"},
                    "passenger_name": {"type": "string"},
                    "passengers": {"type": "integer"},
                    "phone": {"type": "string"},
                },
                "required": ["flight_id", "passenger_name", "passengers"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "send_options_sms",
            "description": "MOCK TESTING ONLY: Log sample flight options SMS.",
            "parameters": {
                "type": "object",
                "properties": {
                    "phone": {"type": "string"},
                    "flight_ids": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
    },
    LIVE_TOOLS[-1],
]

TOOLS = LIVE_TOOLS


def get_flight_search_mode() -> str:
    mode = os.getenv("FLIGHT_SEARCH_MODE", "live").strip().lower()
    return "mock" if mode == "mock" else "live"


def create_client() -> OpenAI:
    api_key = os.getenv("LLM_API_KEY", "").strip()
    base_url = os.getenv("LLM_BASE_URL", "").strip() or None
    return OpenAI(api_key=api_key, base_url=base_url, timeout=30.0)


def create_async_client() -> AsyncOpenAI:
    api_key = os.getenv("LLM_API_KEY", "").strip()
    base_url = os.getenv("LLM_BASE_URL", "").strip() or None
    return AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=30.0)


def get_model_name() -> str:
    model = os.getenv("LLM_MODEL", "").strip()
    if not model:
        raise ValueError("LLM_MODEL is not set in environment.")
    return model


def _fmt_duration(minutes: int) -> str:
    hours, rem = divmod(minutes, 60)
    return f"{hours}h {rem}m" if hours else f"{rem}m"


def _summarize_offer(offer: FlightOffer) -> dict[str, Any]:
    return {
        "rank": offer.rank_position,
        "offer_id": offer.offer_id,
        "flight_id": offer.flight_numbers[0] if offer.flight_numbers else offer.offer_id,
        "airline": offer.airline,
        "airlines": offer.airlines,
        "flight_numbers": offer.flight_numbers,
        "origin_airport": offer.origin_airport,
        "dest_airport": offer.destination_airport,
        "destination_airport": offer.destination_airport,
        "departure_time": offer.departure_datetime_iso or offer.departure_time,
        "arrival_time": offer.arrival_datetime_iso or offer.arrival_time,
        "departure_local": offer.departure_time,
        "arrival_local": offer.arrival_time,
        "departure_timezone": offer.departure_timezone,
        "arrival_timezone": offer.arrival_timezone,
        "total_duration_minutes": offer.total_duration_minutes,
        "total_duration_text": _fmt_duration(offer.total_duration_minutes),
        "stops": offer.stops,
        "layovers": [
            {
                "airport": lay.airport,
                "duration_minutes": lay.duration_minutes,
                "duration_text": _fmt_duration(lay.duration_minutes) if lay.duration_minutes else None,
                "overnight": lay.overnight,
            }
            for lay in offer.layovers
        ],
        "price": offer.price,
        "currency": offer.currency,
        "cabin_class": offer.cabin_class,
        "baggage_info": offer.baggage_info,
        "has_booking_token": bool(offer.booking_token),
        "has_departure_token": bool(offer.departure_token),
        "rank_score": offer.rank_score,
        "recommendation_reason": offer.recommendation_reason,
    }


def _compact_offer_for_llm(offer: FlightOffer, labels: list[str]) -> dict[str, Any]:
    """Ultra-compact offer representation for LLM context (~65% fewer tokens than full dict)."""
    entry: dict[str, Any] = {
        "rank": offer.rank_position,
        "airline": offer.airline,
        "flight": offer.flight_numbers[0] if offer.flight_numbers else offer.offer_id,
        "route": f"{offer.origin_airport}->{offer.destination_airport}",
        "dep": offer.departure_time,
        "arr": offer.arrival_time,
        "dur": _fmt_duration(offer.total_duration_minutes),
        "stops": offer.stops,
        "price": offer.price,
        "currency": offer.currency,
    }
    if labels:
        entry["labels"] = labels
    if offer.layovers:
        entry["layovers"] = [
            f"{l.airport}({_fmt_duration(l.duration_minutes) if l.duration_minutes else '?'})"
            for l in offer.layovers
        ]
    if offer.baggage_info:
        entry["bags"] = offer.baggage_info[:2]
    if offer.has_departure_token if hasattr(offer, "has_departure_token") else offer.departure_token:
        entry["has_departure_token"] = True
    if offer.booking_token:
        entry["has_booking_token"] = True
    return entry


def _serialize_search_result(result: FlightSearchResult, limit: int = 5) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return `(llm_compact_payload, full_session_offers)` so LLM context stays small inside 4096 tokens."""
    cheap_id = result.cheapest.offer_id if result.cheapest else None
    fast_id = result.fastest.offer_id if result.fastest else None
    best_id = result.best_overall.offer_id if result.best_overall else None

    def _labels_for(offer: FlightOffer) -> list[str]:
        tags: list[str] = []
        if offer.offer_id == cheap_id:
            tags.append("cheapest")
        if offer.offer_id == fast_id:
            tags.append("fastest")
        if offer.offer_id == best_id:
            tags.append("best_overall")
        return tags

    # Guarantee cheapest, fastest, and best_overall from the COMPLETE eligible pool
    # are never dropped by display truncation (`offers[:limit]`).
    selected: list[FlightOffer] = list(result.offers[:limit])
    seen_ids = {o.offer_id for o in selected}
    for pinned in (result.cheapest, result.fastest, result.best_overall):
        if pinned is not None and pinned.offer_id not in seen_ids:
            selected.append(pinned)
            seen_ids.add(pinned.offer_id)

    def _short_pin(offer: FlightOffer | None) -> str | None:
        if offer is None:
            return None
        fno = offer.flight_numbers[0] if offer.flight_numbers else offer.offer_id
        return f"{offer.airline} ({fno}) — {offer.currency} {offer.price:,.2f}, {_fmt_duration(offer.total_duration_minutes)}"

    full_offers = [{**_summarize_offer(o), "labels": _labels_for(o)} for o in selected]
    compact_criteria = {
        k: v
        for k, v in {
            "origin": result.request.origin,
            "destination": result.request.destination,
            "departure_date": result.request.departure_date.isoformat(),
            "return_date": result.request.return_date.isoformat() if result.request.return_date else None,
            "trip_type": result.request.trip_type.value if result.request.trip_type else "one_way",
            "adults": result.request.adults,
            "children": result.request.children or None,
            "cabin_class": result.request.cabin_class.value,
            "max_stops": result.request.max_stops,
            "max_budget": result.request.max_budget,
            "max_budget_exclusive": result.request.max_budget_exclusive,
            "max_duration_minutes": result.request.max_duration_minutes,
            "currency": result.request.currency,
            "dep_from": result.request.departure_time_from,
            "dep_to": result.request.departure_time_to,
            "sort_by": result.request.sort_by.value,
        }.items()
        if v is not None
    }

    llm_payload = {
        "status": "ok" if result.offers else "no_matches",
        "mode": "live",
        "is_return_leg": result.is_return_leg,
        "resolved": f"{','.join(result.resolved_origin.codes)} -> {','.join(result.resolved_destination.codes)}",
        "active_criteria": compact_criteria,
        "ranking_guardrails": {
            "cheapest": _short_pin(result.cheapest),
            "fastest": _short_pin(result.fastest),
            "best_overall": _short_pin(result.best_overall),
        },
        "matching_count": len(result.offers),
        "offers": [_compact_offer_for_llm(o, _labels_for(o)) for o in selected],
        "empty_reason": result.empty_reason,
        "cache_hit": result.cache_hit,
        "market_note": "Matching offers returned by Google Flights, not the entire market.",
    }
    return llm_payload, full_offers


def _parse_selection(selection: Any) -> int | str:
    if isinstance(selection, int):
        return selection
    text = str(selection or "").strip()
    if text.isdigit():
        return int(text)
    return text


def _clean_assistant_message_dict(message: Any) -> dict[str, Any]:
    """Serialize assistant tool-call message while preserving provider extensions (e.g. Gemini `extra_content`)."""
    raw = message.model_dump(exclude_none=True)
    cleaned: dict[str, Any] = dict(raw)
    cleaned["role"] = "assistant"
    if raw.get("tool_calls"):
        tool_calls_out: list[dict[str, Any]] = []
        for tc in raw["tool_calls"]:
            tc_entry = dict(tc)
            tc_entry["id"] = tc["id"]
            tc_entry["type"] = tc.get("type", "function")
            tc_entry["function"] = {
                "name": tc["function"]["name"],
                "arguments": tc["function"].get("arguments", "{}"),
            }
            tool_calls_out.append(tc_entry)
        cleaned["tool_calls"] = tool_calls_out
    return cleaned


def _format_pydantic_error(exc: PydanticValidationError) -> str:
    parts: list[str] = []
    for err in exc.errors()[:3]:
        loc = ".".join(str(x) for x in err.get("loc", ()))
        msg = err.get("msg", "Invalid value")
        parts.append(f"{loc}: {msg}" if loc else msg)
    return "; ".join(parts)


_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


def _parse_tool_arguments(raw_args: str | None) -> tuple[dict[str, Any] | None, str | None]:
    """Parse tool-call JSON with bounded, non-eval repair for common small-model formatting quirks."""
    if not raw_args or not raw_args.strip():
        return {}, None

    candidate = raw_args.strip()
    attempts = [candidate]

    # Repair 1: Strip markdown code fences
    unfenced = _FENCE_RE.sub("", candidate).strip()
    if unfenced != candidate:
        attempts.append(unfenced)

    # Repair 2: Extract first balanced {...} block if wrapped in prose
    brace_start = unfenced.find("{")
    brace_end = unfenced.rfind("}")
    if brace_start != -1 and brace_end > brace_start:
        sliced = unfenced[brace_start : brace_end + 1]
        attempts.append(sliced)
        # Repair 3: Strip trailing commas before closing } or ]
        no_trailing = _TRAILING_COMMA_RE.sub(r"\1", sliced)
        if no_trailing != sliced:
            attempts.append(no_trailing)
    else:
        no_trailing = _TRAILING_COMMA_RE.sub(r"\1", unfenced)
        if no_trailing != unfenced:
            attempts.append(no_trailing)

    last_err = "Invalid JSON"
    for item in attempts:
        try:
            parsed = json.loads(item)
        except json.JSONDecodeError as exc:
            last_err = exc.msg
            continue
        if isinstance(parsed, dict):
            return parsed, None
        last_err = "Tool arguments must be a JSON object."

    return None, f"Invalid JSON tool arguments: {last_err}"


def _build_turn_messages(
    history: list[dict[str, Any]],
    *,
    lang: str,
    max_tail_messages: int = 12,
    active_state_note: str | None = None,
) -> list[dict[str, Any]]:
    """Build compacted history + 1-line deterministic language & active-state notes."""
    compacted = compact_history(history, max_tail_messages=max_tail_messages)
    sys_msg = dict(compacted[0])
    extra = f"\n\nCurrent turn language: {language_instruction(lang)}"
    if active_state_note:
        extra += f"\nActive session state: {active_state_note}"
    sys_msg["content"] = f"{sys_msg['content']}{extra}"
    return [sys_msg] + compacted[1:]


_CAPABILITY_ONLY_RE = re.compile(
    r"^\s*(?:(?:hi|hello|hey)[,.! ]+)?"
    r"(?:(?:please|briefly|kindly)\s+|in\s+(?:one|two|one\s+or\s+two|1|2|1\s*[-–]\s*2)\s+(?:english\s+)?sentences?,?\s+)*"
    r"(?:introduce\s+(?:yourself|your\s+role)|who\s+are\s+you|what\s+(?:can\s+you\s+(?:do|help\s+me\s+with)|do\s+you\s+do))"
    r"(?:\s+(?:briefly|please))?"
    r"(?:\s+and\s+(?:say|tell\s+me|explain)\s+(?:whether|if)\s+you\s+can\s+(?:buy|purchase)\s+"
    r"(?:an?\s+)?(?:plane\s+|flight\s+|airline\s+)?tickets?(?:\s+(?:yourself|for\s+me))?)?"
    r"[.!?\s]*$", re.I
)


# Introductions may have an explicit word cap. Treat the bounded capability
# question as such, never as a request to buy or search for a ticket.
_CAPABILITY_CAPPED_RE = re.compile(
    r"^\s*(?:give\s+(?:a|an)\s+\d{1,2}[- ]word\s+maximum\s+introduction\s+including\s+"
    r"your\s+(?:travel|flight)\s+role\s+and\s+that\s+you\s+do\s+not\s+directly\s+purchase\s+a\s+ticket"
    r"|introduce\s+yourself\s+in\s+(?:at\s+most|no\s+more\s+than|under)\s+\d{1,2}\s+words?,?\s+"
    r"including\s+what\s+you\s+help\s+with\s+and\s+whether\s+you\s+can\s+(?:buy|purchase|book)\s+(?:a\s+)?ticket)"
    r"[.!?\s]*$",re.I,
)


# A complete explicit IATA + ISO date search can bypass model planning,
# but only if every additional clause is in a supported, bounded grammar.
# Complex, ambiguous, multi-city, booking and mixed requests still use normal routing.
_EXPLICIT_IATA_SEARCH_RE = re.compile(
    r"^\s*(?:please\s+)?(?:search|find|show)\s+(?:me\s+)?flights?\s+from\s+"
    r"([A-Za-z]{3})\s+to\s+([A-Za-z]{3})\s+on\s+(20\d{2}-\d{2}-\d{2})"
    r"(?:\s*,\s*(.+?))?[.!?\s]*$",re.I,
)
_SIMPLE_SEARCH_FILTER_RE = re.compile(
    r"(?:(?:strictly\s+under|under|below|less\s+than|at\s+most|within|up\s+to|no\s+more\s+than)\s+"
    r"\d[\d,]*(?:\.\d+)?\s*(?:rupees|INR|hours?|minutes?|hrs?|mins?)"
    r"|(?:non[- ]?stop|direct)\s+only|(?:at\s+most|max(?:imum)?)\s+(?:one|two|[012])\s+stops?"
    r"|(?:arrive|depart|land)\s+(?:before|after|by|at\s+or\s+before|at\s+or\s+after)\s+"
    r"(?:[01]?\d|2[0-3])(?::[0-5]\d)?\s*(?:am|pm|a\.m\.|p\.m\.)?)",re.I,
)


def _explicit_iata_search(text: str) -> dict[str, str] | None:
    match=_EXPLICIT_IATA_SEARCH_RE.fullmatch(text)
    if not match:
        return None
    origin,destination,day,tail=match.groups()
    if origin.upper()==destination.upper():
        return None
    if tail:
        clauses=re.split(r",\s*|\s+and\s+",tail.strip(" .?!"),flags=re.I)
        if not clauses or not all(_SIMPLE_SEARCH_FILTER_RE.fullmatch(c.strip()) for c in clauses):
            return None
        # Guard parsing is the source of truth. Reject an incomplete clause
        # instead of silently dropping a condition.
        for clause in clauses:
            if not any((extract_budget_preference(clause),extract_duration_preference(clause),
                        extract_stop_preference(clause),extract_flight_time_updates(clause))):
                return None
    return {"origin":origin.upper(),"destination":destination.upper(),"departure_date":day}


_PROMISE_SEARCH_RE = re.compile(
    r"\b(?:let\s+me\s+(?:search|check|look\s+up|find|retrieve|fetch)|i'?ll\s+(?:search|look\s+up|check(?:\s+the\s+available)?|retrieve|fetch)|i\s+will\s+(?:search|look\s+up|check|retrieve)|i'?m\s+(?:now\s+)?searching|searching\s+(?:for|available)\s+flights?)\b",
    re.IGNORECASE,
)
_TRIP_TYPE_CLARIFY_RE = re.compile(
    r"\bone[\s-]?way\b.{0,30}\bround[\s-]?trip\b|\bround[\s-]?trip\b.{0,30}\bone[\s-]?way\b|\bpreferred\s+cabin\s+class\b|\bconfirm\b.{0,40}\bone[\s-]?way\b",
    re.IGNORECASE | re.DOTALL,
)
_MISSING_CORE_FIELD_RE = re.compile(
    r"\b(?:departure|origin|arrival|destination|starting|leaving|return)\s+(?:city|airport|location)\b|\b(?:which|what)\s+(?:city|airport)\s+(?:are\s+you|do\s+you|would\s+you)\b|\b(?:where|from\s+which)\b.{0,20}\b(?:departing|flying|leaving|traveling|starting)\b",
    re.IGNORECASE,
)
_FALSE_REFUSAL_RE = re.compile(
    r"(?:can'?t|cannot|unable\s+to|don'?t\s+have\s+access\s+to)\s+(?:assist|help|search|book|complete|find)\b.{0,80}\b(?:future|date|dates|flight|flights|book|booking|round[\s-]?trip|ticket|tickets)\b",
    re.IGNORECASE | re.DOTALL,
)
_BOOK_TRIP_INTENT_RE = re.compile(
    r"\bbook\s+(?:me\s+)?(?:a\s+)?(?:round[\s-]?trip|one[\s-]?way|flight|flights|ticket|tickets)\b",
    re.IGNORECASE,
)


def _active_state_summary(
    result: FlightSearchResult | None,
    *,
    selected_offer: FlightOffer | None = None,
    has_booking_handoff: bool = False,
) -> tuple[str, str]:
    """Return `(conversation_stage, concise_state_note)` so the LLM never hallucinates flights."""
    if result is None:
        return (
            "new_conversation",
            "stage=new_conversation; NO active flight search and NO flight results exist. "
            "Do NOT say 'these flights' or invent airlines/prices/options. "
            "Answer greetings and general aviation questions naturally.",
        )
    stage = (
        "booking_handoff" if has_booking_handoff
        else ("selected_itinerary" if selected_offer is not None
              else ("active_search_results" if result.offers else "active_search_no_results"))
    )
    req = result.request
    dep = "/".join(result.resolved_origin.codes)
    arr = "/".join(result.resolved_destination.codes)
    pax = req.adults + req.children + req.infants_in_seat
    parts = [
        f"stage={stage}",
        f"route={dep}->{arr}",
        f"date={req.departure_date.isoformat()}",
        f"pax={pax}",
        f"cabin={req.cabin_class.value}",
        f"currency={req.currency}",
        f"matches={len(result.offers)}",
    ]
    if req.return_date:
        parts.append(f"return={req.return_date.isoformat()}")
    if req.max_stops is not None:
        parts.append(f"max_stops={req.max_stops}")
    if req.max_budget is not None:
        parts.append(f"max_budget={req.max_budget} (exclusive={req.max_budget_exclusive})")
    if req.max_duration_minutes is not None:
        parts.append(f"max_duration_minutes={req.max_duration_minutes}")
    if result.cheapest:
        fno = result.cheapest.flight_numbers[0] if result.cheapest.flight_numbers else ""
        parts.append(f"cheapest={result.cheapest.airline} {fno} {result.cheapest.currency} {result.cheapest.price:,.0f}")
    if result.fastest:
        fno = result.fastest.flight_numbers[0] if result.fastest.flight_numbers else ""
        parts.append(f"fastest={result.fastest.airline} {fno} {_fmt_duration(result.fastest.total_duration_minutes)}")
    if selected_offer is not None:
        parts.append(f"selected={selected_offer.airline} {selected_offer.origin_airport}->{selected_offer.destination_airport}")
    return stage, "; ".join(parts) + " (prices are TOTAL fares for all passengers — do NOT multiply)."


class VoiceSession:
    """Isolated per-conversation session connecting Gemini/Ollama tool-calling to GlobalFlightSearchEngine."""

    def __init__(
        self,
        caller_phone: str = "",
        *,
        session_id: str | None = None,
        engine: GlobalFlightSearchEngine | None = None,
        handoff_store: BookingHandoffStore | None = None,
        router: LLMRouter | None = None,
        public_base_url: str = DEFAULT_PUBLIC_BASE_URL,
        mode: str | None = None,
        response_format: str | None = None,
        max_history_messages: int = 12,
        enable_fast_path: bool = True,
        enable_deterministic_replies: bool = True,
        on_search_result: Callable[[FlightSearchResult, str], Any] | None = None,
    ) -> None:
        today = datetime.now().strftime("%Y-%m-%d")
        self.caller_phone = caller_phone
        self.session_id = (session_id or f"sess_{uuid.uuid4().hex[:12]}").strip()
        self.mode = (mode or get_flight_search_mode()).strip().lower()
        if self.mode not in ("live", "mock"):
            self.mode = "live"

        self.response_format = (response_format or get_response_format()).strip().lower()
        if self.response_format not in ("chat", "voice"):
            self.response_format = "chat"

        self.engine = engine or GlobalFlightSearchEngine()
        self.handoff_store = handoff_store or BookingHandoffStore()
        self.router = router or LLMRouter()
        self.public_base_url = public_base_url.rstrip("/")
        self.max_history_messages = max(4, int(max_history_messages))
        self.enable_fast_path = enable_fast_path
        self.enable_deterministic_replies = enable_deterministic_replies
        self._on_search_result = on_search_result
        self.last_search_results: list[dict[str, Any]] = []
        self.last_turn_metrics: dict[str, Any] = {}
        self.reasoning_state = ReasoningState()
        from app.knowledge import LocalKnowledgeBase
        from app.context_manager import DynamicContextBuilder
        from app.memory import StructuredTripMemory
        from app.recovery import RecoveryManager
        self.knowledge_base = LocalKnowledgeBase()
        self.context_builder = DynamicContextBuilder()
        self.trip_memory = StructuredTripMemory()
        self.recovery_manager = RecoveryManager(max_attempts=1)
        from app.domain_policy import DomainPolicyEngine
        self.domain_policy = DomainPolicyEngine()
        self._verified_urls: set[str] = set()
        self.last_arch_telemetry: dict[str, Any] = {}

        mode_label = (
            "LIVE Google Flights via SerpApi"
            if self.mode == "live"
            else "MOCK TESTING ONLY (local SQLite — state clearly that results are simulated)"
        )
        style_rule = (
            "Voice mode: write 1-3 short plain spoken sentences. NO Markdown, NO asterisks, NO bullet lists, NO backticks."
            if self.response_format == "voice"
            else "Chat mode: keep answers concise, scannable, and direct."
        )
        domain_guidance = str(self.domain_policy.policy.get("compact_system_guidance") or "").strip()
        base_sys = SYSTEM_PROMPT.format(
            today=today, mode_label=mode_label, style_rule=style_rule
        )
        if domain_guidance:
            base_sys = f"{base_sys}\n- {domain_guidance}"
        self.messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": base_sys,
            }
        ]

    @property
    def active_tools(self) -> list[dict[str, Any]]:
        return LIVE_TOOLS if self.mode == "live" else MOCK_TOOLS

    def _finalize_reply(self, text: str) -> str:
        from app.domain_policy import ground_booking_urls
        reply = (text or "").strip()
        reply, stripped = ground_booking_urls(reply, self._verified_urls)
        if stripped and self.last_arch_telemetry is not None:
            self.last_arch_telemetry["stripped_unverified_urls"] = stripped
        if self.response_format == "voice":
            return format_for_voice(reply)
        return reply

    def _serialize_booking_result(
        self,
        booking: BookingOptionsResult,
        *,
        route_label: str,
        limit: int = 5,
    ) -> dict[str, Any]:
        partner_entries: list[dict[str, Any]] = []
        for opt in booking.booking_options[:limit]:
            entry: dict[str, Any] = {
                "book_with": opt.book_with,
                "is_airline": opt.is_airline,
                "separate_tickets": opt.separate_tickets,
                "price": opt.price,
                "currency": opt.currency,
                "baggage_prices": opt.baggage_prices,
                "extensions": opt.extensions,
                "link_kind": "unavailable",
                "url": None,
                "request_method": None,
                "requires_post_form": False,
                "expires_in_seconds": None,
            }
            if opt.booking_request is not None:
                entry["request_method"] = opt.booking_request.method
                if opt.booking_request.method == "GET":
                    entry["link_kind"] = "direct_get_url"
                    entry["url"] = opt.booking_request.url
                    self._verified_urls.add(opt.booking_request.url)
                else:
                    rec = self.handoff_store.create(
                        owner_session_id=self.session_id,
                        option=opt,
                        request_spec=opt.booking_request,
                        route_label=route_label,
                        fallback_search_url=booking.fallback_search_url,
                    )
                    handoff_url = f"{self.public_base_url}/book/{rec.handoff_id}"
                    entry["link_kind"] = "secure_handoff_interstitial"
                    entry["url"] = handoff_url
                    self._verified_urls.add(handoff_url)
                    entry["requires_post_form"] = True
                    entry["expires_in_seconds"] = self.handoff_store.ttl_seconds
                    entry["post_form_ready"] = bool(rec.exact_form_fields)
            elif opt.leg_booking_requests:
                leg_links: dict[str, Any] = {}
                for leg_name, spec in opt.leg_booking_requests.items():
                    if spec.method == "GET":
                        leg_links[leg_name] = {
                            "link_kind": "direct_get_url",
                            "url": spec.url,
                            "request_method": "GET",
                        }
                        self._verified_urls.add(spec.url)
                    else:
                        rec = self.handoff_store.create(
                            owner_session_id=self.session_id,
                            option=opt,
                            request_spec=spec,
                            route_label=f"{route_label} ({leg_name})",
                            fallback_search_url=booking.fallback_search_url,
                        )
                        leg_handoff_url = f"{self.public_base_url}/book/{rec.handoff_id}"
                        leg_links[leg_name] = {
                            "link_kind": "secure_handoff_interstitial",
                            "url": leg_handoff_url,
                            "request_method": "POST",
                            "expires_in_seconds": self.handoff_store.ttl_seconds,
                            "post_form_ready": bool(rec.exact_form_fields),
                        }
                        self._verified_urls.add(leg_handoff_url)
                entry["link_kind"] = "separate_ticket_links"
                entry["leg_links"] = leg_links

            partner_entries.append(entry)

        fare_change_summary: str | None = None
        if booking.price_changed and booking.original_price is not None and booking.latest_price is not None:
            direction = "decreased" if (booking.price_difference or 0) < 0 else "increased"
            fare_change_summary = (
                f"Fare {direction} by {booking.currency} {abs(booking.price_difference or 0):,.2f} "
                f"(from {booking.currency} {booking.original_price:,.2f} to "
                f"{booking.currency} {booking.latest_price:,.2f})."
            )

        if booking.fallback_search_url:
            self._verified_urls.add(booking.fallback_search_url)

        # Also compact booking partner payloads slightly for 4096-ctx local models
        return {
            "status": "ok" if booking.direct_booking_available else "no_direct_link",
            "mode": "live",
            "offer_id": booking.offer_id,
            "itinerary_verified": booking.itinerary_verified,
            "direct_booking_available": booking.direct_booking_available,
            "original_price": booking.original_price,
            "latest_price": booking.latest_price,
            "price_basis": booking.price_basis.value,
            "passenger_count": booking.passenger_count,
            "price_changed": booking.price_changed,
            "price_difference": booking.price_difference,
            "fare_change_summary": fare_change_summary,
            "currency": booking.currency,
            "verified_partner_options": [
                {k: v for k, v in pe.items() if v not in (None, [], False) or k in ("book_with", "is_airline", "price", "url", "link_kind")}
                for pe in partner_entries
            ],
            "fallback_search_url": booking.fallback_search_url,
            "fallback_notice": (
                "Google Flights search URL is a fallback only, NOT a direct airline booking link."
                if booking.fallback_search_url
                else None
            ),
            "unavailable_reason": booking.unavailable_reason,
            "cache_hit": booking.cache_hit,
        }

    def _handle_engine_exception(self, exc: BaseException) -> dict[str, Any]:
        if isinstance(exc, AmbiguousLocationError):
            return {
                "status": "needs_clarification",
                "error_code": exc.code,
                "query": exc.query,
                "clarification_question": exc.clarification_question,
                "candidates": exc.candidates,
            }
        if isinstance(exc, AirportResolutionError):
            return {
                "status": "invalid_request",
                "error_code": exc.code,
                "message": exc.message,
                "suggestions": exc.details.get("suggestions", []),
            }
        if isinstance(exc, ValidationError):
            return {
                "status": "invalid_request",
                "error_code": exc.code,
                "message": exc.message,
                "missing_fields": exc.details.get("missing_fields", []),
            }
        if isinstance(exc, PydanticValidationError):
            return {
                "status": "invalid_request",
                "error_code": "validation_error",
                "message": _format_pydantic_error(exc),
            }
        if isinstance(exc, FlightEngineError):
            return {
                "status": "provider_error",
                "error_code": exc.code,
                "message": exc.message,
            }
        secrets_to_hide = (os.getenv("SERPAPI_API_KEY", ""), os.getenv("LLM_API_KEY", ""))
        return {
            "status": "error",
            "error_code": "unexpected_error",
            "message": redact_secrets(str(exc), secrets_to_hide),
        }

    def _execute_mock_tool(
        self, name: str, arguments: dict[str, Any], *, user_text: str | None = None
    ) -> dict[str, Any]:
        if name == "search_mock_flights":
            res = search_flights(
                origin=arguments["origin"],
                dest=arguments["dest"],
                date=arguments["date"],
                time_window=arguments.get("time_window"),
                nonstop_only=bool(arguments.get("nonstop_only", False)),
                origin_airport=arguments.get("origin_airport"),
                sort_by=arguments.get("sort_by", "price"),
            )
            res["mode"] = "mock_testing_only"
            self.last_search_results = res.get("flights", [])
            return res
        if name == "book_mock_flight":
            phone = (arguments.get("phone") or self.caller_phone).strip()
            res = book_flight(
                flight_id=arguments["flight_id"],
                passenger_name=arguments["passenger_name"],
                passengers=int(arguments["passengers"]),
                phone=phone,
            )
            res["mode"] = "mock_testing_only"
            if (
                res.get("success")
                and phone
                and phone == (self.caller_phone or "").strip()
                and re.fullmatch(
                    r"(?:yes[, ]+)?(?:please\s+)?(?:text me|send me)\s+"
                    r"(?:the\s+|my\s+)?booking confirmation(?:\s+by\s+sms)?[.!]?",
                    (user_text or "").strip(),
                    re.IGNORECASE,
                )
            ):
                res["sms"] = send_booking_sms(phone, res)
            return res
        if name == "send_options_sms":
            phone = (arguments.get("phone") or self.caller_phone).strip()
            if not phone:
                return {"sent": False, "error": "No phone number provided."}
            selected = self.last_search_results
            wanted_ids = arguments.get("flight_ids")
            if wanted_ids:
                wanted = {fid.strip().upper() for fid in wanted_ids}
                selected = [
                    f for f in self.last_search_results if str(f.get("flight_id", "")).upper() in wanted
                ]
            return send_options_sms(phone, selected)
        if name == "get_live_flight_status":
            return get_live_flight_status(flight_number=arguments["flight_number"])
        return {"status": "error", "message": f"Unknown tool in mock mode: {name}"}

    def _apply_search_guards(
        self,
        raw_args: dict[str, Any],
        *,
        user_text: str | None,
        lang: str,
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """Deterministically coerce args and block assumed/missing departure dates BEFORE API calls."""
        args = coerce_search_args(raw_args)
        user_sess = self.engine.sessions.get_or_create(self.session_id)
        existing_date = user_sess.partial_criteria.get("departure_date")

        if user_text is not None:
            has_cue = has_explicit_date_cue(user_text)
            if not has_cue:
                if existing_date is None:
                    # NEVER allow the model to fabricate/default a missing departure date!
                    return None, {
                        "status": "needs_date",
                        "error_code": "missing_departure_date",
                        "message": format_missing_date_prompt(lang),
                    }
                # Preserve existing saved date; drop any hallucinated date overwrite.
                args.pop("departure_date", None)
            else:
                rel = resolve_explicit_relative_date(user_text)
                if rel and "departure_date" not in args:
                    args["departure_date"] = rel

        # If caller explicitly passed `departure_date` as empty string, treat as missing.
        if "departure_date" in args and not str(args["departure_date"]).strip():
            args.pop("departure_date", None)
            if existing_date is None:
                return None, {
                    "status": "needs_date",
                    "error_code": "missing_departure_date",
                    "message": format_missing_date_prompt(lang),
                }

        # Prevent 4B model from mangling city names into wrong 3-letter codes (e.g. Mumbai->MUM, Reykjavik->REY).
        if user_text is not None:
            for field_name in ("origin", "destination"):
                raw_loc = args.get(field_name)
                if isinstance(raw_loc, str):
                    recovered = recover_user_city_from_text(
                        user_text, raw_loc, self.engine.airports, role=field_name
                    )
                    if recovered:
                        args[field_name] = recovered
            # Enforce strict budget preservation: never let the model silently clear, raise, lower, or invent max_budget.
            args.pop("max_budget_exclusive", None)
            args.pop("max_duration_minutes", None)
            if args.get("clear_fields"):
                args["clear_fields"] = [f for f in args["clear_fields"] if f not in ("max_budget_exclusive", "max_duration_minutes")]
            budget_pref = extract_budget_preference(user_text)
            explicit_currency = extract_explicit_currency(user_text)
            if budget_pref is not None:
                b_action, b_val = budget_pref
                if b_action == "set" and b_val is not None:
                    args["max_budget"] = b_val
                    args["max_budget_exclusive"] = bool(extract_budget_exclusive(user_text))
                    if explicit_currency:
                        args["currency"] = explicit_currency
                    if args.get("clear_fields"):
                        args["clear_fields"] = [f for f in args["clear_fields"] if f != "max_budget"]
                elif b_action == "clear":
                    args.pop("max_budget", None)
                    cleared = list(args.get("clear_fields") or [])
                    if "max_budget" not in cleared:
                        cleared.append("max_budget")
                    args["clear_fields"] = cleared
            else:
                args.pop("max_budget", None)
                if args.get("clear_fields"):
                    args["clear_fields"] = [f for f in args["clear_fields"] if f != "max_budget"]
                if explicit_currency and "currency" not in args:
                    args["currency"] = explicit_currency
            duration_pref = extract_duration_preference(user_text)
            if duration_pref is not None:
                action, minutes = duration_pref
                if action == "set":
                    args["max_duration_minutes"] = minutes
                elif action == "clear":
                    args["clear_fields"] = [*(args.get("clear_fields") or []), "max_duration_minutes"]
            explicit_times = extract_flight_time_updates(user_text)
            args.update(explicit_times)
            if explicit_times and args.get("clear_fields"):
                args["clear_fields"] = [f for f in args["clear_fields"] if f not in explicit_times]
            if "adults" not in args:
                exp_adults = extract_explicit_adults(user_text)
                if exp_adults is not None:
                    args["adults"] = exp_adults
            else:
                exp_adults = extract_explicit_adults(user_text)
                if exp_adults is not None and exp_adults > 9:
                    args["adults"] = exp_adults
            if isinstance(args.get("adults"), int) and args["adults"] > 9:
                return None, {
                    "status": "invalid_request",
                    "error_code": "too_many_passengers",
                    "message": (
                        f"Google Flights supports a maximum of 9 seated passengers per search (you asked for {args['adults']}). "
                        "Please split the group into searches of 9 or fewer passengers."
                    ),
                }
            # Enforce exact stop-preference semantics (never let 'connecting ok' turn into max_stops=1).
            stop_pref = extract_stop_preference(user_text)
            if stop_pref is not None:
                action, val = stop_pref
                if action == "clear":
                    args.pop("max_stops", None)
                    cleared = list(args.get("clear_fields") or [])
                    if "max_stops" not in cleared:
                        cleared.append("max_stops")
                    args["clear_fields"] = cleared
                elif action == "set":
                    args["max_stops"] = val
                    if args.get("clear_fields"):
                        args["clear_fields"] = [f for f in args["clear_fields"] if f != "max_stops"]

        return args, None

    def _deterministic_render_for_tool(
        self,
        fn_name: str,
        result_payload: dict[str, Any],
        *,
        lang: str,
    ) -> str | None:
        if not self.enable_deterministic_replies or self.mode != "live":
            return None
        voice = self.response_format == "voice"
        status = result_payload.get("status")
        if fn_name in ("search_live_flights", "select_return_flights"):
            if status == "needs_date":
                return result_payload.get("message") or format_missing_date_prompt(lang)
            if status == "needs_clarification":
                return result_payload.get("clarification_question")
            if status in ("ok", "no_matches"):
                sr = self.engine.sessions.get_or_create(self.session_id).last_search_result
                if sr is not None:
                    rendered = format_deterministic_search_reply(sr, lang=lang, voice=voice)
                    return self._finalize_reply(rendered) if voice else rendered
        if fn_name == "get_booking_options":
            if status in ("ok", "no_direct_link", "provider_error", "invalid_request", "error"):
                user_sess = self.engine.sessions.get_or_create(self.session_id)
                offer = user_sess.selected_offer
                label = (
                    f"{offer.airline} ({offer.flight_numbers[0]})"
                    if (offer and offer.flight_numbers)
                    else (offer.airline if offer else "selected flight")
                )
                rendered_bk = format_deterministic_booking_reply(
                    result_payload, offer_label=label, lang=lang, voice=voice
                )
                return self._finalize_reply(rendered_bk) if voice else rendered_bk
        return None

    def execute_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        user_text: str | None = None,
    ) -> dict[str, Any]:
        if self.mode == "mock":
            return self._execute_mock_tool(name, arguments, user_text=user_text)
        if not is_allowed_live_tool(name):
            return {"status": "error", "error_code": "disallowed_tool", "message": f"Unknown tool: {name}"}
        lang = "en"
        try:
            if name == "search_live_flights":
                guarded, err_payload = self._apply_search_guards(arguments, user_text=user_text, lang=lang)
                if err_payload is not None:
                    return err_payload
                updates = {k: v for k, v in (guarded or {}).items() if v is not None}
                if "sort_by" in updates:
                    updates["sort_by"] = SortBy(updates["sort_by"])
                result = self.engine.search_in_session(self.session_id, **updates)
                self._sync_memory_from_search(result)
                if self._on_search_result is not None:
                    try:
                        self._on_search_result(result, "voice")
                    except Exception:
                        pass
                payload, full_offers = _serialize_search_result(result)
                self.last_search_results = full_offers
                return payload
            if name == "select_return_flights":
                user_sess = self.engine.sessions.get_or_create(self.session_id)
                outbound = user_sess.select_offer(_parse_selection(arguments.get("selection")))
                if not user_sess.current_request:
                    raise ValidationError("No active flight search found in this session.")
                if (
                    user_sess.current_request.trip_type.value == "one_way"
                    or not user_sess.current_request.return_date
                ):
                    user_sess.selected_offer = outbound
                    price_str = (
                        f"{outbound.currency} {outbound.price:,.0f}"
                        if outbound.price is not None
                        else "price unavailable"
                    )
                    fn_str = ", ".join(outbound.flight_numbers) or outbound.airline
                    return {
                        "status": "ok",
                        "selected_one_way": True,
                        "flight_id": fn_str,
                        "airline": outbound.airline,
                        "origin_airport": outbound.origin_airport,
                        "destination_airport": outbound.destination_airport,
                        "price": outbound.price,
                        "currency": outbound.currency,
                        "message": (
                            f"Selected one-way flight {outbound.airline} ({fn_str}) "
                            f"from {outbound.origin_airport} to {outbound.destination_airport} "
                            f"for {price_str}. Would you like me to fetch the verified booking options?"
                        ),
                    }
                ret_result = self.engine.select_outbound_and_search_return(
                    user_sess.current_request, outbound
                )
                self._sync_memory_from_search(ret_result)
                user_sess.selected_outbound = outbound
                user_sess.last_search_result = ret_result
                user_sess.selected_offer = None
                user_sess.last_booking_options = None
                if self._on_search_result is not None:
                    try:
                        self._on_search_result(ret_result, "voice")
                    except Exception:
                        pass
                payload, full_offers = _serialize_search_result(ret_result)
                self.last_search_results = full_offers
                return payload
            if name == "get_booking_options":
                user_sess = self.engine.sessions.get_or_create(self.session_id)
                bk = self.engine.get_session_booking_options(
                    self.session_id, _parse_selection(arguments.get("selection"))
                )
                offer = user_sess.selected_offer
                self._sync_memory_from_booking(bk, offer=offer, current_request=user_sess.current_request)
                route_label = (
                    f"{offer.origin_airport} -> {offer.destination_airport}"
                    if offer
                    else "Selected Flight"
                )
                return self._serialize_booking_result(bk, route_label=route_label)
            if name == "reset_flight_search":
                self._clear_flight_state()
                return {"status": "ok", "message": "Flight search session cleared."}
            if name == "get_live_flight_status":
                fn_raw = str(arguments.get("flight_number") or "").strip().upper()
                if re.fullmatch(r"[A-Z]{3}", fn_raw):
                    return {
                        "status": "clarification_needed",
                        "message": (
                            f"It looks like {fn_raw} is an airport code, not a flight number. "
                            f"Where would you like to fly from {fn_raw}, and on what date?"
                        ),
                    }
                return get_live_flight_status(flight_number=arguments["flight_number"])
            return {"status": "error", "message": f"Unknown tool: {name}"}
        except (FlightEngineError, PydanticValidationError, ValueError) as exc:
            return self._handle_engine_exception(exc)
        except Exception as exc:
            return self._handle_engine_exception(exc)

    async def aexecute_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        user_text: str | None = None,
    ) -> dict[str, Any]:
        if self.mode == "mock":
            return self._execute_mock_tool(name, arguments, user_text=user_text)
        if not is_allowed_live_tool(name):
            return {"status": "error", "error_code": "disallowed_tool", "message": f"Unknown tool: {name}"}
        lang = "en"
        try:
            if name == "search_live_flights":
                guarded, err_payload = self._apply_search_guards(arguments, user_text=user_text, lang=lang)
                if err_payload is not None:
                    return err_payload
                updates = {k: v for k, v in (guarded or {}).items() if v is not None}
                if "sort_by" in updates:
                    updates["sort_by"] = SortBy(updates["sort_by"])
                result = await self.engine.asearch_in_session(self.session_id, **updates)
                self._sync_memory_from_search(result)
                if self._on_search_result is not None:
                    try:
                        self._on_search_result(result, "voice")
                    except Exception:
                        pass
                payload, full_offers = _serialize_search_result(result)
                self.last_search_results = full_offers
                return payload
            if name == "select_return_flights":
                user_sess = self.engine.sessions.get_or_create(self.session_id)
                outbound = user_sess.select_offer(_parse_selection(arguments.get("selection")))
                if not user_sess.current_request:
                    raise ValidationError("No active flight search found in this session.")
                if (
                    user_sess.current_request.trip_type.value == "one_way"
                    or not user_sess.current_request.return_date
                ):
                    user_sess.selected_offer = outbound
                    price_str = (
                        f"{outbound.currency} {outbound.price:,.0f}"
                        if outbound.price is not None
                        else "price unavailable"
                    )
                    fn_str = ", ".join(outbound.flight_numbers) or outbound.airline
                    return {
                        "status": "ok",
                        "selected_one_way": True,
                        "flight_id": fn_str,
                        "airline": outbound.airline,
                        "origin_airport": outbound.origin_airport,
                        "destination_airport": outbound.destination_airport,
                        "price": outbound.price,
                        "currency": outbound.currency,
                        "message": (
                            f"Selected one-way flight {outbound.airline} ({fn_str}) "
                            f"from {outbound.origin_airport} to {outbound.destination_airport} "
                            f"for {price_str}. Would you like me to fetch the verified booking options?"
                        ),
                    }
                ret_result = await self.engine.aselect_outbound_and_search_return(
                    user_sess.current_request, outbound
                )
                self._sync_memory_from_search(ret_result)
                user_sess.selected_outbound = outbound
                user_sess.last_search_result = ret_result
                user_sess.selected_offer = None
                user_sess.last_booking_options = None
                if self._on_search_result is not None:
                    try:
                        self._on_search_result(ret_result, "voice")
                    except Exception:
                        pass
                payload, full_offers = _serialize_search_result(ret_result)
                self.last_search_results = full_offers
                return payload
            if name == "get_booking_options":
                user_sess = self.engine.sessions.get_or_create(self.session_id)
                bk = await self.engine.aget_session_booking_options(
                    self.session_id, _parse_selection(arguments.get("selection"))
                )
                offer = user_sess.selected_offer
                self._sync_memory_from_booking(bk, offer=offer, current_request=user_sess.current_request)
                route_label = (
                    f"{offer.origin_airport} -> {offer.destination_airport}"
                    if offer
                    else "Selected Flight"
                )
                return self._serialize_booking_result(bk, route_label=route_label)
            if name == "reset_flight_search":
                self._clear_flight_state()
                return {"status": "ok", "message": "Flight search session cleared."}
            if name == "get_live_flight_status":
                fn_raw = str(arguments.get("flight_number") or "").strip().upper()
                if re.fullmatch(r"[A-Z]{3}", fn_raw):
                    return {
                        "status": "clarification_needed",
                        "message": (
                            f"It looks like {fn_raw} is an airport code, not a flight number. "
                            f"Where would you like to fly from {fn_raw}, and on what date?"
                        ),
                    }
                return await asyncio.to_thread(get_live_flight_status, flight_number=arguments["flight_number"])
            return {"status": "error", "message": f"Unknown tool: {name}"}
        except (FlightEngineError, PydanticValidationError, ValueError) as exc:
            return self._handle_engine_exception(exc)
        except Exception as exc:
            return self._handle_engine_exception(exc)

    def _resolve_deterministic_intent(
        self, user_text: str, lang: str
    ) -> tuple[str, dict[str, Any]] | None:
        """Identify unambiguous booking, origin-change, or stop-preference updates on an active session."""
        if not self.enable_fast_path or self.mode != "live" or is_self_contained_reasoning(user_text):
            return None
        user_sess = self.engine.sessions.get_or_create(self.session_id)
        sr = user_sess.last_search_result
        if sr is None and not user_sess.partial_criteria:
            initial = _explicit_iata_search(user_text)
            if initial is not None:
                return ("search_live_flights", initial)
        if sr is None or not sr.offers:
            return None

        # A. Deterministic booking-intent routing (prevents wrong search_live_flights calls).
        selection = extract_booking_selection(user_text, sr, user_sess.selected_offer)
        if selection is not None:
            return ("get_booking_options", {"selection": selection})

        # B0. Deterministic one-way switch when user flips an active round-trip to one-way.
        if re.search(r"\b(?:make\s+it|switch\s+to|change\s+to|just)\s+(?:a\s+)?one[\s-]?way\b", user_text, re.IGNORECASE):
            return ("search_live_flights", {"trip_type": "one_way", "clear_fields": ["return_date"]})

        # B. Deterministic compound preference update (atomic multi-field change:
        #    e.g. "2 adults ke liye under 16000 kar do", "change origin to Mumbai",
        #    "business class nonstop morning in USD", "connecting flights are fine").
        compound = extract_compound_updates(user_text)
        if compound:
            return ("search_live_flights", compound)

        # C. Deterministic stop-preference update when utterance does not introduce a new route/date.
        if not has_explicit_date_cue(user_text) and len((user_text or "").strip()) <= 90:
            stop_pref = extract_stop_preference(user_text)
            if stop_pref is not None:
                action, val = stop_pref
                if action == "clear":
                    return ("search_live_flights", {"clear_fields": ["max_stops"]})
                return ("search_live_flights", {"max_stops": val})
        return None

    def _finish_deterministic_route(
        self,
        fn_name: str,
        result_payload: dict[str, Any],
        *,
        user_text: str,
        lang: str,
        t0: float,
    ) -> str:
        reply = self._deterministic_render_for_tool(fn_name, result_payload, lang=lang)
        if reply is None:
            reply = result_payload.get("message") or result_payload.get("clarification_question") or "Request could not be completed."
            reply = self._finalize_reply(reply)
        self.messages.append({"role": "user", "content": user_text})
        self.messages.append({"role": "assistant", "content": reply})
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.last_turn_metrics = {
            "provider": "deterministic_route",
            "model": None,
            "fallback_used": False,
            "fast_path": True,
            "deterministic_render": True,
            "language": lang,
            "tool_calls": 1,
            "ttft_ms": ms,
            "total_ms": ms,
        }
        return reply

    def _sync_memory_from_search(self, result: FlightSearchResult) -> None:
        """Atomically sync validated FlightSearchRequest fields into StructuredTripMemory."""
        req = result.request
        if req is None:
            return
        cabin = req.cabin_class.value.replace("_", " ") if req.cabin_class else None
        updates: dict[str, Any] = {
            "origin": req.origin,
            "destination": req.destination,
            "departure_date": req.departure_date.isoformat() if req.departure_date else None,
            "return_date": req.return_date.isoformat() if req.return_date else None,
            "adults": req.adults,
            "cabin_class": cabin,
            "max_stops": req.max_stops,
            "max_budget": req.max_budget,
            "currency": req.currency,
        }
        res = self.trip_memory.apply_structured_update(updates, confirmed=True)
        if res.rejected_reason and self.last_arch_telemetry is not None:
            self.last_arch_telemetry["memory_sync_rejected"] = res.rejected_reason

    def _sync_memory_from_booking(
        self,
        booking: BookingOptionsResult,
        *,
        offer: FlightOffer | None,
        current_request: Any | None,
    ) -> None:
        """Sync validated route/currency context after get_booking_options without inventing fields."""
        updates: dict[str, Any] = {}
        if current_request is not None:
            updates["origin"] = current_request.origin
            updates["destination"] = current_request.destination
            updates["departure_date"] = current_request.departure_date.isoformat() if current_request.departure_date else None
            updates["return_date"] = current_request.return_date.isoformat() if current_request.return_date else None
            updates["adults"] = current_request.adults
            if current_request.cabin_class:
                updates["cabin_class"] = current_request.cabin_class.value.replace("_", " ")
            updates["currency"] = booking.currency or current_request.currency
        elif offer is not None:
            if offer.origin_airport:
                updates["origin"] = offer.origin_airport
            if offer.destination_airport:
                updates["destination"] = offer.destination_airport
            if booking.currency:
                updates["currency"] = booking.currency
        if updates:
            self.trip_memory.apply_structured_update(updates, confirmed=True)

    def _record_recovery(self, kind: Any, action: str, attempt: int) -> None:
        if self.last_arch_telemetry is None:
            return
        self.last_arch_telemetry["recovery_used"] = True
        self.last_arch_telemetry["recovery_kind"] = getattr(kind, "value", str(kind))
        self.last_arch_telemetry["recovery_action"] = action
        self.last_arch_telemetry["recovery_attempt"] = attempt

    def _recover_invalid_tool_args(self, parse_err: str) -> dict[str, Any]:
        from app.recovery import RecoveryKind
        decision = self.recovery_manager.decide(RecoveryKind.INVALID_TOOL_REQUEST, attempt=0)
        self._record_recovery(decision.kind, decision.action, decision.attempt)
        return {
            "status": "invalid_tool_arguments",
            "message": parse_err,
            "recovery_action": decision.action,
            "user_message": decision.user_message,
        }

    def _recover_model_output(
        self,
        *,
        attempt: int,
        draft_text: str = "",
        valid_choice_labels: tuple[str, ...] = (),
    ) -> str:
        from app.recovery import RecoveryKind
        decision = self.recovery_manager.decide(
            RecoveryKind.INVALID_MODEL_OUTPUT,
            attempt=attempt,
            draft_text=draft_text,
            valid_choice_labels=valid_choice_labels,
        )
        self._record_recovery(decision.kind, decision.action, decision.attempt)
        if decision.action == "salvage_draft" and decision.salvaged_value:
            return decision.salvaged_value
        return decision.user_message

    def _clear_flight_state(self) -> None:
        """Reset session search state and fence prior offer history so no stale fares leak."""
        self.engine.sessions.get_or_create(self.session_id).reset()
        self.trip_memory.reset()
        self.last_search_results = []
        self._verified_urls.clear()
        if self.messages and self.messages[0].get("role") == "system":
            self.messages = [
                self.messages[0],
                {
                    "role": "system",
                    "content": (
                        "Previous flight search was reset or canceled by the user. "
                        "Do NOT reference, repeat, or quote any earlier flight offers, airlines, "
                        "routes, or prices. Ask the user for a new route and date if they ask about flights."
                    ),
                },
            ]
        else:
            self.messages = []

    def _try_fast_path(self, user_text: str, lang: str) -> str | None:
        if not self.enable_fast_path or self.mode != "live" or is_self_contained_reasoning(user_text):
            return None
        user_sess = self.engine.sessions.get_or_create(self.session_id)
        # Prevent hallucinated fake PNRs on explicit live SMS-consent confirmations
        low = (user_text or "").strip().lower()
        if user_sess.last_search_result and re.search(r"\b(?:yes|yeah|yep|sure|ok(?:ay)?|please)\b.{0,28}\b(?:sms|text)\b|\b(?:send|text)\b.{0,24}\b(?:details|link)\b.{0,12}\b(?:sms|text)\b", low):
            top = user_sess.selected_offer or (user_sess.last_search_result.offers[0] if user_sess.last_search_result.offers else None)
            if top is not None:
                fno = f" ({top.flight_numbers[0]})" if top.flight_numbers else ""
                dep = top.origin_airport or ""
                arr = top.destination_airport or ""
                return (
                    f"Thanks for confirming. I haven't sent an SMS yet because no recipient phone number is linked to this chat. "
                    f"You can review the {top.airline}{fno} {dep} to {arr} option and trigger SMS from the dashboard once booking options are loaded. "
                    "No ticket has been purchased or PNR issued."
                )
        if re.search(r"\b(?:no|nope|don'?t|do\s+not|skip)\b.{0,24}\b(?:sms|text)\b", low):
            return "No problem, I won't send any SMS. Let me know if you'd like to compare another flight."
        return try_fast_followup_reply(
            user_text,
            user_sess.last_search_result,
            lang=lang,
            voice=(self.response_format == "voice"),
        )

    def _try_reasoning_fast_path(self, user_text: str, t0: float) -> str | None:
        if not self.enable_fast_path:
            return None
        capped_capability = bool(_CAPABILITY_CAPPED_RE.fullmatch(user_text))
        capability = bool(_CAPABILITY_ONLY_RE.fullmatch(user_text)) or capped_capability
        if capped_capability:
            short = ("I'm a flight search assistant. I compare flights; I can't purchase tickets."
                     if self.mode == "live" else
                     "I compare simulated flights; I cannot purchase tickets.")
            limit = requested_word_limit(user_text)
            reply = short if limit is None or spoken_word_count(short) <= limit else "I compare flights, not purchase tickets."
            if limit is not None and spoken_word_count(reply) > limit:
                reply = "I can't purchase tickets."
        elif capability:
            reply = ("I'm your English-speaking flight search assistant. I can compare matching flights and provide verified booking links where available; I can't purchase tickets or issue PNRs."
                     if self.mode == "live" else
                     "I'm your English-speaking flight search assistant in simulated testing mode. I can compare mock flights, but I cannot purchase tickets or issue PNRs.")
        else:
            reply = try_reasoning_reply(user_text, self.reasoning_state)
            if reply is None and not is_self_contained_reasoning(user_text):
                sr = self.engine.sessions.get_or_create(self.session_id).last_search_result
                last_asst = next((m.get("content", "") for m in reversed(self.messages) if m.get("role") == "assistant"), "")
                dom = self.domain_policy.classify(
                    user_text,
                    has_active_trip=bool(self.reasoning_state.deadline or self.trip_memory.origin or self.trip_memory.destination),
                    has_pending_clarification=bool(detect_pending_clarification(last_asst)),
                    has_active_results=bool(sr and sr.offers),
                )
                if dom == "OUT_OF_SCOPE":
                    reply = self.domain_policy.redirect_message()
                elif dom == "HUMAN_SUPPORT_REQUEST":
                    reply = self.domain_policy.human_support_message()
        if reply is None:
            return None
        self.messages.extend([{"role": "user", "content": user_text},
                              {"role": "assistant", "content": reply}])
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.last_turn_metrics = {"provider": "deterministic_capability" if capability else "deterministic_reasoning", "model": None,
                                  "intent": "GENERAL_CONVERSATION" if capability else "REASONING_QUERY", "language": "en",
                                  "fast_path": True, "fallback_used": False,
                                  "tool_calls": 0, "ttft_ms": ms, "total_ms": ms}
        return reply

    def _try_cancel_fast_path(self, user_text: str) -> str | None:
        sr = self.engine.sessions.get_or_create(self.session_id).last_search_result
        intent = classify_turn_intent(user_text, has_active_results=bool(sr and sr.offers))
        if intent == "CANCEL":
            self._clear_flight_state()
            self.reasoning_state.reset()
            self.trip_memory.reset()
            return "Your flight search has been canceled and cleared. Let me know whenever you'd like to search again!"
        return None

    def chat(self, user_text: str, client: OpenAI | None = None, max_tool_rounds: int = 5) -> str:
        """Process one user turn synchronously with fast-path, language control, and provider routing."""
        t0 = time.perf_counter()
        # English-only scope: politely redirect unsupported languages with 0 LLM/tool calls.
        if is_unsupported_language(user_text):
            msg = "Sorry, I currently assist in English only. Please continue in English and tell me your route and travel date."
            ms = round((time.perf_counter() - t0) * 1000, 2)
            self.last_turn_metrics = {"provider": "deterministic_route", "model": None,
                                      "language": "en", "intent": "LANGUAGE_REDIRECT",
                                      "fast_path": True, "tool_calls": 0,
                                      "ttft_ms": ms, "total_ms": ms}
            return msg

        lang = "en"

        cancel_reply = self._try_cancel_fast_path(user_text)
        if cancel_reply is not None:
            self.messages.append({"role": "user", "content": user_text})
            self.messages.append({"role": "assistant", "content": cancel_reply})
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self.last_turn_metrics = {
                "provider": "deterministic_route",
                "model": None,
                "fallback_used": False,
                "fast_path": True,
                "intent": "CANCEL",
                "language": lang,
                "tool_calls": 0,
                "total_ms": ms,
                "ttft_ms": ms,
            }
            return cancel_reply

        reasoning_reply = self._try_reasoning_fast_path(user_text, t0)
        if reasoning_reply is not None:
            return reasoning_reply

        fast_reply = self._try_fast_path(user_text, lang)
        if fast_reply is not None:
            self.messages.append({"role": "user", "content": user_text})
            self.messages.append({"role": "assistant", "content": fast_reply})
            self.last_turn_metrics = {
                "provider": "fast_path",
                "model": None,
                "fallback_used": False,
                "fast_path": True,
                "language": lang,
                "tool_calls": 0,
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "ttft_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
            return fast_reply

        det_intent = self._resolve_deterministic_intent(user_text, lang)
        if det_intent is not None:
            fn_name, fn_args = det_intent
            payload = self.execute_tool(fn_name, fn_args, user_text=user_text)
            return self._finish_deterministic_route(
                fn_name, payload, user_text=user_text, lang=lang, t0=t0
            )

        checkpoint = len(self.messages)
        self.messages.append({"role": "user", "content": user_text})
        tool_count = 0
        used_provider = "explicit"
        used_model: str | None = None
        fallback_used = False
        seen_tool_calls: set[str] = set()

        try:
            for round_idx in range(max_tool_rounds):
                us = self.engine.sessions.get_or_create(self.session_id)
                sr = us.last_search_result
                _, state_note = _active_state_summary(sr)
                last_asst = next(
                    (
                        str(m.get("content") or "")
                        for m in reversed(self.messages[:-1])
                        if m.get("role") == "assistant" and m.get("content")
                    ),
                    "",
                )
                intent = classify_turn_intent(
                    user_text,
                    has_active_results=bool(sr and sr.offers),
                    has_selected_offer=us.selected_offer is not None,
                    has_booking_handoff=bool(us.last_booking_options),
                    last_assistant_text=last_asst,
                    pending_slot=detect_pending_clarification(last_asst),
                    has_partial_request=bool(
                        us.current_request
                        and (
                            us.current_request.origin
                            or us.current_request.destination
                            or us.current_request.departure_date
                        )
                    ),
                )
                req_messages = _build_turn_messages(
                    self.messages,
                    lang=lang,
                    max_tail_messages=self.max_history_messages,
                    active_state_note="Self-contained reasoning only; do not use previous live offers." if is_self_contained_reasoning(user_text) else state_note,
                )
                turn_tools = None if (intent == "REASONING_QUERY" or (round_idx == 0 and intent in INTENTS_WITHOUT_TOOLS)) else self.active_tools
                if client is not None:
                    kwargs = {"model": get_model_name(), "messages": req_messages, "temperature": 0.2}
                    if turn_tools is not None:
                        kwargs.update(tools=turn_tools, tool_choice="auto")
                    response = client.chat.completions.create(**kwargs)
                    used_model = get_model_name()
                else:
                    response, ep, fell_back = self.router.complete_sync(
                        messages=req_messages, tools=turn_tools, temperature=0.2
                    )
                    used_provider = ep.name
                    used_model = ep.model
                    fallback_used = fallback_used or fell_back

                message = response.choices[0].message
                if turn_tools is None and message.tool_calls:
                    reply = "I couldn't verify a complete answer. Could you rephrase your question?"
                    self.messages.append({"role": "assistant", "content": reply})
                    return reply
                if not message.tool_calls:
                    reply = self._finalize_reply(message.content or "")
                    self.messages.append({"role": "assistant", "content": reply})
                    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    self.last_turn_metrics = {
                        "provider": used_provider,
                        "model": used_model,
                        "fallback_used": fallback_used,
                        "fast_path": False,
                        "deterministic_render": False,
                        "language": lang,
                        "tool_calls": tool_count,
                        "input_messages": len(req_messages),
                        "total_ms": total_ms,
                        "ttft_ms": total_ms,
                    }
                    return reply

                self.messages.append(_clean_assistant_message_dict(message))
                det_reply: str | None = None
                for tool_call in message.tool_calls:
                    tool_count += 1
                    fn_name = tool_call.function.name
                    args, parse_err = _parse_tool_arguments(tool_call.function.arguments)
                    if parse_err is not None:
                        result = self._recover_invalid_tool_args(parse_err)
                    else:
                        sig = f"{fn_name}:{json.dumps(args or {}, sort_keys=True)}"
                        if sig in seen_tool_calls:
                            result = {"status": "duplicate_skipped", "message": "Identical tool call already executed this turn."}
                        else:
                            seen_tool_calls.add(sig)
                            result = self.execute_tool(fn_name, args or {}, user_text=user_text)
                            det_reply = self._deterministic_render_for_tool(fn_name, result, lang=lang)
                    self.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": json.dumps(result, ensure_ascii=False),
                        }
                    )
                if det_reply is not None:
                    self.messages.append({"role": "assistant", "content": det_reply})
                    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    self.last_turn_metrics = {
                        "provider": used_provider,
                        "model": used_model,
                        "fallback_used": fallback_used,
                        "fast_path": False,
                        "deterministic_render": True,
                        "language": lang,
                        "tool_calls": tool_count,
                        "input_messages": len(req_messages),
                        "total_ms": total_ms,
                        "ttft_ms": total_ms,
                    }
                    return det_reply
        except asyncio.CancelledError:
            del self.messages[checkpoint:]
            raise
        except Exception:
            del self.messages[checkpoint:]
            raise

        fallback = "Sorry, I had trouble completing that request. Could you repeat what you need?"
        self.messages.append({"role": "assistant", "content": fallback})
        return fallback

    async def achat(
        self,
        user_text: str,
        client: AsyncOpenAI | None = None,
        max_tool_rounds: int = 5,
    ) -> str:
        """Process one user turn asynchronously with fast-path, language control, and provider routing."""
        t0 = time.perf_counter()
        # English-only scope: politely redirect unsupported languages with 0 LLM/tool calls.
        if is_unsupported_language(user_text):
            msg = "Sorry, I currently assist in English only. Please continue in English and tell me your route and travel date."
            ms = round((time.perf_counter() - t0) * 1000, 2)
            self.last_turn_metrics = {"provider": "deterministic_route", "model": None,
                                      "language": "en", "intent": "LANGUAGE_REDIRECT",
                                      "fast_path": True, "tool_calls": 0,
                                      "ttft_ms": ms, "total_ms": ms}
            return msg

        lang = "en"

        cancel_reply = self._try_cancel_fast_path(user_text)
        if cancel_reply is not None:
            self.messages.append({"role": "user", "content": user_text})
            self.messages.append({"role": "assistant", "content": cancel_reply})
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self.last_turn_metrics = {
                "provider": "deterministic_route",
                "model": None,
                "fallback_used": False,
                "fast_path": True,
                "intent": "CANCEL",
                "language": lang,
                "tool_calls": 0,
                "total_ms": ms,
                "ttft_ms": ms,
            }
            return cancel_reply

        reasoning_reply = self._try_reasoning_fast_path(user_text, t0)
        if reasoning_reply is not None:
            return reasoning_reply

        fast_reply = self._try_fast_path(user_text, lang)
        if fast_reply is not None:
            self.messages.append({"role": "user", "content": user_text})
            self.messages.append({"role": "assistant", "content": fast_reply})
            total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self.last_turn_metrics = {
                "provider": "fast_path",
                "model": None,
                "fallback_used": False,
                "fast_path": True,
                "deterministic_render": True,
                "language": lang,
                "tool_calls": 0,
                "total_ms": total_ms,
                "ttft_ms": total_ms,
            }
            return fast_reply

        det_intent = self._resolve_deterministic_intent(user_text, lang)
        if det_intent is not None:
            fn_name, fn_args = det_intent
            payload = await self.aexecute_tool(fn_name, fn_args, user_text=user_text)
            return self._finish_deterministic_route(
                fn_name, payload, user_text=user_text, lang=lang, t0=t0
            )

        checkpoint = len(self.messages)
        self.messages.append({"role": "user", "content": user_text})
        tool_count = 0
        used_provider = "explicit"
        used_model: str | None = None
        fallback_used = False
        seen_tool_calls: set[str] = set()

        try:
            for round_idx in range(max_tool_rounds):
                us = self.engine.sessions.get_or_create(self.session_id)
                sr = us.last_search_result
                stage, state_note = _active_state_summary(
                    sr,
                    selected_offer=us.selected_offer,
                    has_booking_handoff=bool(us.last_booking_options),
                )
                last_asst = next(
                    (
                        str(m.get("content") or "")
                        for m in reversed(self.messages[:-1])
                        if m.get("role") == "assistant" and m.get("content")
                    ),
                    "",
                )
                pending_slot = detect_pending_clarification(last_asst)
                has_partial = bool(
                    us.current_request
                    and (
                        us.current_request.origin
                        or us.current_request.destination
                        or us.current_request.departure_date
                    )
                )
                intent = classify_turn_intent(
                    user_text,
                    has_active_results=bool(sr and sr.offers),
                    has_selected_offer=us.selected_offer is not None,
                    has_booking_handoff=bool(us.last_booking_options),
                    last_assistant_text=last_asst,
                    pending_slot=pending_slot,
                    has_partial_request=has_partial,
                )
                turn_tools = None if (intent == "REASONING_QUERY" or (round_idx == 0 and intent in INTENTS_WITHOUT_TOOLS)) else self.active_tools
                pending_note = f"\nPending clarification slot: {pending_slot}" if pending_slot else ""
                rel_d = resolve_relative_date(user_text)
                date_hint = f"\nResolved relative date: {rel_d.isoformat()}" if rel_d else ""
                req_messages = _build_turn_messages(
                    self.messages,
                    lang=lang,
                    max_tail_messages=self.max_history_messages,
                    active_state_note="Self-contained reasoning only; do not use previous live offers." if intent == "REASONING_QUERY" else f"{state_note}\nDetected intent: {intent}{pending_note}{date_hint}",
                )
                if client is not None:
                    ckw: dict[str, Any] = {
                        "model": get_model_name(),
                        "messages": req_messages,
                        "temperature": 0.2,
                    }
                    if turn_tools is not None:
                        ckw["tools"] = turn_tools
                        ckw["tool_choice"] = "auto"
                    response = await client.chat.completions.create(**ckw)
                    used_model = get_model_name()
                else:
                    response, ep, fell_back = await self.router.complete_async(
                        messages=req_messages, tools=turn_tools, temperature=0.2
                    )
                    used_provider = ep.name
                    used_model = ep.model
                    fallback_used = fallback_used or fell_back

                message = response.choices[0].message
                if turn_tools is None and message.tool_calls:
                    reply = "I couldn't verify a complete answer. Could you rephrase your question?"
                    self.messages.append({"role": "assistant", "content": reply})
                    return reply
                if not message.tool_calls:
                    reply = self._finalize_reply(message.content or "")
                    self.messages.append({"role": "assistant", "content": reply})
                    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    self.last_turn_metrics = {
                        "provider": used_provider,
                        "model": used_model,
                        "fallback_used": fallback_used,
                        "fast_path": False,
                        "deterministic_render": False,
                        "intent": intent,
                        "conversation_stage": stage,
                        "language": lang,
                        "tool_calls": tool_count,
                        "input_messages": len(req_messages),
                        "total_ms": total_ms,
                        "ttft_ms": total_ms,
                    }
                    return reply

                self.messages.append(_clean_assistant_message_dict(message))
                det_reply: str | None = None
                for tool_call in message.tool_calls:
                    tool_count += 1
                    fn_name = tool_call.function.name
                    args, parse_err = _parse_tool_arguments(tool_call.function.arguments)
                    if parse_err is not None:
                        result = self._recover_invalid_tool_args(parse_err)
                    else:
                        sig = f"{fn_name}:{json.dumps(args or {}, sort_keys=True)}"
                        if sig in seen_tool_calls:
                            result = {"status": "duplicate_skipped", "message": "Identical tool call already executed this turn."}
                        else:
                            seen_tool_calls.add(sig)
                            result = await self.aexecute_tool(fn_name, args or {}, user_text=user_text)
                            det_reply = self._deterministic_render_for_tool(fn_name, result, lang=lang)
                    self.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": json.dumps(result, ensure_ascii=False),
                        }
                    )
                if det_reply is not None:
                    self.messages.append({"role": "assistant", "content": det_reply})
                    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    self.last_turn_metrics = {
                        "provider": used_provider,
                        "model": used_model,
                        "fallback_used": fallback_used,
                        "fast_path": False,
                        "deterministic_render": True,
                        "language": lang,
                        "tool_calls": tool_count,
                        "input_messages": len(req_messages),
                        "total_ms": total_ms,
                        "ttft_ms": total_ms,
                    }
                    return det_reply
        except asyncio.CancelledError:
            del self.messages[checkpoint:]
            raise
        except Exception:
            del self.messages[checkpoint:]
            raise

        fallback = "Sorry, I had trouble completing that request. Could you repeat what you need?"
        self.messages.append({"role": "assistant", "content": fallback})
        return fallback

    async def achat_stream(
        self,
        user_text: str,
        *,
        max_tool_rounds: int = 5,
    ) -> AsyncIterator[str]:
        """Yield response text chunks as they arrive (with fast-path and tool-call support)."""
        t0 = time.perf_counter()
        # English-only scope: politely redirect unsupported languages with 0 LLM/tool calls.
        if is_unsupported_language(user_text):
            msg = "Sorry, I currently assist in English only. Please continue in English and tell me your route and travel date."
            ms = round((time.perf_counter() - t0) * 1000, 2)
            self.last_turn_metrics = {"provider": "deterministic_route", "model": None,
                                      "language": "en", "intent": "LANGUAGE_REDIRECT",
                                      "fast_path": True, "tool_calls": 0,
                                      "ttft_ms": ms, "total_ms": ms}
            yield msg
            return

        lang = "en"

        cancel_reply = self._try_cancel_fast_path(user_text)
        if cancel_reply is not None:
            self.messages.append({"role": "user", "content": user_text})
            self.messages.append({"role": "assistant", "content": cancel_reply})
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self.last_turn_metrics = {
                "provider": "deterministic_route",
                "model": None,
                "fallback_used": False,
                "fast_path": True,
                "intent": "CANCEL",
                "language": lang,
                "tool_calls": 0,
                "total_ms": ms,
                "ttft_ms": ms,
            }
            yield cancel_reply
            return

        reasoning_reply = self._try_reasoning_fast_path(user_text, t0)
        if reasoning_reply is not None:
            yield reasoning_reply
            return

        fast_reply = self._try_fast_path(user_text, lang)
        if fast_reply is not None:
            self.messages.append({"role": "user", "content": user_text})
            self.messages.append({"role": "assistant", "content": fast_reply})
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self.last_turn_metrics = {
                "provider": "fast_path",
                "model": None,
                "fallback_used": False,
                "fast_path": True,
                "deterministic_render": True,
                "language": lang,
                "tool_calls": 0,
                "ttft_ms": ms,
                "total_ms": ms,
            }
            yield fast_reply
            return

        det_intent = self._resolve_deterministic_intent(user_text, lang)
        if det_intent is not None:
            fn_name, fn_args = det_intent
            payload = await self.aexecute_tool(fn_name, fn_args, user_text=user_text)
            yield self._finish_deterministic_route(
                fn_name, payload, user_text=user_text, lang=lang, t0=t0
            )
            return

        checkpoint = len(self.messages)
        self.messages.append({"role": "user", "content": user_text})
        tool_count = 0
        ttft_ms: float | None = None
        used_provider = ""
        used_model = ""
        fallback_used = False
        seen_tool_calls: set[str] = set()
        retried_promise = False

        try:
            for round_idx in range(max_tool_rounds):
                us = self.engine.sessions.get_or_create(self.session_id)
                sr = us.last_search_result
                stage, state_note = _active_state_summary(
                    sr,
                    selected_offer=us.selected_offer,
                    has_booking_handoff=bool(us.last_booking_options),
                )
                last_asst = next(
                    (
                        str(m.get("content") or "")
                        for m in reversed(self.messages[:-1])
                        if m.get("role") == "assistant" and m.get("content")
                    ),
                    "",
                )
                pending_slot = detect_pending_clarification(last_asst)
                has_partial = bool(
                    us.current_request
                    and (
                        us.current_request.origin
                        or us.current_request.destination
                        or us.current_request.departure_date
                    )
                )
                intent = classify_turn_intent(
                    user_text,
                    has_active_results=bool(sr and sr.offers),
                    has_selected_offer=us.selected_offer is not None,
                    has_booking_handoff=bool(us.last_booking_options),
                    last_assistant_text=last_asst,
                    pending_slot=pending_slot,
                    has_partial_request=has_partial,
                )
                # Omit tool definitions for pure greetings/aviation Q&A/goodbyes/cancels ->
                # 0 unintended tool calls + ~1,200 fewer prompt tokens on local Qwen3!
                turn_tools = None if (intent == "REASONING_QUERY" or (round_idx == 0 and intent in INTENTS_WITHOUT_TOOLS)) else self.active_tools
                pending_note = f"\nPending clarification slot: {pending_slot}" if pending_slot else ""
                rel_d = resolve_relative_date(user_text)
                date_hint = f"\nResolved relative date: {rel_d.isoformat()}" if rel_d else ""
                req_messages = _build_turn_messages(
                    self.messages,
                    lang=lang,
                    max_tail_messages=self.max_history_messages,
                    active_state_note="Self-contained reasoning only; do not use previous live offers." if intent == "REASONING_QUERY" else f"{state_note}\nDetected intent: {intent}{pending_note}{date_hint}",
                )
                choice_labels = requested_choice_labels(user_text) if turn_tools is None else ()
                word_limit = requested_word_limit(user_text) if turn_tools is None and self.response_format == "voice" else None
                format_contract = bool(choice_labels or word_limit)
                init_max_tokens: int | None = None
                retry_max_tokens: int | None = None
                knowledge_block = ""
                if intent in ("GENERAL_CONVERSATION", "FLIGHT_KNOWLEDGE") and not choice_labels:
                    knowledge_block = self.knowledge_base.format_context_block(user_text, top_k=2, max_chars=520)
                eff_reserve = 1024 if choice_labels else max(256, (word_limit * 5) if word_limit else 512)
                use_built_context = (
                    round_idx == 0
                    and req_messages[-1].get("role") == "user"
                    and not any(
                        msg.get("role") == "tool" or msg.get("tool_calls")
                        for msg in req_messages[1:-1]
                    )
                )
                built_messages, ctx_report = self.context_builder.build(
                    system_prompt=req_messages[0]["content"],
                    user_text=user_text,
                    history=req_messages[1:-1],
                    trip_state_summary=self.trip_memory.format_prompt_summary() if intent != "REASONING_QUERY" else "",
                    knowledge_block=knowledge_block,
                    reserve_output_tokens=eff_reserve,
                )
                if use_built_context:
                    req_messages = built_messages
                elif knowledge_block and not ctx_report.over_budget:
                    req_messages[0]["content"] += "\n\n" + knowledge_block
                self.last_arch_telemetry = {
                    "knowledge_injected": bool(knowledge_block and not ctx_report.over_budget),
                    "context_num_ctx": ctx_report.num_ctx,
                    "context_reserved_output": ctx_report.reserved_output_tokens,
                    "context_template_overhead": ctx_report.template_overhead_tokens,
                    "context_total_input": ctx_report.total_input_tokens,
                    "context_compacted_turns": ctx_report.compacted_turns,
                    "context_over_budget": ctx_report.over_budget,
                    "memory_revision": self.trip_memory.revision,
                    "recovery_used": False,
                }
                if choice_labels:
                    init_max_tokens, retry_max_tokens = _choice_token_budgets(user_text)
                    req_messages[0]["content"] += (
                        "\nFor this self-contained multiple-choice question, first work out the answer in a brief check. "
                        "Do not announce an option before solving. Verify the result against the actual option values, "
                        "then end with one line 'Final answer: X', where X is one of "
                        + ", ".join(choice_labels) + ". Only that final line will be spoken to the caller."
                    )
                elif word_limit:
                    init_max_tokens = max(128, word_limit * 4)
                    retry_max_tokens = max(init_max_tokens, word_limit * 5)
                    req_messages[0]["content"] += (
                        f"\nThis turn has an explicit maximum of {word_limit} spoken words. "
                        "Answer directly, include all requested facts, and do not add an introduction or filler."
                    )
                candidates = self.router.candidate_providers()
                stream_obj = None
                chosen_ep = None
                last_err: BaseException | None = None

                for idx, ep in enumerate(candidates):
                    if not self.router._is_configured(ep):
                        last_err = RuntimeError(f"{ep.name}: not configured")
                        continue
                    try:
                        client = self.router.get_async_client(ep)
                        kwargs: dict[str, Any] = {
                            "model": ep.model,
                            "messages": req_messages,
                            "temperature": 0.2,
                            "stream": True,
                        }
                        if choice_labels:
                            kwargs.update(temperature=0.0, max_tokens=init_max_tokens)
                        elif word_limit:
                            kwargs.update(max_tokens=init_max_tokens)
                        if turn_tools is not None:
                            kwargs["tools"] = turn_tools
                            kwargs["tool_choice"] = "auto"
                        if ep.extra_body:
                            kwargs["extra_body"] = ep.extra_body
                        stream_obj = await client.chat.completions.create(**kwargs)
                        chosen_ep = ep
                        fallback_used = fallback_used or (idx > 0)
                        break
                    except Exception as exc:
                        self.router._breaker.record_failure(ep.name)
                        last_err = exc
                        if self.router.mode != "auto":
                            raise

                if stream_obj is None or chosen_ep is None:
                    raise last_err or RuntimeError("No AI provider available.")

                used_provider = chosen_ep.name
                used_model = chosen_ep.model

                text_parts: list[str] = []
                pending_out_chunks: list[str] = []
                buffer_round0 = (
                    round_idx == 0
                    and not retried_promise
                    and self.mode == "live"
                    and turn_tools is not None
                )
                tool_calls_acc: dict[int, dict[str, Any]] = {}
                from app.domain_policy import StreamingUrlGuard
                url_guard = StreamingUrlGuard(self._verified_urls, mode=self.response_format)
                voice_buf = VoiceStreamBuffer() if self.response_format == "voice" else None
                stream_finish_reason: str | None = None
                rep_abort = False

                async for chunk in stream_obj:
                    choices = getattr(chunk, "choices", None) or []
                    if not choices:
                        continue
                    fr = getattr(choices[0], "finish_reason", None)
                    if fr:
                        stream_finish_reason = str(fr)
                    delta = getattr(choices[0], "delta", None)
                    if delta is None:
                        continue

                    delta_content = getattr(delta, "content", None)
                    if delta_content:
                        if ttft_ms is None:
                            ttft_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                        # Ground URLs incrementally across chunks BEFORE yielding to chat or TTS!
                        guarded_chunk = url_guard.push(delta_content)
                        out_chunk = (
                            voice_buf.push(guarded_chunk)
                            if (voice_buf is not None and guarded_chunk)
                            else guarded_chunk
                        )
                        text_parts.append(delta_content)
                        # Early repetition-loop termination to avoid wasting tokens/latency
                        if len(text_parts) >= 24 and (len(text_parts) % 12 == 0) and _has_repetition_loop("".join(text_parts)):
                            stream_finish_reason = "repetition_loop"
                            rep_abort = True
                            break
                        if out_chunk:
                            if buffer_round0 or format_contract:
                                pending_out_chunks.append(out_chunk)
                            else:
                                yield out_chunk

                    delta_tcs = getattr(delta, "tool_calls", None) or []
                    for dtc in delta_tcs:
                        idx_tc = int(getattr(dtc, "index", 0) or 0)
                        slot = tool_calls_acc.setdefault(
                            idx_tc,
                            {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                        )
                        tc_dict = dtc.model_dump(exclude_none=True) if hasattr(dtc, "model_dump") else {}
                        if tc_dict.get("id"):
                            slot["id"] = tc_dict["id"]
                        if tc_dict.get("type"):
                            slot["type"] = tc_dict["type"]
                        # Preserve provider extensions such as Gemini `extra_content.google.thought_signature`!
                        if "extra_content" in tc_dict:
                            slot["extra_content"] = tc_dict["extra_content"]
                        fn_dict = tc_dict.get("function") or {}
                        if fn_dict.get("name"):
                            slot["function"]["name"] += fn_dict["name"]
                        if fn_dict.get("arguments"):
                            slot["function"]["arguments"] += fn_dict["arguments"]

                self.router._breaker.record_success(chosen_ep.name)
                if intent == "REASONING_QUERY" and tool_calls_acc:
                    reply = "I couldn't verify a complete answer from the supplied facts. Could you rephrase the reasoning question?"
                    self.messages.append({"role": "assistant", "content": reply})
                    yield reply
                    return

                if not tool_calls_acc:
                    raw_full = "".join(text_parts)
                    # If the model narrated "Let me search..." instead of invoking the tool,
                    # perform ONE bounded retry with an explicit tool-call instruction (no silent lie!).
                    if (
                        not retried_promise
                        and round_idx == 0
                        and self.mode == "live"
                        and turn_tools is not None
                        and (
                            (_PROMISE_SEARCH_RE.search(raw_full) and not raw_full.strip().endswith("?"))
                            or (_TRIP_TYPE_CLARIFY_RE.search(raw_full) and not _MISSING_CORE_FIELD_RE.search(raw_full))
                            or (_FALSE_REFUSAL_RE.search(raw_full) and _BOOK_TRIP_INTENT_RE.search(user_text))
                        )
                    ):
                        retried_promise = True
                        if voice_buf is not None:
                            voice_buf.flush()
                        nudge_text = (
                            "You cannot purchase tickets directly, so help by searching live flights first. "
                            "Call `search_live_flights` now using the exact origin, destination, departure_date, "
                            "and return_date (if round-trip) from our conversation. "
                            "Assume a one-way trip only if I did not ask for a round-trip."
                        )
                        nudge_messages = list(req_messages) + [
                            {
                                "role": "assistant",
                                "content": raw_full,
                            },
                            {
                                "role": "user",
                                "content": nudge_text,
                            },
                        ]
                        try:
                            nudge_resp = await asyncio.wait_for(
                                client.chat.completions.create(
                                    model=chosen_ep.model,
                                    messages=nudge_messages,
                                    tools=turn_tools,
                                    tool_choice="required",
                                    temperature=0.0,
                                    **({"extra_body": chosen_ep.extra_body} if chosen_ep.extra_body else {}),
                                ),
                                timeout=8.0,
                            )
                            n_msg = nudge_resp.choices[0].message
                            n_tcs = getattr(n_msg, "tool_calls", None) or []
                            if n_tcs:
                                for idx_tc, ntc in enumerate(n_tcs):
                                    tool_calls_acc[idx_tc] = (
                                        ntc.model_dump(exclude_none=True)
                                        if hasattr(ntc, "model_dump")
                                        else {
                                            "id": getattr(ntc, "id", ""),
                                            "type": "function",
                                            "function": {
                                                "name": ntc.function.name,
                                                "arguments": ntc.function.arguments,
                                            },
                                        }
                                    )
                                # Fall through into the tool execution block below!
                        except Exception as exc:
                            print(f"[llm] Bounded tool-call nudge failed: {exc}")
                    if not tool_calls_acc:
                        if format_contract:
                            # Never speak a draft which may contain a conflicting
                            # option, or an over-limit answer. One bounded rewrite.
                            def validated(text: str) -> str | None:
                                if choice_labels:
                                    return normalize_choice_answer(text, choice_labels)
                                spoken = self._finalize_reply(text)
                                return spoken if spoken and spoken_word_count(spoken) <= word_limit else None
                            answer = validated(raw_full)
                            first_model_token_ms = ttft_ms
                            format_failure_kind = "none"
                            retried_format = False
                            if answer is None:
                                if stream_finish_reason == "length":
                                    format_failure_kind = "token_exhaustion"
                                elif rep_abort or stream_finish_reason == "repetition_loop" or _has_repetition_loop(raw_full):
                                    format_failure_kind = "repetition_loop"
                                else:
                                    format_failure_kind = "invalid_format"
                                retried_format = True
                                retry_prompt = (
                                    "Solve concisely without repeating yourself. End with a single line 'Final answer: X' where X is one of "
                                    + ", ".join(choice_labels) + "."
                                    if choice_labels else
                                    f"Answer the original question in at most {word_limit} words, including the requested facts."
                                )
                                try:
                                    elapsed_s = time.perf_counter() - t0
                                    try:
                                        total_deadline_s = max(4.0, float(os.getenv("CHOICE_RETRY_DEADLINE_S", "12.0")))
                                    except ValueError:
                                        total_deadline_s = 12.0
                                    retry_timeout_s = max(2.0, min(15.0, total_deadline_s - elapsed_s))
                                    retry = await asyncio.wait_for(
                                        client.chat.completions.create(
                                            model=chosen_ep.model,
                                            messages=req_messages + [{"role": "user", "content": retry_prompt}],
                                            temperature=0.0,
                                            max_tokens=retry_max_tokens,
                                            **({"extra_body": chosen_ep.extra_body} if chosen_ep.extra_body else {}),
                                        ), timeout=retry_timeout_s,
                                    )
                                    reply_message = retry.choices[0].message
                                    retry_fr = getattr(retry.choices[0], "finish_reason", None)
                                    if not getattr(reply_message, "tool_calls", None):
                                        answer = validated(reply_message.content or "")
                                        if answer is None and choice_labels:
                                            from app.recovery import salvage_unambiguous_choice_draft
                                            answer = salvage_unambiguous_choice_draft(raw_full, choice_labels)
                                        if answer is not None:
                                            format_failure_kind = "none"
                                        elif retry_fr == "length":
                                            format_failure_kind = "token_exhaustion"
                                        elif _has_repetition_loop(reply_message.content or ""):
                                            format_failure_kind = "repetition_loop"
                                except asyncio.CancelledError:
                                    raise
                                except Exception:
                                    if choice_labels:
                                        from app.recovery import salvage_unambiguous_choice_draft
                                        answer = salvage_unambiguous_choice_draft(raw_full, choice_labels)
                                    if answer is None:
                                        format_failure_kind = "provider_error"
                            reply = answer or ("I couldn't verify one choice." if choice_labels else "I couldn't answer that concisely.")
                            self.messages.append({"role": "assistant", "content": reply})
                            total_ms=round((time.perf_counter()-t0)*1000.0,2)
                            self.last_turn_metrics={"provider":used_provider,"model":used_model,"intent":intent,
                                "fast_path":False,"fallback_used":fallback_used,"tool_calls":tool_count,
                                "language":lang,"format_contract":"choice" if choice_labels else "word_limit",
                                "format_valid":answer is not None,"format_failure_kind":format_failure_kind,
                                "retried_format":retried_format,"finish_reason":stream_finish_reason,
                                "initial_max_tokens":init_max_tokens,"retry_max_tokens":retry_max_tokens,
                                "first_model_token_ms":first_model_token_ms,"first_meaningful_ms":total_ms,
                                "total_ms":total_ms,"ttft_ms":total_ms}
                            yield reply
                            return
                        for pc in pending_out_chunks:
                            yield pc
                        pending_out_chunks.clear()
                        url_tail = url_guard.flush()
                        if voice_buf is not None:
                            tail = (voice_buf.push(url_tail) if url_tail else "") + voice_buf.flush()
                            if tail:
                                yield tail
                        elif url_tail:
                            yield url_tail
                        if url_guard.stripped_urls and self.last_arch_telemetry is not None:
                            self.last_arch_telemetry["stripped_unverified_urls"] = list(url_guard.stripped_urls)
                        # Deterministic country-only destination safeguard (prevents false "no direct flights" claims).
                        if not raw_full.strip() or re.search(r"\b(?:no\s+direct\s+flights?|can'?t\s+find\s+(?:direct\s+)?flights?|don'?t\s+have\s+(?:any\s+)?flights?|could\s+you\s+please\s+confirm)\b", raw_full, re.IGNORECASE):
                            m_ctry = re.search(r"\b(?:to|for|into)\s+([a-z][a-z\s]{2,22}?)(?:\s+on\s+|\s+for\s+|\s+departing|\s+in\s+|\s*[,?.!]|$)", user_text, re.IGNORECASE)
                            if m_ctry:
                                ckey = re.sub(r"\s+", " ", m_ctry.group(1).strip().lower())
                                if ckey in COUNTRY_NAME_TO_CODE:
                                    cname = COUNTRY_NAME_TO_CODE[ckey][1]
                                    c_reply = f"Which city or airport in {cname} would you like to fly into?"
                                    self.messages.append({"role": "assistant", "content": c_reply})
                                    yield c_reply
                                    return
                        if not raw_full.strip():
                            # Bounded single empty-response recovery (no loops).
                            recovery = self._recover_model_output(attempt=self.recovery_manager.max_attempts)
                            self.messages.append({"role": "assistant", "content": recovery})
                            total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                            self.last_turn_metrics = {
                                "provider": used_provider,
                                "model": used_model,
                                "fallback_used": fallback_used,
                                "fast_path": False,
                                "empty_recovery": True,
                                "intent": intent,
                                "conversation_stage": stage,
                                "language": lang,
                                "tool_calls": tool_count,
                                "input_messages": len(req_messages),
                                "ttft_ms": total_ms,
                                "total_ms": total_ms,
                            }
                            yield recovery
                            return
                        full_reply = self._finalize_reply(raw_full)
                        self.messages.append({"role": "assistant", "content": full_reply})
                        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                        self.last_turn_metrics = {
                            "provider": used_provider,
                            "model": used_model,
                            "fallback_used": fallback_used,
                            "fast_path": False,
                            "intent": intent,
                            "conversation_stage": stage,
                            "language": lang,
                            "tool_calls": tool_count,
                            "input_messages": len(req_messages),
                            "ttft_ms": ttft_ms if ttft_ms is not None else total_ms,
                            "total_ms": total_ms,
                        }
                        return
                    if raw_full and not raw_full[-1].isspace():
                        yield " "

                ordered_tcs = [tool_calls_acc[k] for k in sorted(tool_calls_acc.keys())]
                self.messages.append({"role": "assistant", "tool_calls": ordered_tcs})
                det_reply: str | None = None
                for tc in ordered_tcs:
                    tool_count += 1
                    fn_name = tc["function"]["name"]
                    args, parse_err = _parse_tool_arguments(tc["function"]["arguments"])
                    if parse_err is not None:
                        result = self._recover_invalid_tool_args(parse_err)
                    else:
                        sig = f"{fn_name}:{json.dumps(args or {}, sort_keys=True)}"
                        if sig in seen_tool_calls:
                            result = {"status": "duplicate_skipped", "message": "Identical tool call already executed this turn."}
                        else:
                            seen_tool_calls.add(sig)
                            result = await self.aexecute_tool(fn_name, args or {}, user_text=user_text)
                            det_reply = self._deterministic_render_for_tool(fn_name, result, lang=lang)
                    self.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "content": json.dumps(result, ensure_ascii=False),
                        }
                    )
                if det_reply is not None:
                    self.messages.append({"role": "assistant", "content": det_reply})
                    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    self.last_turn_metrics = {
                        "provider": used_provider,
                        "model": used_model,
                        "fallback_used": fallback_used,
                        "fast_path": False,
                        "deterministic_render": True,
                        "language": lang,
                        "tool_calls": tool_count,
                        "input_messages": len(req_messages),
                        "ttft_ms": total_ms,
                        "total_ms": total_ms,
                    }
                    yield det_reply
                    return
        except (asyncio.CancelledError, GeneratorExit):
            del self.messages[checkpoint:]
            raise
        except Exception:
            del self.messages[checkpoint:]
            raise

        fallback = "Sorry, I had trouble completing that request. Could you repeat what you need?"
        self.messages.append({"role": "assistant", "content": fallback})
        yield fallback
