"""Typed exception hierarchy for the global flight search engine."""

from __future__ import annotations

from typing import Any

from app.flight_engine.security import redact_secrets


class FlightEngineError(Exception):
    """Base error for all flight search engine failures."""

    code: str = "flight_engine_error"

    def __init__(
        self,
        message: str,
        *,
        details: dict[str, Any] | None = None,
        extra_secrets: tuple[str, ...] = (),
    ) -> None:
        safe_message = redact_secrets(message, extra_secrets)
        super().__init__(safe_message)
        self.message = safe_message
        self.details = details or {}


class ValidationError(FlightEngineError):
    """Invalid user input or unsupported search parameters."""

    code = "validation_error"


class AirportResolutionError(FlightEngineError):
    """Origin or destination could not be resolved to valid IATA airport code(s)."""

    code = "airport_not_found"


class AmbiguousLocationError(FlightEngineError):
    """Location matches multiple distinct cities or a country without a city."""

    code = "ambiguous_location"

    def __init__(
        self,
        message: str,
        *,
        query: str,
        candidates: list[dict[str, Any]] | None = None,
        clarification_question: str | None = None,
    ) -> None:
        super().__init__(
            message,
            details={
                "query": query,
                "candidates": candidates or [],
                "clarification_question": clarification_question or message,
            },
        )
        self.query = query
        self.candidates = candidates or []
        self.clarification_question = clarification_question or message


class AuthenticationError(FlightEngineError):
    """Provider rejected or is missing API credentials."""

    code = "authentication_error"


class QuotaExhaustedError(FlightEngineError):
    """Provider API credit/quota limit has been exhausted."""

    code = "quota_exhausted"


class RateLimitError(FlightEngineError):
    """Provider rate limit exceeded."""

    code = "rate_limit_exceeded"


class NetworkError(FlightEngineError):
    """Network connectivity failure while contacting provider."""

    code = "network_error"


class RequestTimeoutError(FlightEngineError):
    """Provider request timed out."""

    code = "request_timeout"


class ProviderError(FlightEngineError):
    """Unexpected upstream provider error response."""

    code = "provider_error"


class BookingTokenError(FlightEngineError):
    """Booking token is missing, invalid, or expired."""

    code = "booking_token_error"
