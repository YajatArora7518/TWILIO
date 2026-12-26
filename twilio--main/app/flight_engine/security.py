"""Security helpers: credential redaction, logging filter, and safe URL checks."""

from __future__ import annotations

import logging
import re
from typing import Iterable
from urllib.parse import urlparse

_SECRET_QUERY_RE = re.compile(
    r"(?i)(api_key|apikey|access_key|auth_token|token|secret|password)=([^&\s'\"<>]+)"
)
_BEARER_RE = re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._\-+/=]+")
_ALLOWED_SCHEMES = frozenset({"http", "https"})


def redact_secrets(text: str, extra_secrets: Iterable[str] = ()) -> str:
    """Redact API keys, tokens, and explicit secret values from text."""
    if not text:
        return text

    sanitized = text
    for secret in extra_secrets:
        if secret and len(secret) >= 6:
            sanitized = sanitized.replace(secret, "[REDACTED]")

    sanitized = _SECRET_QUERY_RE.sub(r"\1=[REDACTED]", sanitized)
    sanitized = _BEARER_RE.sub(r"\1[REDACTED]", sanitized)
    return sanitized


def redact_mapping(data: dict, sensitive_keys: Iterable[str] = ()) -> dict:
    """Return a shallow copy of a mapping with sensitive keys redacted."""
    lowered = {k.lower() for k in sensitive_keys} | {
        "api_key",
        "apikey",
        "access_key",
        "auth_token",
        "authorization",
        "secret",
        "password",
    }
    out: dict = {}
    for key, value in data.items():
        if str(key).lower() in lowered:
            out[key] = "[REDACTED]"
        elif isinstance(value, str):
            out[key] = redact_secrets(value)
        else:
            out[key] = value
    return out


class SecretRedactingFilter(logging.Filter):
    """Logging filter that strips API keys and tokens from log records."""

    def __init__(self, secrets: Iterable[str] = ()) -> None:
        super().__init__()
        self._secrets = tuple(s for s in secrets if s and len(s) >= 6)

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg, self._secrets)
        if record.args:
            if isinstance(record.args, dict):
                record.args = {
                    k: redact_secrets(v, self._secrets) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
            elif isinstance(record.args, tuple):
                record.args = tuple(
                    redact_secrets(a, self._secrets) if isinstance(a, str) else a
                    for a in record.args
                )
        return True


def is_safe_http_url(url: str | None) -> bool:
    """Return True only if *url* is a valid http(s) URL with a non-empty host."""
    if not url or not isinstance(url, str):
        return False
    stripped = url.strip()
    if any(ch.isspace() for ch in stripped):
        return False
    parsed = urlparse(stripped)
    return parsed.scheme.lower() in _ALLOWED_SCHEMES and bool(parsed.netloc)
