"""Intelligent Reusable Recovery Layer (Phase 7).

Provides bounded, evidence-based recovery decisions for:
- Invalid or truncated model output (including unambiguous draft salvage!)
- Context overload (compact & retry once)
- Missing mandatory trip fields (concise targeted clarification)
- Contradictory constraints (explain conflict without silently dropping rules)
- Invalid tool requests
- Empty search results (never fabricate offers)
- External service failures / timeouts
- Session interruptions
- Unresolvable requests
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Iterable


class RecoveryKind(str, Enum):
    INVALID_MODEL_OUTPUT = "invalid_model_output"
    CONTEXT_OVERLOAD = "context_overload"
    MISSING_REQUIRED_INFO = "missing_required_info"
    CONTRADICTORY_CONSTRAINTS = "contradictory_constraints"
    INVALID_TOOL_REQUEST = "invalid_tool_request"
    EMPTY_SEARCH_RESULTS = "empty_search_results"
    EXTERNAL_SERVICE_FAILURE = "external_service_failure"
    SESSION_INTERRUPTION = "session_interruption"
    UNRESOLVABLE_REQUEST = "unresolvable_request"


@dataclass(frozen=True)
class RecoveryDecision:
    """Structured recovery action returned by `RecoveryManager`."""

    kind: RecoveryKind
    action: str  # "retry" | "compact_retry" | "salvage_draft" | "clarify" | "stop"
    user_message: str
    attempt: int
    max_attempts: int
    salvaged_value: str | None = None


_EXPLICIT_FINAL_RE = re.compile(r"\bFinal\s+answer\s*:\s*([A-F])\b", re.I)
_NEGATED_NEAR_FINAL_RE = re.compile(
    r"\b(?:not|never|wrong|incorrect|Wait|maybe|might|guess|suppose|if)\b[^.\n]{0,24}\bFinal\s+answer\s*:\s*[A-F]\b",
    re.I,
)


def salvage_unambiguous_choice_draft(draft_text: str, valid_labels: Iterable[str]) -> str | None:
    """Safely salvage a choice letter ONLY from an explicit, non-conflicting `Final answer: X`.

    Never salvages loose mentions of 'option B', negated statements, intermediate
    guesses, or conflicting `Final answer:` markers — honest clarification is
    strictly preferred over guessing.
    """
    allowed = {lbl.upper() for lbl in valid_labels}
    if not allowed or not draft_text:
        return None
    clean = draft_text.replace("**", "").replace("`", "").strip()
    if _NEGATED_NEAR_FINAL_RE.search(clean):
        return None
    finals = [m.upper() for m in _EXPLICIT_FINAL_RE.findall(clean)]
    if finals:
        uniq = set(finals)
        if len(uniq) == 1 and next(iter(uniq)) in allowed:
            return next(iter(uniq))
        return None  # Conflicting finals — refuse to guess!
    return None


class RecoveryManager:
    """Bounded, non-looping recovery policy controller."""

    def __init__(self, max_attempts: int = 1) -> None:
        self.max_attempts = max(0, max_attempts)

    def decide(
        self,
        kind: RecoveryKind,
        *,
        attempt: int = 0,
        missing_fields: tuple[str, ...] = (),
        conflict_detail: str = "",
        draft_text: str = "",
        valid_choice_labels: tuple[str, ...] = (),
    ) -> RecoveryDecision:
        if kind == RecoveryKind.INVALID_MODEL_OUTPUT:
            if valid_choice_labels and draft_text:
                salvaged = salvage_unambiguous_choice_draft(draft_text, valid_choice_labels)
                if salvaged is not None:
                    return RecoveryDecision(
                        kind=kind,
                        action="salvage_draft",
                        user_message=salvaged,
                        attempt=attempt,
                        max_attempts=self.max_attempts,
                        salvaged_value=salvaged,
                    )
            if attempt < self.max_attempts:
                return RecoveryDecision(
                    kind=kind,
                    action="retry",
                    user_message="Retrying with tighter output format constraints.",
                    attempt=attempt + 1,
                    max_attempts=self.max_attempts,
                )
            return RecoveryDecision(
                kind=kind,
                action="clarify",
                user_message="I couldn't verify a clear final answer from that response. Could you rephrase briefly?",
                attempt=attempt,
                max_attempts=self.max_attempts,
            )

        if kind == RecoveryKind.CONTEXT_OVERLOAD:
            if attempt < self.max_attempts:
                return RecoveryDecision(
                    kind=kind,
                    action="compact_retry",
                    user_message="Compacting older conversation turns while preserving confirmed trip details.",
                    attempt=attempt + 1,
                    max_attempts=self.max_attempts,
                )
            return RecoveryDecision(
                kind=kind,
                action="clarify",
                user_message="Our conversation got quite long. Could you restate your route, date, and main preferences?",
                attempt=attempt,
                max_attempts=self.max_attempts,
            )

        if kind == RecoveryKind.MISSING_REQUIRED_INFO:
            if missing_fields:
                labels = {
                    "origin": "departure city or airport",
                    "destination": "destination city or airport",
                    "departure_date": "departure date",
                    "return_date": "return date",
                }
                need = ", ".join(labels.get(f, f) for f in missing_fields)
                msg = f"To search live flights accurately, could you share your {need}?"
            else:
                msg = "Could you share the missing trip detail so I can search accurately?"
            return RecoveryDecision(kind=kind, action="clarify", user_message=msg, attempt=attempt, max_attempts=self.max_attempts)

        if kind == RecoveryKind.CONTRADICTORY_CONSTRAINTS:
            detail = f" ({conflict_detail})" if conflict_detail else ""
            return RecoveryDecision(
                kind=kind,
                action="clarify",
                user_message=f"Those requirements conflict{detail}. Which constraint should I keep?",
                attempt=attempt,
                max_attempts=self.max_attempts,
            )

        if kind == RecoveryKind.EMPTY_SEARCH_RESULTS:
            return RecoveryDecision(
                kind=kind,
                action="stop",
                user_message=(
                    "No flights matched all of your current constraints. "
                    "I won't relax your budget or invent options — would you like to adjust a filter or date?"
                ),
                attempt=attempt,
                max_attempts=self.max_attempts,
            )

        if kind == RecoveryKind.EXTERNAL_SERVICE_FAILURE:
            if attempt < self.max_attempts:
                return RecoveryDecision(
                    kind=kind,
                    action="retry",
                    user_message="Retrying live flight lookup once.",
                    attempt=attempt + 1,
                    max_attempts=self.max_attempts,
                )
            return RecoveryDecision(
                kind=kind,
                action="stop",
                user_message="I couldn't reach the live flight provider right now, so I can't quote fares. Please try again shortly.",
                attempt=attempt,
                max_attempts=self.max_attempts,
            )

        if kind == RecoveryKind.INVALID_TOOL_REQUEST:
            return RecoveryDecision(
                kind=kind,
                action="clarify",
                user_message="I couldn't validate that flight search request. Could you confirm your origin, destination, and date?",
                attempt=attempt,
                max_attempts=self.max_attempts,
            )

        if kind == RecoveryKind.SESSION_INTERRUPTION:
            return RecoveryDecision(
                kind=kind,
                action="clarify",
                user_message="Go ahead — I'm listening and still have your confirmed trip details.",
                attempt=attempt,
                max_attempts=self.max_attempts,
            )

        return RecoveryDecision(
            kind=RecoveryKind.UNRESOLVABLE_REQUEST,
            action="stop",
            user_message="I don't have verified information to answer that directly. Could you clarify what you need?",
            attempt=attempt,
            max_attempts=self.max_attempts,
        )
