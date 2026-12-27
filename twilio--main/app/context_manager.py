"""Dynamic Token-Budgeted Context Manager (Phase 4).

Measures the configured runtime context window (`OLLAMA_NUM_CTX`, default 4096)
and builds adaptive prompts containing:
  1. Compact system instructions (protected)
  2. Validated current trip state (protected)
  3. Current user request (protected)
  4. Reserved response token allowance (protected)
  5. Relevant retrieved reference knowledge (capped)
  6. Relevant tool results (capped)
  7. Recent conversation history (compacted oldest-first, never silently
     dropping protected facts!)
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any


def estimate_tokens(text: str) -> int:
    """Conservative token estimate (~3.6 chars/token + overhead safety margin)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4 + 2)


def get_runtime_num_ctx() -> int:
    raw = os.getenv("OLLAMA_NUM_CTX", "4096")
    try:
        return max(1024, int(raw))
    except ValueError:
        return 4096


@dataclass(frozen=True)
class ContextBuildReport:
    """Auditable breakdown of context assembly & compaction."""

    num_ctx: int
    reserved_output_tokens: int
    template_overhead_tokens: int
    available_input_tokens: int
    system_tokens: int
    state_tokens: int
    knowledge_tokens: int
    tool_tokens: int
    history_tokens: int
    user_tokens: int
    total_input_tokens: int
    compacted_turns: int
    over_budget: bool
    warnings: tuple[str, ...] = field(default_factory=tuple)


class DynamicContextBuilder:
    """Builds budgeted chat message lists without silently truncating critical facts."""

    def __init__(
        self,
        num_ctx: int | None = None,
        reserve_output_tokens: int = 1024,
        template_overhead_tokens: int = 64,
    ) -> None:
        self.num_ctx = max(1024, num_ctx if num_ctx is not None else get_runtime_num_ctx())
        self.reserve_output_tokens = max(128, min(reserve_output_tokens, self.num_ctx // 2))
        self.template_overhead_tokens = max(0, min(template_overhead_tokens, 256))

    def build(
        self,
        *,
        system_prompt: str,
        user_text: str,
        history: list[dict[str, Any]] | None = None,
        trip_state_summary: str = "",
        knowledge_block: str = "",
        tool_result_summary: str = "",
        max_knowledge_tokens: int = 220,
        max_tool_tokens: int = 600,
        reserve_output_tokens: int | None = None,
        template_overhead_tokens: int | None = None,
    ) -> tuple[list[dict[str, Any]], ContextBuildReport]:
        eff_reserve = (
            max(128, min(reserve_output_tokens, self.num_ctx // 2))
            if reserve_output_tokens is not None
            else self.reserve_output_tokens
        )
        eff_tpl = (
            max(0, min(template_overhead_tokens, 256))
            if template_overhead_tokens is not None
            else self.template_overhead_tokens
        )
        avail = max(0, self.num_ctx - eff_reserve - eff_tpl)
        warnings: list[str] = []

        sys_clean = (system_prompt or "").strip()
        state_clean = (trip_state_summary or "").strip()
        user_clean = (user_text or "").strip()

        sys_tok = estimate_tokens(sys_clean)
        state_tok = estimate_tokens(state_clean)
        user_tok = estimate_tokens(user_clean)

        remaining = avail - (sys_tok + state_tok + user_tok)
        over_budget = remaining < 0
        if over_budget:
            warnings.append("protected_sections_exceed_input_budget")
            remaining = 0

        # Cap knowledge block strictly to budget
        know_clean = (knowledge_block or "").strip()
        know_tok = 0
        if know_clean and remaining > 0:
            cap_k = min(max_knowledge_tokens, remaining)
            if estimate_tokens(know_clean) > cap_k:
                know_clean = know_clean[: max(0, (cap_k - 2) * 4)].rsplit(" ", 1)[0]
                warnings.append("knowledge_trimmed_to_budget")
            know_tok = estimate_tokens(know_clean)
            remaining = max(0, remaining - know_tok)
        else:
            know_clean = ""

        # Cap tool result summary strictly to budget
        tool_clean = (tool_result_summary or "").strip()
        tool_tok = 0
        if tool_clean and remaining > 0:
            cap_t = min(max_tool_tokens, remaining)
            if estimate_tokens(tool_clean) > cap_t:
                tool_clean = tool_clean[: max(0, (cap_t - 2) * 4)].rsplit(" ", 1)[0] + " [truncated]"
                warnings.append("tool_summary_trimmed_to_budget")
            tool_tok = estimate_tokens(tool_clean)
            remaining = max(0, remaining - tool_tok)
        else:
            tool_clean = ""

        # Keep most recent history turns fitting remaining budget; drop oldest cleanly
        kept_history: list[dict[str, Any]] = []
        hist_tok = 0
        compacted = 0
        if history:
            for msg in reversed(history):
                content = str(msg.get("content") or "")
                mtok = estimate_tokens(content) + 4
                if hist_tok + mtok <= remaining:
                    kept_history.append(msg)
                    hist_tok += mtok
                else:
                    compacted += 1
            kept_history.reverse()
            if compacted > 0:
                warnings.append(f"compacted_{compacted}_older_history_turns")

        # Assemble final system content
        sys_parts = [p for p in (sys_clean, state_clean, know_clean, tool_clean) if p]
        messages: list[dict[str, Any]] = [{"role": "system", "content": "\n\n".join(sys_parts)}]
        messages.extend(kept_history)
        messages.append({"role": "user", "content": user_clean})

        total_in = sys_tok + state_tok + know_tok + tool_tok + hist_tok + user_tok
        report = ContextBuildReport(
            num_ctx=self.num_ctx,
            reserved_output_tokens=eff_reserve,
            template_overhead_tokens=eff_tpl,
            available_input_tokens=avail,
            system_tokens=sys_tok,
            state_tokens=state_tok,
            knowledge_tokens=know_tok,
            tool_tokens=tool_tok,
            history_tokens=hist_tok,
            user_tokens=user_tok,
            total_input_tokens=total_in,
            compacted_turns=compacted,
            over_budget=over_budget,
            warnings=tuple(warnings),
        )
        return messages, report
