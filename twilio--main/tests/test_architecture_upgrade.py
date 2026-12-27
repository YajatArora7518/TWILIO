"""Tests for the upgraded intelligent architecture modules (Phases 3, 4, 5, 7)."""
from __future__ import annotations

from decimal import Decimal

from app.context_manager import DynamicContextBuilder, estimate_tokens
from app.knowledge import LocalKnowledgeBase
from app.memory import SessionMemoryStore, StructuredTripMemory
from app.recovery import RecoveryKind, RecoveryManager, salvage_unambiguous_choice_draft


def test_knowledge_layer_retrieval_and_safety_metadata() -> None:
    kb = LocalKnowledgeBase()
    assert len(kb) >= 12
    hits = kb.retrieve("What is the difference between a nonstop flight and a direct flight?", top_k=2)
    assert hits and hits[0][0].doc_id == "av_nonstop"
    assert hits[0][0].executable is False
    assert hits[0][0].verified_date
    assert hits[0][0].source

    # Unrelated query returns no irrelevant injections
    assert kb.retrieve("quantum banana bicycle zebra", top_k=2) == []

    block = kb.format_context_block("Can I put a lithium power bank in checked baggage?")
    assert "non-executable" in block.lower()
    assert "carry-on" in block.lower()

    # Exact airport facts delegate to 7,964-record database
    ap = kb.lookup_airports("DEL", limit=1)
    assert ap and ap[0]["iata"] == "DEL"


def test_dynamic_context_builder_compacts_history_and_protects_state() -> None:
    builder = DynamicContextBuilder(num_ctx=1024, reserve_output_tokens=256)
    long_history = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"Turn {i}: " + ("filler " * 60)} for i in range(16)]
    msgs, report = builder.build(
        system_prompt="You are an English flight assistant.",
        trip_state_summary="Confirmed trip state: origin=DEL, destination=BOM, departure=2027-02-15.",
        knowledge_block="Reference facts: nonstop means zero stops.",
        tool_result_summary="Cheapest: 5200 INR nonstop.",
        history=long_history,
        user_text="What was my destination?",
    )
    assert report.total_input_tokens <= report.available_input_tokens
    assert report.compacted_turns > 0
    assert "origin=DEL, destination=BOM" in msgs[0]["content"]
    assert msgs[-1]["content"] == "What was my destination?"
    assert estimate_tokens("hello world") > 0


def test_structured_memory_transactional_guards_and_isolation() -> None:
    store = SessionMemoryStore()
    s1 = store.get("call-A")
    s2 = store.get("call-B")

    r1 = s1.apply_structured_update({
        "origin": "DEL",
        "destination": "DXB",
        "departure_date": "2027-03-10",
        "adults": 2,
        "max_budget": "40000",
        "currency": "INR",
        "max_stops": 0,
    })
    assert r1.committed and s1.missing_mandatory() == ()
    assert s2.missing_mandatory() == ("origin", "destination", "departure_date")  # strict isolation

    # Uncertain value never overwrites confirmed state
    s1.set_uncertain("cabin_class", "business")
    assert s1.cabin_class is None
    assert "Unconfirmed/tentative" in s1.format_prompt_summary()

    # Invalid return before departure rolls back atomically
    bad_ret = s1.apply_structured_update({"return_date": "2027-03-01", "adults": 3})
    assert not bad_ret.committed and bad_ret.rejected_reason == "return_date_before_departure_date"
    assert s1.adults == 2 and s1.return_date is None

    # Origin == destination rejected atomically
    bad_route = s1.apply_structured_update({"destination": "DEL"})
    assert not bad_route.committed and bad_route.rejected_reason == "origin_equals_destination"
    assert s1.destination == "DXB"

    # Negative budget & 0 adults rejected
    assert not s1.apply_structured_update({"max_budget": "-500"}).committed
    assert not s1.apply_structured_update({"adults": 0}).committed
    assert s1.max_budget == Decimal("40000")

    # Informational / negated / hypothetical utterances must not mutate
    assert s1.should_ignore_text_mutation("What is business class?") == "informational_question"
    assert s1.should_ignore_text_mutation("Don't change my budget to 20000.") == "negated_statement"
    assert s1.should_ignore_text_mutation("What if I flew to London instead?") == "hypothetical"

    # Explicit reset clears only session A
    store.reset("call-A")
    assert s1.origin is None and s1.max_budget is None and s1.uncertain == {}


def test_recovery_manager_and_draft_salvage() -> None:
    rm = RecoveryManager(max_attempts=1)

    # Unambiguous draft salvaged safely
    assert salvage_unambiguous_choice_draft("Check math: 3*4=12. Final answer: C", ("A", "B", "C", "D")) == "C"
    # Conflicting finals MUST NOT be salvaged
    assert salvage_unambiguous_choice_draft("Final answer: A. Wait Final answer: B.", ("A", "B", "C")) is None
    # Negated / tentative / loose 'option X' guesses MUST NOT be salvaged
    assert salvage_unambiguous_choice_draft("It is not Final answer: B", ("A", "B", "C")) is None
    assert salvage_unambiguous_choice_draft("Maybe Final answer: A", ("A", "B", "C")) is None
    assert salvage_unambiguous_choice_draft("Let me check option C first.", ("A", "B", "C")) is None
    assert salvage_unambiguous_choice_draft("I think option B is wrong, checking A.", ("A", "B", "C")) is None

    d_salvage = rm.decide(
        RecoveryKind.INVALID_MODEL_OUTPUT,
        draft_text="Reasoning complete. Final answer: B",
        valid_choice_labels=("A", "B", "C"),
    )
    assert d_salvage.action == "salvage_draft" and d_salvage.salvaged_value == "B"

    # Bounded retry stops after max_attempts
    assert rm.decide(RecoveryKind.INVALID_MODEL_OUTPUT, attempt=0).action == "retry"
    assert rm.decide(RecoveryKind.INVALID_MODEL_OUTPUT, attempt=1).action == "clarify"
    assert rm.decide(RecoveryKind.CONTEXT_OVERLOAD, attempt=0).action == "compact_retry"
    assert rm.decide(RecoveryKind.EMPTY_SEARCH_RESULTS).action == "stop"
    assert "won't relax your budget" in rm.decide(RecoveryKind.EMPTY_SEARCH_RESULTS).user_message.lower()
    assert rm.decide(RecoveryKind.MISSING_REQUIRED_INFO, missing_fields=("departure_date",)).action == "clarify"
    assert rm.decide(RecoveryKind.CONTRADICTORY_CONSTRAINTS, conflict_detail="nonstop and 2 stops").action == "clarify"
    assert rm.decide(RecoveryKind.EXTERNAL_SERVICE_FAILURE, attempt=1).action == "stop"
