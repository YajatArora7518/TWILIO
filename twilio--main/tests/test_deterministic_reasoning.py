"""Unit contracts for bounded calculations and stateful travel hypotheticals."""
import pytest

from app.reasoning import DepartureDeadline, ReasoningState, try_reasoning_reply


@pytest.mark.parametrize(("question", "answer"), [
    ("What is 36 plus 19 divided by 19, with normal order of operations?", "37."),
    ("Compute (8 + 4) * 3 - 5.", "31."),
    ("What is -9 times (-8 + 2)?", "54."),
    ("12 × 15 ÷ 6", "30."),
    ("Compute 2,500 plus 3,750.", "6250."),
    ("Calculate 12.5% of 240 + 8 percent of 125.", "40."),
    ("What is 1 divided by 3?", "approximately 0.333333333333"),
    ("Compute 6 divided by 0.", "Division by zero is undefined."),
    ("A number decreased by 20% then increased by 50% becomes 180. Original number?", "150."),
    ("A number decreased by 25% then increased by 20% becomes 180. What was the original number?", "200."),
    ("Calculate 360 increased by 20% then decreased by 10%.", "388.8."),
    ("150 increases by 10% then decreases by 25%. What is the final value?", "123.75."),
    ("Never mind. What is 7 plus 13 times 4?", "59."),
    ("A different question. Compute 17-8.", "9."),
])
def test_explicit_arithmetic(question, answer):
    assert answer in try_reasoning_reply(question, ReasoningState())


@pytest.mark.parametrize("question", [
    "Book me a flight to Delhi. What is 5 + 4?",
    "What is 2027-01-15?",
    "17-8",
    "2027/01/15",
    "Find flights for 2 passengers on 15 January",
    "Compute 2 ** 1000.",
    "What is the square root of 81?",
    "Calculate 2(5+1).",
    "Calculate __import__('os').system('echo bad').",
    "Compute 123456789012345678901234567890 + 1.",
    "Compute " + ("1+" * 55) + "1.",
    "Compute " + ("(" * 14) + "1+2" + (")" * 14),
    "A number decreased by 100% becomes 0. Original number?",
    "A number increased by 10% and decreased by 10% becomes 120. Original number?",
])
def test_unsupported_or_ambiguous_arithmetic_falls_through(question):
    assert try_reasoning_reply(question, ReasoningState()) is None


@pytest.mark.parametrize(("question", "answer"), [
    ("What is the total fare for 3 passengers at 1250 rupees each?", "3,750 rupees"),
    ("A ticket costs USD 89.50 per passenger. What's the total for 4 travelers?", "358 USD"),
    ("7 passengers each pay GBP 26. Calculate the total.", "182 GBP"),
    ("Calculate the total fare: base INR 1,200, tax 10% of base, untaxed fee INR 100.", "1,420 INR"),
    ("Base fare is USD 80. Tax is 7.5% of the base. There is an untaxed USD 9 fee. What's the total?", "95 USD"),
    ("What's the total cost for 1 person at €59.50 each?", "59.5 EUR for 1 passenger"),
])
def test_unambiguous_fares(question, answer):
    assert answer in try_reasoning_reply(question, ReasoningState())


@pytest.mark.parametrize("question", [
    "Find a flight for 3 passengers at 1250 rupees each.",
    "Calculate total fare: base USD 80, tax 10% of base, untaxed fee GBP 15.",
    "Calculate total fare: base INR 800, tax 10%, fee INR 100.",
    "What is the total for flying 3 passengers from Delhi to Mumbai tomorrow?",
    "What is the total fare for 0 passengers at INR 20 each?",
    "What is the total fare for 4 adults and 2 children at 3000 rupees each with child discounts?",
])
def test_ambiguous_fares_fall_through(question):
    assert try_reasoning_reply(question, ReasoningState()) is None


@pytest.mark.parametrize(("question", "answer"), [
    ("My fictional shuttle takes 27 minutes. Boarding closes 18 minutes before departure at 7:50 AM. What is the latest time to leave?", "7:05 AM"),
    ("Suppose a shuttle takes 38 minutes and boarding closes 22 minutes before the 9:40 AM departure. What is my latest departure time from home?", "8:40 AM"),
    ("A flight departs at 18:30. My taxi takes 1 hour and 15 minutes and the gate closes 30 minutes before departure. When should I leave?", "4:45 PM"),
    ("My fictional taxi ride takes 75 minutes and the gate closes 20 minutes before departure at 00:30. What is my latest departure time from home?", "10:55 PM the previous day"),
    ("A bus takes 49 minutes. Boarding closes 13 minutes before a 12 PM departure. When must I leave?", "10:58 AM"),
    ("My flight is at 12:15 AM. Travel time to the airport is 30 minutes. Gate closes 20 minutes before takeoff. How late can I leave?", "11:25 PM the previous day"),
    ("A shuttle takes 50 minutes and boarding closes 10 minutes before a 2:00 p.m. departure. When can I leave?", "1:00 PM"),
])
def test_deadline_grammar_and_rollover(question, answer):
    assert answer in try_reasoning_reply(question, ReasoningState())


def test_stateful_followup_does_not_depend_on_model_memory():
    s = ReasoningState()
    assert "9:03 AM" in try_reasoning_reply(
        "A fictional shuttle takes 42 minutes and boarding closes 15 minutes before a 10 AM departure. When should I leave at the latest?", s
    )
    assert s.deadline == DepartureDeadline(600, 42, 15)
    assert "37." in try_reasoning_reply(
        "Forget the shuttle. What is 36 plus 19 divided by 19, with normal order of operations?", s
    )
    assert try_reasoning_reply("Departure is at 6:30 PM. When should I leave?", s) is None
    assert "9:33 AM" in try_reasoning_reply(
        "What if the 10 AM departure became 10:30 AM? Use the original shuttle and boarding times.", s
    )
    assert s.deadline == DepartureDeadline(630, 42, 15)
    assert try_reasoning_reply("The flight is now at 11 AM. Keep the original shuttle timings.", ReasoningState()) is None
    assert "10:03 AM" in try_reasoning_reply(
        "The flight is now at 11 AM. Keep the original shuttle timings.", s
    )
    s.reset()
    assert s.deadline is None
    assert try_reasoning_reply("The flight is now at 1 PM. Keep the original shuttle timings.", s) is None


@pytest.mark.parametrize("question", [
    "A shuttle takes 38 minutes, boarding closes 22 minutes before a 7:50 PM departure, and I want 30 minutes extra at the airport. When should I leave?",
    "A taxi takes 40 minutes and boarding closes 30 minutes before arrival. Departure is at 11 AM. When should I leave?",
    "A taxi takes 40 minutes and boarding closes 30 minutes before a 15:45 PM departure. When should I leave?",
    "A taxi takes -40 minutes and boarding closes 30 minutes before a 10 AM departure. When should I leave?",
    "The taxi takes 1 hour 75 minutes and boarding closes 10 minutes before a 10 AM departure. When should I leave?",
    "Taxi takes 45 minutes and boarding closes 15 minutes before a 2 AM departure UTC. When should I leave?",
    "Taxi takes 25 minutes and boarding closes 15 minutes before a 2 AM departure. When should I leave? Book the flight too.",
    "The flight departs at 9 AM. A taxi takes 30 minutes. When should I leave?",
])
def test_incomplete_deadline_does_not_invent_values_or_state(question):
    state = ReasoningState()
    assert try_reasoning_reply(question, state) is None
    assert state.deadline is None

@pytest.mark.parametrize(("question", "answer"), [
    ("A bag costs 19 dollars and a meal costs 9 dollars; I have 24 dollars. Can I afford both?", "No. The stated costs total 28 dollars. You are short by 4 dollars."),
    ("The sandwich costs 6 euros, the bus costs 8 euros. My budget is 15 euros. Can I afford both?", "Yes. The stated costs total 14 EUR. You would have 1 EUR left."),
    ("A ticket costs 50 dollars and a pass costs 20 dollars. I have 70 dollars. Can I afford both?", "Yes. The stated costs total 70 dollars. You would have 0 dollars left."),
    ("A bag costs 3 dollars, a seat costs 5 dollars, and a snack costs 2 dollars; I have 11 dollars. Can I afford all of them?", "Yes. The stated costs total 10 dollars. You would have 1 dollar left."),
])
def test_explicit_affordability(question, answer):
    assert try_reasoning_reply(question, ReasoningState()) == answer

@pytest.mark.parametrize("question", [
    "A meal costs 12 USD and a seat costs 8 GBP; I have 18 USD. Can I afford both?",
    "A bag costs 20 dollars and a pass costs 30 dollars; my budget is 40 dollars. Can I afford both if there is a discount?",
])
def test_ambiguous_affordability_declines(question):
    assert try_reasoning_reply(question, ReasoningState()) is None

@pytest.mark.parametrize(("question", "answer"), [
    ("The inbound flight arrives at 08:45 and the next flight departs at 09:20. The required connection time is 40 minutes. Does this connection meet the minimum?", "No. The stated connection is 35 minutes"),
    ("First flight lands at 14:20 and the connecting flight leaves at 15:10. The minimum transfer time is 50 minutes. Is this transfer feasible?", "Yes. The stated connection is 50 minutes"),
    ("The incoming flight arrives at 23:40 and the second flight leaves at 00:30 the next day. Minimum connection is 45 minutes. Is this connection feasible?", "Yes. The stated connection is 50 minutes"),
    ("The incoming flight arrives at 23:50 and the next flight departs at 00:30. Minimum connection is 45 minutes. Is this connection feasible?", "Does the connecting flight depart the next day?"),
])
def test_explicit_connection(question, answer):
    assert try_reasoning_reply(question, ReasoningState()).startswith(answer)

@pytest.mark.parametrize("question", [
    "The inbound flight arrives at 7:30 AM and the next flight departs at 8:30 AM. Is the connection feasible?",
    "The inbound flight arrives at 7:30 AM UTC and the next flight departs at 8:30 AM IST. The minimum connection is 30 minutes. Is this connection feasible?",
    "The inbound flight arrives at 7:30 AM and the next flight departs at 8:30 AM. The minimum connection is 30 minutes and I need an extra 45 minutes for baggage. Is this connection feasible?",
])
def test_ambiguous_connection_declines(question):
    assert try_reasoning_reply(question, ReasoningState()) is None
