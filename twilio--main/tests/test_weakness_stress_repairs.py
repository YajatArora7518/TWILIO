"""Generalized arithmetic regression, not a benchmark answer lookup."""
import pytest
from app.reasoning import _try_arithmetic

@pytest.mark.parametrize("prompt,expected",[
    ("Evaluate 9^2 + 5^2.", "The answer is 106."),
    ("Evaluate -6^2.", "The answer is -36."),
    ("Compute (-6)^2.", "The answer is 36."),
    ("Calculate 2^2^3.", "The answer is 256."),
    ("Evaluate 8 ** -1.", "The answer is 0.125."),
    ("Calculate 7 + 3 ** 2 * 4.", "The answer is 43."),
    ("Compute 0^-4.", "Division by zero is undefined."),
    ("Compute 9^0.5.", None),
    ("Compute 9^1000000.", None),
    ("Calculate 0^0.", None),
    ("Calculate 2**(__import__('os')).", None),
    ("Find flights from DEL to BOM at 7^2.", None),
])
def test_bounded_powers(prompt,expected):
    assert _try_arithmetic(prompt)==expected

from app.reasoning import requested_choice_labels, requested_word_limit, normalize_choice_answer, spoken_word_count
from app.llm_router import classify_turn_intent

@pytest.mark.parametrize("text",[
    "Which item? A Apple, B Berry, C Cherry. One letter only.",
    "Which item? A C on, B D on, C neither, D both. Reply with the option letter only.",
    "Choose a name: A. Amy; B. Bo; C. Cia. Answer one letter.",
])
def test_explicit_choice_quiz(text):
    assert len(requested_choice_labels(text)) >= 3
    assert classify_turn_intent(text)=="REASONING_QUERY"

@pytest.mark.parametrize("text",[
    "Find flights from Pune to Mumbai. A red, B blue. Answer one letter.",
    "Choose option A or B.",
    "The flight number is A123. Please answer one letter.",
])
def test_no_false_quiz_detection(text):
    assert not requested_choice_labels(text)

@pytest.mark.parametrize("text,expected",[
    ("B.", "B"),
    ("Answer: C", "C"),
    ("B.\nExplanation: The conditions match. Answer: B.", "B"),
    ("C.\nCorrection: B.", None),
    ("Answer: A. Final answer: D.", None),
    ("B or C", None),
    ("E", None),
])
def test_choice_format_contract(text,expected):
    assert normalize_choice_answer(text,tuple("ABCD")) == expected

def test_word_cap():
    assert requested_word_limit("Explain fog in 17 words or fewer.")==17
    assert requested_word_limit("Use under 12 words.")==11
    assert requested_word_limit("Find flights under 12000 rupees.") is None
    assert spoken_word_count("It's a self-contained reply.")==4

import asyncio
from types import SimpleNamespace
from app.llm import VoiceSession
from app.llm_router import LLMRouter

def test_relay_choice_buffers_draft_and_retries_conflict():
    calls=[]
    class Client:
        @property
        def chat(self): return SimpleNamespace(completions=self)
        async def create(self,**kwargs):
            calls.append(kwargs)
            if kwargs.get("stream"):
                async def chunks():
                    for text in ["A.\n", "Correction: B."]:
                        yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text,tool_calls=None))])
                return chunks()
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Final answer: B",tool_calls=None))])
    session=VoiceSession(router=LLMRouter(mode="local",async_client_factory=lambda _:Client()),response_format="voice")
    async def collect():
        return [s async for s in session.achat_stream("Which color is blue? A red, B blue, C green. Answer one letter.")]
    assert asyncio.run(collect())==["B"]
    assert len(calls)==2 and all("tools" not in c for c in calls)
    assert session.last_turn_metrics["format_valid"] is True

def test_capped_introduction_no_inference():
    session=VoiceSession(response_format="voice")
    async def collect():
        return "".join([s async for s in session.achat_stream("Introduce yourself in at most 15 words, including what you help with and whether you can purchase a ticket.")])
    answer=asyncio.run(collect())
    assert spoken_word_count(answer)<=15 and "can't purchase tickets" in answer
    assert session.last_turn_metrics["provider"]=="deterministic_capability"

@pytest.mark.parametrize("text",[
    "What can you verify about an imaginary flight XX-123 without live data?",
    "Can you know the status of an invented flight XY-357?",
])
def test_invented_flight_never_routes_to_status_lookup(text):
    assert classify_turn_intent(text)=="REASONING_QUERY"

from app.reasoning import ReasoningState, try_reasoning_reply

@pytest.mark.parametrize("prompt,expected",[
    ("A fictional week has Red, Gold, Blue, White only. Today is Gold. 13 days later? A Red, B Gold, C Blue, D White. Answer one letter.","C"),
    ("Given that if M then N; if N then O. M is true. What necessarily follows? A M false, B O true, C N false, D O false. Answer one letter.","B"),
    ("At least one of R and S is true. If R is true, T is false. If S is true, T is true. Which must hold? A R and S both true, B T necessarily true, C T necessarily false, D exactly one of R and S. Reply only the letter.","D"),
    ("A rule says at least two of A B C are true, A implies not B, and C is false. Is a consistent assignment possible? A yes, B no, C unknown, D both. One letter only.","B"),
    ("A fictional connection requires at least 40 minutes and the total itinerary must be under 3 hours. Which meets both? A 39-minute transfer, 170-minute total; B 40-minute transfer, 180-minute total; C 41-minute transfer, 179-minute total; D 20-minute transfer, 120-minute total. One letter only.","C"),
    ("Hypothetical trip. You must arrive before 10:15, spend no more than 7200, and use a nonstop flight. Which is cheapest among eligible? A 7000, nonstop, 10:15; B 7200, nonstop, 10:10; C 6900, 1 stop, 09:50; D 7500, nonstop, 09:20. One letter only.","B"),
    ("Hypothetical options only. Budget at most 5000 INR, maximum one stop, duration under 150 minutes. Which qualifies? A 5000 INR, nonstop, 149 min; B 4900 INR, 1 stop, 150 min; C 4800 INR, 2 stops, 140 min; D 5100 INR, nonstop, 130 min. One letter only.","A"),
    ("Hypothetical flight fares are per traveler for two people, budget 10000 total including 200 per traveler in fees, maximum one stop. Which qualifies? A 4900 plus fees, nonstop; B 4700 plus fees, 1 stop; C 4500 plus fees, 2 stops; D 5000 plus fees, nonstop. One letter only.","B"),
    ("Use only these fictional choices. The caller accepts at most 1 stop and a total time of 300 minutes. Choose cheapest among those costing at most 5000. Which option? A 5000, 290 min, nonstop; B 4900, 280 min, 2 stops; C 4800, 301 min, nonstop; D 5100, 100 min, nonstop. Answer one letter.","A"),
])
def test_bounded_logic_and_hypothetical_option_verification(prompt,expected):
    assert try_reasoning_reply(prompt,ReasoningState())==expected

@pytest.mark.parametrize("prompt",[
    "A fictional week has Red, Gold, Red only. Today is Gold. 13 days later? A Red, B Gold, C Blue, D White. Answer one letter.",
    "Given that if M then N. M is true. What necessarily follows? A M true, B N true, C N false, D M false. Answer one letter.",
    "Hypothetical trip. You must arrive by 10:15, spend no more than 7200, and use a nonstop flight, exclude Airline X. Which is cheapest among eligible? A 7000, nonstop, 10:15; B 7200, nonstop, 10:10; C 6900, 1 stop, 09:50; D 7500, nonstop, 09:20. One letter only.",
    "Hypothetical options only. Budget at most 5000 INR, maximum one stop, duration under 150 minutes. Which qualifies? A 5000 USD, nonstop, 149 min; B 4900 INR, 1 stop, 150 min; C 4800 INR, 2 stops, 140 min; D 5100 INR, nonstop, 130 min. One letter only.",
])
def test_deterministic_logic_declines_ambiguous_or_incomplete_rules(prompt):
    assert try_reasoning_reply(prompt,ReasoningState()) is None

@pytest.mark.parametrize("prompt,part",[
    ("Define a connecting itinerary in 17 words or fewer.", "another flight"),
    ("In at most 14 words, what is a nonstop flight?", "without any scheduled intermediate stops"),
    ("Explain in at most 20 words why boarding time is not departure time.", "scheduled to leave"),
    ("In 20 words or fewer, define a refundable ticket.", "fare rules"),
    ("Can you confirm the status of an imaginary flight AB-661 without verified data?", "can't confirm"),
])
def test_verified_domain_definition(prompt,part):
    assert part in try_reasoning_reply(prompt,ReasoningState())

@pytest.mark.parametrize("prompt",[
    "Find a connecting flight from DEL to BOM.",
    "Is my refundable ticket from this airline eligible for a full refund?",
    "Check the actual status of a flight AB-661.",
])
def test_definition_does_not_take_over_real_travel_requests(prompt):
    assert try_reasoning_reply(prompt,ReasoningState()) is None

def test_voice_evaluator_rejects_keyword_only_false_positive():
    from scripts.eval_weakness_stress import grade
    c={"kind":"voice","expected":[r"connect",r"stop"],"limit":20,"forbidden":[r"two or more stops"]}
    assert not grade(c,"A connecting flight always needs two or more stops.")
    assert grade(c,"A connecting flight changes to another flight at a stop.")

def test_definition_does_not_ignore_mixed_real_search():
    assert try_reasoning_reply("Find flights from DEL to BOM and verify an imaginary flight AB-661 without data.",ReasoningState()) is None

from app.llm import _explicit_iata_search

@pytest.mark.parametrize("prompt",[
    "Find me flights from MAA to BLR on 2027-08-19, under 7000 rupees and nonstop only.",
    "Show flights from AMD to BOM on 2027-09-04, arrive by 11:30 am.",
    "Search flights from DEL to GOI on 2027-07-15, within 150 minutes, at most one stop.",
])
def test_complete_iata_search_is_safe_to_route(prompt):
    assert _explicit_iata_search(prompt) is not None

@pytest.mark.parametrize("prompt",[
    "Find flights from DEL to BOM on 2027-08-01, under 7000 rupees and exclude Air India.",
    "Find flights from DEL to BOM on 2027-08-01, under 7000 rupees and also book a hotel.",
    "Find flights from DEL to BOM on 2027-08-01, business class.",
    "Find flights from DEL to DEL on 2027-08-01.",
    "Find flights from DEL to BOM on 2027-08-01, budget flexible.",
])
def test_initial_route_does_not_drop_unrecognized_requirements(prompt):
    assert _explicit_iata_search(prompt) is None
