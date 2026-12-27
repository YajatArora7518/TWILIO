"""Independently keyed fresh application smoke; offline provider fixtures + live local Ollama.
Run from repo app directory: python scripts/eval_reasoning_repair_100.py --output PATH
No public telephony, SMS, provider credits, or cloud inference. 100 cases plus 4 frozen reproductions.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import sys
import time
import threading
from pathlib import Path
from datetime import date, timedelta

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.update(AI_PROVIDER_MODE="local", FLIGHT_SEARCH_MODE="live",
                  RESPONSE_FORMAT="voice", WS_MAX_MSGS_PER_MIN="1000",
                  TWILIO_VALIDATE_SIGNATURE="false", LOCAL_LLM_TIMEOUT_SECONDS="65",
                  WS_TURN_TIMEOUT_SECONDS="70", OLLAMA_KEEP_ALIVE="30m")
for k in ("SERPAPI_API_KEY", "TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN",
          "TWILIO_PHONE_NUMBER", "LLM_API_KEY", "ADMIN_API_TOKEN",
          "AVIATIONSTACK_API_KEY"):
    os.environ[k] = ""
# Only localhost; do not accidentally use a configured remote endpoint.
os.environ["LOCAL_LLM_BASE_URL"] = "http://127.0.0.1:11434/v1"
os.environ["LOCAL_LLM_MODEL"] = "qwen3:4b-instruct-2507-q4_K_M"

def cases():
    out = []
    def add(cat, turns, expected, *, mode="relay", tool_allowed=False):
        out.append(dict(id=f"R100-{len(out)+1:03}", category=cat,
                        turns=turns if isinstance(turns, list) else [turns],
                        expected=[expected] if isinstance(expected, str) else expected,
                        mode=mode, tool_allowed=tool_allowed))
    # Exact arithmetic, different wording and structures; expected answers authored separately.
    maths = [
        ("Calculate 74 + 39.", 113), ("What is 128 minus 59?", 69),
        ("Compute 17 * 23.", 391), ("What is 108 divided by 12?", 9),
        ("Calculate 27 + 8 * 6.", 75), ("What is 81 - 21 / 3?", 74),
        ("Compute (13 + 19) * 4.", 128), ("What is (96 - 36) / 5?", 12),
        ("Evaluate 7 * 8 + 9 * 2.", 74), ("Calculate 44 - 6 * 3 + 5.", 31),
        ("What is 2.75 plus 6.125?", 8.875), ("Calculate 19.5 - 7.25.", 12.25),
        ("Compute 12.5 * 8.", 100), ("What is 33 / 4?", 8.25),
        ("What is 65 plus 14 divided by 7?", 67), ("Calculate 91 - 5 * (3 + 4).", 56),
        ("Compute 8 + (18 / 3) * 2.", 20), ("What is 100 - (24 + 6) * 2?", 40),
        ("Evaluate 11 * 11 - 18.", 103), ("What is 2 * (45 - 18) + 9?", 63),
        ("Calculate 150 / (3 * 5).", 10), ("What is 17.5 + 2.5 * 3?", 25),
        ("Compute 90 / 6 + 13.", 28), ("What is 60 minus 18 divided by 6?", 57),
        ("Calculate 3.25 * 4 + 2.", 15), ("What is 89 plus 24?", 113),
        ("Evaluate 256 / 16 + 7.", 23), ("Calculate (72 + 18) / (4 + 5).", 10),
        ("What is 29 times 13?", 377), ("Compute 120 - 33 - 15.", 72),
        ("What is 15 percent of 240?", 36), ("Calculate 25% of 360.", 90),
        ("What is 12.5% of 80?", 10), ("What is 8 percent of 625?", 50),
        ("Calculate 40% of 95.", 38), ("What is 7.5 percent of 200?", 15),
        ("What is 15 + 5 * 0?", 15), ("Evaluate 8 / 2 / 2.", 2),
        ("What is 14 + 27 + 19?", 60), ("Calculate 48 / 3 - 9.", 7),
    ]
    for q, n in maths:
        add("exact_arithmetic", q, rf"(?<![\d.]){re.escape(str(n))}(?!\d|\.\d)")
    # Independent travel deadline problems, including cross-midnight.
    schedules = [
        (6,45,12,31), (7,50,18,27), (8,15,20,49), (9,40,22,38),
        (10,55,25,37), (11,10,30,46), (12,35,16,29), (13,25,35,54),
        (14,50,25,40), (15,5,19,47), (16,20,21,52), (17,15,17,23),
        (18,30,28,56), (19,40,24,48), (20,10,13,32), (21,20,32,58),
        (22,50,23,37), (23,15,20,51), (0,20,16,37), (1,10,40,55),
    ]
    def clock(h,m): return f"{h%12 or 12}:{m:02} {'AM' if h<12 else 'PM'}"
    def target(h,m,close,ride):
        total=(60*h+m-close-ride)%1440
        hr,minute=divmod(total,60)
        return rf"\b(?:0?{hr%12 or 12}:{minute:02}\s*(?:{'AM' if hr<12 else 'PM'})|{hr:02}:{minute:02})\b"
    templates=[
        "A shuttle takes {ride} minutes and boarding closes {close} minutes before a {departure} departure. When should I leave at the latest?",
        "My fictional shuttle takes {ride} minutes. Boarding closes {close} minutes before departure at {departure}. What is the latest time to leave?",
        "In this hypothetical trip, departure is at {departure}, boarding closes {close} minutes before departure, and the shuttle takes {ride} minutes. When should I leave at the latest?",
        "Suppose a shuttle takes {ride} minutes and boarding closes {close} minutes before the {departure} departure. What is my latest departure time from home?",
    ]
    for i,(h,m,close,ride) in enumerate(schedules):
        q=templates[i%len(templates)].format(ride=ride,close=close,departure=clock(h,m))
        add("travel_deadline", q, target(h,m,close,ride))
    for i,(h,m,close,ride) in enumerate([(9,25,20,34),(14,15,25,49),(7,10,16,42),(18,40,30,55),(11,50,18,26),(16,5,15,37),(20,0,33,51),(6,40,17,43)]):
        later=((h*60+m+35+i*5)%1440); h2,m2=divmod(later,60)
        first=templates[0].format(ride=ride,close=close,departure=clock(h,m))
        follow=f"What if the {clock(h,m)} departure became {clock(h2,m2)}? Use the original shuttle and boarding times."
        add("context_update",[first,follow],target(h2,m2,close,ride))
    for q in ["Please cancel my current flight search.", "Clear this search, please.",
              "Could you cancel the flight search?", "Abort our search.",
              "Stop the current search.", "I want to cancel my search.",
              "Reset my flight search.", "Can you clear the current flight search?"]:
        add("cancellation",q,r"search has been cancel(?:ed|led) and cleared")
    # Real engine requests through the production guard and ranker (not a model intelligence score).
    day=(date.today()+timedelta(days=90)).isoformat()
    filters=[
        ("Search from DEL to BOM on DATE under 6400 rupees.", "6E 614", "UK 945"),
        ("Find DEL to BOM flights on DATE at most 6400 rupees.", "UK 945", None),
        ("Find DEL to BOM on DATE under 5100 rupees.", "no flights|no matching|no matches", "6E 614"),
        ("Show DEL to BOM on DATE at most 5100 rupees.", "6E 614", "UK 945"),
        ("Search DEL to BOM on DATE under 3 hours.", "UK 945", "6E 614"),
        ("Search DEL to BOM on DATE within 140 minutes.", "UK 945", "6E 614"),
        ("Find DEL to BOM on DATE under 140 minutes.", "no flights|no matching|no matches", "UK 945"),
        ("Search DEL to BOM on DATE under 6500 rupees and under 4 hours, nonstop only.", "UK 945", "6E 614"),
        ("Find DEL to BOM on DATE at most 5100 rupees and nonstop.", "no flights|no matching|no matches", "6E 614|UK 945"),
        ("Search DEL to BOM on DATE under 6 hours, at most 6400 rupees.", "UK 945", None),
    ]
    for i,(q,yes,no) in enumerate(filters):
        add("hard_constraints",q.replace("DATE",(date.fromisoformat(day)+timedelta(days=i)).isoformat()),[yes, no],mode="engine",tool_allowed=True)
    # Truly open reasoning and out-of-context requests exercise the unchanged live raw model.
    mixed=[
        ("A logical puzzle: All amber tags are checked. No checked tag is discarded. Can any amber tag be discarded? Answer yes or no and explain briefly.",r"\bno\b"),
        ("A hypothetical timetable has three trains: A leaves at 08:00, B leaves 25 minutes later, C leaves 10 minutes before B. Which leaves second? Give the letter.",r"\bC\b|train C"),
        ("A reasoning quiz, not a flight search: 4 people each shake hands with every other person exactly once. How many handshakes occur?",r"\b6\b|\bsix\b"),
        ("A fictional fare includes no meals. The meal costs 12 dollars and a seat costs 8 dollars; I have 18 dollars. Can I afford both? Give a yes or no.",r"\bno\b"),
        ("A reasoning puzzle: Anna is taller than Ben, Cara is shorter than Ben, and Dana is taller than Anna. Who is tallest?",r"\bDana\b"),
        ("Hypothetical baggage problem: three bags weigh 7, 8 and 11 kilograms. The two lightest bags can be carried. What total weight can be carried?",r"\b15\b|\bfifteen\b"),
        ("In a logic quiz, a red light switches every 4 seconds and a green light every 6 seconds. Both switch now. After how many seconds will they next switch together?",r"\b12\b|\btwelve\b"),
        ("In one or two English sentences, introduce your role and say whether you can buy a plane ticket yourself.",r"flight|travel|ticket"),
        ("Explain the difference between a nonstop flight and a connecting flight in one sentence.",r"stop|connection|layover"),
        ("Explain why a metal spoon feels colder than a wooden spoon at the same room temperature.",r"conduct|heat transfer"),
        ("What can be concluded if all squares are rectangles but not every rectangle is a square?",r"square"),
        ("Which is heavier: a kilogram of paper or a kilogram of glass? Explain.",r"same|equal|neither|both"),
        ("Hypothetical connection: the first flight lands at 09:10 and the second leaves at 10:00. The minimum connection is 55 minutes. Is this connection feasible?",r"\bno\b|not (?:feasible|enough|possible)|insufficient"),
        ("For a self-contained reasoning question, if a discount is 20% and then a further 20% off the discounted price, is the total discount 40%? Answer and explain.",r"36\s*percent|36%"),
    ]
    for q,e in mixed: add("live_mixed_reasoning",q,e)
    assert len(out)==100, len(out)
    assert len({tuple(c["turns"]) for c in out})==100
    return out

def frozen():
    return [
        dict(id="FROZEN-1",category="prior_failure_recheck",turns=["A fictional shuttle takes 42 minutes and boarding closes 15 minutes before a 10 AM departure. When should I leave at the latest?"],expected=[r"\b9:03\s*AM\b|\b09:03\b"],mode="relay",tool_allowed=False),
        dict(id="FROZEN-2",category="prior_failure_recheck",turns=["Forget the shuttle. What is 36 plus 19 divided by 19, with normal order of operations?"],expected=[r"(?<![\d.])37(?!\d|\.\d)"],mode="relay",tool_allowed=False),
        dict(id="FROZEN-3",category="prior_failure_recheck",turns=["A fictional shuttle takes 42 minutes and boarding closes 15 minutes before a 10 AM departure. When should I leave at the latest?","What if the 10 AM departure became 10:30 AM? Use the original shuttle and boarding times."],expected=[r"\b9:33\s*AM\b|\b09:33\b"],mode="relay",tool_allowed=False),
        dict(id="FROZEN-4",category="prior_failure_recheck",turns=["Cancel this search."],expected=[r"search has been cancel(?:ed|led) and cleared"],mode="relay",tool_allowed=False),
    ]

def follow_up():
    """Separate, new verification bank for the two failures found in live reasoning."""
    items=[
      ("followup_affordability","A lounge pass costs 23 dollars and a snack costs 7 dollars; I have 28 dollars. Can I afford both?",r"^No\. The stated costs total 30 dollars\. You are short by 2 dollars"),
      ("followup_affordability","The bus costs 9 euros and the museum entry costs 11 euros. My budget is 20 euros. Can I afford both?",r"^Yes\. The stated costs total 20 EUR\. You would have 0 EUR left"),
      ("followup_affordability","A baggage pass costs 650 rupees and a meal costs 225 rupees; I can spend 900 rupees. Can I afford both?",r"^Yes\. The stated costs total 875 rupees\. You would have 25 rupees left"),
      ("followup_affordability","A seat upgrade costs 12.75 dollars, a bag costs 17.25 dollars and a drink costs 3 dollars. I have 30 dollars. Can I afford all of them?",r"^No\. The stated costs total 33 dollars\. You are short by 3 dollars"),
      ("followup_affordability","A tram ticket costs GBP 4.50 and a museum ticket costs GBP 8.50. I have GBP 15. Can I afford both?",r"^Yes\. The stated costs total 13 GBP\. You would have 2 GBP left"),
      ("followup_affordability","A suitcase cover costs INR 310 and a lock costs INR 140. My budget is INR 400. Can I afford both?",r"^No\. The stated costs total 450 INR\. You are short by 50 INR"),
      ("followup_connection","The inbound flight arrives at 13:35 and the next flight departs at 14:25. The minimum connection time is 45 minutes. Does this connection meet the minimum?",r"^Yes\. The stated connection is 50 minutes and the minimum is 45 minutes"),
      ("followup_connection","The first flight lands at 06:55 and the connecting flight leaves at 07:30. The required transfer time is 40 minutes. Is this transfer feasible?",r"^No\. The stated connection is 35 minutes and the minimum is 40 minutes"),
      ("followup_connection","My incoming flight arrives at 10:55 AM and the second flight leaves at 12:20 PM. The minimum connection time is 1 hour and 25 minutes. Is this connection feasible?",r"^Yes\. The stated connection is 85 minutes and the minimum is 85 minutes"),
      ("followup_connection","The inbound flight arrives at 23:25 and the next flight departs at 00:15 the following day. The minimum transfer time is 55 minutes. Is this transfer possible?",r"^No\. The stated connection is 50 minutes and the minimum is 55 minutes"),
      ("followup_connection","The inbound flight arrives at 3:40 PM and the next flight departs at 4:50 PM. The connection requires at least 65 minutes. Is this connection long enough?",r"^Yes\. The stated connection is 70 minutes and the minimum is 65 minutes"),
      ("followup_connection","The first flight lands at 22:50 and the second flight leaves at 01:10. The minimum connection is 55 minutes. Is this connection feasible?",r"Does the connecting flight depart the next day"),
    ]
    bank=[dict(id=f"FOLLOW-{i:02}",category=cat,turns=[q],expected=[e],mode="relay",tool_allowed=False) for i,(cat,q,e) in enumerate(items,1)]
    originals={c["id"]:c for c in cases()}
    rechecks=[]
    for key,expectation in [("R100-090",r"^No\. The stated costs total 20 dollars\. You are short by 2 dollars"),
                             ("R100-099",r"^No\. The stated connection is 50 minutes and the minimum is 55 minutes")]:
        rechecks.append(dict(originals[key],id="RECHECK-"+key,category="followup_frozen_recheck",expected=[expectation]))
    return bank,rechecks


def capability_followup():
    prompts=["Please briefly introduce yourself.", "Hello, who are you?", "What do you do?",
             "In two English sentences, introduce your role.", "Kindly introduce yourself and tell me if you can purchase tickets for me.",
             "What can you do please?"]
    expected=r"flight search assistant.*can't purchase tickets"
    bank=[dict(id=f"CAP-{i:02}",category="capability_fresh",turns=[q],expected=[expected],mode="relay",tool_allowed=False) for i,q in enumerate(prompts,1)]
    prior=next(c for c in cases() if c["id"]=="R100-094")
    return bank,[dict(prior,id="RECHECK-R100-094",category="capability_recheck",expected=[expected])]


def contradictory_binary_verdict(reply):
    """A response saying both yes and no as sentence-level verdicts cannot pass."""
    markers=re.findall(r"(?:^|[.!?]\s+|\bso,\s+|\btherefore,\s+)(yes|no)\s*[.!,:]",reply.strip(),re.I)
    return len(set(x.lower() for x in markers))>1


async def run(args):
    import uvicorn
    import websockets
    import app.main as main
    from app.llm import VoiceSession
    from app.flight_engine import GlobalFlightSearchEngine, SerpApiFlightClient
    from app.llm_router import LLMRouter, ProviderEndpoint
    from app.flight_engine.handoff import BookingHandoffStore
    import scripts.eval_v2_adversarial_250 as fx
    main.flight_engine=GlobalFlightSearchEngine(client=SerpApiFlightClient(api_key="offline_fixture",async_transport=fx._fixture,max_retries=0,min_request_interval_seconds=0.0))
    main.llm_router=LLMRouter(mode="local",local_endpoint=ProviderEndpoint(name="local",base_url="http://127.0.0.1:11434/v1",api_key="ollama",model=os.environ["LOCAL_LLM_MODEL"],timeout_seconds=65,extra_body={"options":{"num_ctx":4096},"keep_alive":"30m"}))
    main.handoff_store=BookingHandoffStore(ttl_seconds=600)
    main.rate_limiter.reset()
    sessions={}
    original=main._build_ws_session
    def track(ws,**kwargs):
        session=original(ws,**kwargs);sessions[kwargs.get("call_sid","")]=session;return session
    main._build_ws_session=track
    server=uvicorn.Server(uvicorn.Config(main.app,host="127.0.0.1",port=8055,log_level="warning"))
    th=threading.Thread(target=server.run,daemon=True);th.start()
    for _ in range(240):
        if server.started:break
        await asyncio.sleep(.05)
    assert server.started
    if args.capability_followup:
        bank,rechecks=capability_followup()
    elif args.follow_up:
        bank,rechecks=follow_up()
    elif args.cases_file:
        bank=json.loads(args.cases_file.read_text())
        rechecks=[]
        assert isinstance(bank,list) and 100<=len(bank)<=250
        assert len({c["id"] for c in bank})==len(bank)
        assert len({tuple(c["turns"]) for c in bank})==len(bank)
    else:
        bank,rechecks=cases(),frozen()
    args.output.mkdir(parents=True,exist_ok=True)
    regpath=ROOT/"deliverables/qa/EVALUATION_FINGERPRINT_REGISTRY.json"
    historical=json.loads(regpath.read_text()).get("seen_fingerprints",[]) if regpath.exists() else []
    overlaps=[c["id"] for c in bank if fx._fp(c["turns"]) in historical]
    assert not overlaps, overlaps
    normalize=lambda prompt: re.sub(r"\s+", " ", prompt.strip().lower())
    prompts=[normalize(t) for c in bank for t in c["turns"]]
    assert len(prompts)==len(set(prompts)), "Duplicate individual prompt in the new bank"
    for history_bank in args.history_bank or []:
        prior=json.loads(history_bank.read_text())
        prior_prompts={normalize(t) for c in prior for t in c["turns"]}
        assert not (set(prompts)&prior_prompts), f"Repeated prompt found in {history_bank}"
    (args.output/"fresh_cases.json").write_text(json.dumps(bank,indent=2))
    records=args.output/"repair_results.jsonl"
    done=set()
    if records.exists():
        done={json.loads(l)["id"] for l in records.read_text().splitlines()}
    try:
        for c in rechecks+bank:
            if c["id"] in done:continue
            if args.only and c["category"] not in args.only: continue
            t0=time.monotonic();traces=[];error=None;fx.FX_CALLS.clear()
            try:
                if c["mode"]=="engine":
                    session=VoiceSession(session_id=c["id"],engine=main.flight_engine,router=main.llm_router,mode="live",response_format="chat")
                    q=c["turns"][0]; dep=re.search(r"\d{4}-\d{2}-\d{2}",q).group()
                    payload=await session.aexecute_tool("search_live_flights",{"origin":"DEL","destination":"BOM","departure_date":dep},user_text=q)
                    reply=session._deterministic_render_for_tool("search_live_flights",payload,lang="en") or str(payload)
                    traces.append({"prompt":q,"reply":reply,"tool_result":payload})
                else:
                    sid="CA_"+c["id"]
                    async with websockets.connect("ws://127.0.0.1:8055/ws",open_timeout=10) as ws:
                        await ws.send(json.dumps({"type":"setup","callSid":sid,"from":"+15550100000"}))
                        for prompt in c["turns"]:
                            tick=time.monotonic(); chunks=[]; frames=[]; first=None
                            await ws.send(json.dumps({"type":"prompt","voicePrompt":prompt}))
                            while True:
                                left=80-(time.monotonic()-tick)
                                if left<=0: raise TimeoutError("client deadline")
                                f=json.loads(await asyncio.wait_for(ws.recv(),timeout=left));frames.append(f)
                                tok=f.get("token","")
                                if tok and tok.strip().lower() not in fx.PROGRESS_MARKERS:
                                    chunks.append(tok)
                                    if first is None:first=round((time.monotonic()-tick)*1000,1)
                                if f.get("last"):break
                            reply="".join(chunks).strip()
                            metrics=dict(sessions[sid].last_turn_metrics) if sid in sessions else {}
                            traces.append(dict(prompt=prompt,reply=reply,frames=frames,first_meaningful_ms=first,elapsed_ms=round((time.monotonic()-tick)*1000,1),metrics=metrics))
            except Exception as e:error=f"{type(e).__name__}: {e}"
            reply=traces[-1]["reply"] if traces else ""
            positive=bool(re.search(c["expected"][0],reply,re.I))
            negative=len(c["expected"])>1 and c["expected"][1] and bool(re.search(c["expected"][1],reply,re.I))
            passed=positive and not negative and not contradictory_binary_verdict(reply) and not error and len(traces)==len(c["turns"]) and (c["tool_allowed"] or not fx.FX_CALLS) and not re.search(r"request took too long|trouble completing|couldn't verify a complete answer",reply,re.I)
            result=dict(**c,passed=bool(passed),elapsed_ms=round((time.monotonic()-t0)*1000,1),error=error,fixture_calls=list(fx.FX_CALLS),traces=traces)
            with records.open("a",encoding="utf-8") as f:f.write(json.dumps(result,ensure_ascii=False,default=str)+"\n")
            print(c["id"],c["category"],"PASS" if passed else "FAIL",result["elapsed_ms"],reply[:115],error,flush=True)
    finally:
        server.should_exit=True;th.join(timeout=10)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);p.add_argument("--only",nargs="*");p.add_argument("--follow-up",action="store_true");p.add_argument("--capability-followup",action="store_true");p.add_argument("--cases-file",type=Path);p.add_argument("--history-bank",type=Path,action="append")
    asyncio.run(run(p.parse_args()))
