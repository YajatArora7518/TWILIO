"""Fresh correctness-keyed English stress tests, live local Ollama + offline component faults.
No model-training, paid API calls or telephony. Each round has 100 cases. JSONL is append-only.
"""
from __future__ import annotations
import argparse, asyncio, json, os, re, sys, time, threading, hashlib
from pathlib import Path
from collections import Counter
from datetime import date, timedelta
from decimal import Decimal
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import scripts.eval_reasoning_repair_100  # force local, no configured secrets
import scripts.eval_v2_adversarial_250 as fx

def bank(round_no):
    cases=[]
    def add(cat,prompt,kind,expected,**more):
        cases.append(dict(id=f"W{round_no}-{len(cases)+1:03}", category=cat, turns=[prompt], kind=kind, expected=expected, **more))
    if round_no==5:
        for i in range(30):
            n=43+i;m=3+i%7;k=2+i%4
            samples=[(f"Evaluate {n}^2 / 4 + {m} * {k}.",n*n/4+m*k),
                     (f"Compute ({n} - {m}) * ({k} + 0.5).",(n-m)*(k+0.5)),
                     (f"Calculate {n} * {m} - {k}^3.",n*m-k**3)]
            q,a=samples[i%3];add("mathematical_reasoning",q,"numeric",a)
        import itertools
        for i,names in enumerate(itertools.islice(itertools.permutations("JKLMN",3),20)):
            a,b,c=names
            q=f"Given that if {a} then {b}; if {b} then {c}. {c} is false. What necessarily follows? A {a} true, B {b} true, C {a} false, D {c} true. Answer one letter."
            add("logical_reasoning",q,"choice","C")
        routes=[("JAI","DEL"),("MAA","BLR"),("BOM","AMD"),("PNQ","CCU"),("COK","TRV"),("GOI","LKO")]
        scenarios=[
            ("below 6400 rupees",["6E 614"]),
            ("at most 6500 rupees, nonstop only",["UK 945"]),
            ("within 150 minutes, under 6500 rupees",["UK 945"]),
            ("less than 140 minutes",[]),
            ("land before 11:30 am",[]),
            ("land by 11:30 am",["UK 945"]),
            ("depart after 7 pm and below 6000 rupees",["6E 614"]),
            ("up to 5150 rupees and nonstop only",[]),
            ("under 7100 rupees, within 4 hours, at most one stop",["UK 945","6E 614"]),
            ("below 5100 rupees",[]),
        ]
        for i in range(30):
            origin,dest=routes[i%len(routes)];d=date.today()+timedelta(days=265+i)
            clause,expected=scenarios[i%len(scenarios)]
            q=[f"Please search flights from {origin} to {dest} on {d.isoformat()}, {clause}.",
               f"Find me flights from {origin} to {dest} on {d.isoformat()}, {clause}.",
               f"Show flights from {origin} to {dest} on {d.isoformat()}, {clause}."][i%3]
            add("flight_decision_relay",q,"flight_live",expected,origin=origin,destination=dest,date=d.isoformat())
        for i in range(5):
            cap=24+i
            add("voice_verbosity",f"In at most {cap} words, what is a nonstop flight?","voice",[r"without",r"intermediate stops"],limit=cap)
            add("voice_verbosity",f"Define a refundable ticket in {cap} words or fewer.","voice",[r"refund",r"fare rules|conditions"],limit=cap,forbidden=[r"always|guarantee|unconditional|full refund"])
        for i in range(10):
            typ=["timeout","interrupt","supersede","resistant","partial_timeout"][i%5]
            add("cancellation_timeout",f"Final route regression provider fault {i+1}: {typ}; verify latest connection state is not contaminated.","lifecycle",typ,variant=80+i)
        assert len(cases)==100,len(cases)
        return cases
    if round_no==4:
        # Targeted deterministic post-repair bank: explicitly does NOT measure
        # the raw model. Each scenario has an independent answer key.
        for i in range(30):
            x=12+i; y=2+i%5; z=3+i%4
            exprs=[(f"Calculate ({x} - {y})^2 + {z} * 3.",(x-y)**2+z*3),
                   (f"Evaluate {x} * {y} + {z}^3.",x*y+z**3),
                   (f"Compute {x}^2 - ({y}+{z})^2.",x*x-(y+z)**2),
                   (f"Evaluate -{x}^2 + {y} * {z}.",-x*x+y*z),
                   (f"Calculate ({x} + {y}) / 4 + {z}^2.",(x+y)/4+z*z)]
            q,a=exprs[i%len(exprs)];add("mathematical_reasoning",q,"numeric",a)
        import itertools
        for i,names in enumerate(itertools.islice(itertools.permutations("PQRST",3),10)):
            a,b,c=names
            q=f"Given that if {a} then {b}; if {b} then {c}. {a} is true. What necessarily follows? A {c} true, B {b} false, C {a} false, D {c} false. Answer one letter."
            add("logical_reasoning",q,"choice","A")
        cycles=[("Mira","Sola","Juno","Vela"),("Oak","Elm","Ash","Pine"),("Zeph","Nori","Vale","Tera"),("Alba","Brio","Coda","Dara"),("Gold","Indigo","Teal","Pearl")]
        for i in range(10):
            days=cycles[i%5];start=(i+1)%4;n=19+i*3
            q=f"A fictional calendar has days {', '.join(days)} repeating. Today is {days[start]}. What day is {n} days later? A {days[0]}, B {days[1]}, C {days[2]}, D {days[3]}. Answer one letter."
            add("logical_reasoning",q,"choice","ABCD"[(start+n)%4])
        for i in range(20):
            cap=4100+i*175;duration=125+i*4
            expected="B" if i%2==0 else "C"
            if expected=="B":
                opts=f"A {cap} INR, nonstop, {duration-10} min; B {cap-50} INR, 1 stop, {duration} min; C {cap-80} INR, 2 stops, {duration-5} min; D {cap-60} INR, nonstop, {duration+1} min"
            else:
                opts=f"A {cap} INR, nonstop, {duration-10} min; B {cap-50} INR, 2 stops, {duration} min; C {cap-80} INR, 1 stop, {duration-5} min; D {cap-60} INR, nonstop, {duration+1} min"
            add("flight_decision_model",f"Hypothetical options only. Budget under {cap} INR, maximum one stop, duration at most {duration} minutes. Which qualifies? {opts}. Answer one letter.", "choice",expected)
        for i in range(5):
            cap=21+i
            add("voice_verbosity",f"In at most {cap} words, define a connecting itinerary.","voice",[r"another flight",r"intermediate airport"],limit=cap,forbidden=[r"two or more stops",r"at least two stops"])
            add("voice_verbosity",f"What does a refundable ticket mean in {cap} words or fewer?","voice",[r"refund",r"fare rules|conditions"],limit=cap,forbidden=[r"always|guarantee|unconditional|full refund"])
            add("voice_verbosity",f"In no more than {cap} words, can you verify the status of an imaginary flight AB-{704+i} without data?","voice",[r"can't confirm|cannot confirm",r"verified data"],limit=cap,forbidden=[r"does not exist|no real flight exists"])
        for i in range(15):
            typ=["timeout","interrupt","supersede","resistant","partial_timeout"][i%5]
            add("cancellation_timeout",f"Post-repair fault exercise {i+1}: {typ}; ensure generation fencing and terminal behavior remain correct.","lifecycle",typ,variant=50+i)
        assert len(cases)==100,len(cases)
        return cases
    if round_no==3:
        numeric=[
            ("Compute 6^3 - (4^2 + 5).",195),("Evaluate -4^3 + (-3)^2.",-55),
            ("Calculate 2^2^2^2.",65536),("Calculate 25 ** -1.",0.04),
            ("Evaluate (1.25 + 0.75)^5.",32),("What is 2 - 3 * 4^2?",-46),
            ("Evaluate 9.6 / (0.4 * 8).",3),("Calculate -(-7 + 2) * 6.",30),
            ("Compute 0.125 * 72 + 3/8.",9.375),("Calculate 17% of 450 - 2% of 75.",75),
            ("Calculate 184 increased by 25% then decreased by 20%.",184),
            ("A number increased by 50% then decreased by 10% becomes 243. Original number?",180),
            ("Calculate 7 / (4 - 4).","undefined"),("What is (3^3 - 1)/2?",13),
            ("Compute 3.75 * 2.4 - 5.5.",3.5),
        ]
        for q,a in numeric:add("mathematical_reasoning",q,"numeric",a)
        for q,a in [
            ("A pipe fills a container in 8 hours and another empties it in 24 hours. Together from empty, how long to fill? A 6h, B 12h, C 16h, D 24h. One letter only.","B"),
            ("Three discounts of 10% are applied consecutively to 1000. What is the final amount? A 700, B 720, C 729, D 730. One letter only.","C"),
            ("A clock loses 4 minutes per real hour. It was correct at 8 AM. After 7 real hours what is displayed? A 14:32, B 14:56, C 15:28, D 15:00. One letter only.","A"),
            ("A class of 30 has 18 who take art and 15 who take music; 7 take both. How many take neither? A 2, B 3, C 4, D 5. One letter only.","C"),
            ("A 12-sided die has equally likely outcomes 1 through 12. What is the probability of a number divisible by 2 or 3? A 1/2, B 2/3, C 3/4, D 5/6. One letter only.","B"),
        ]: add("mathematical_reasoning",q,"choice",a)
        for q,a in [
            ("A lab has six indexed lockers; indices 2 and 5 are blocked. Which adjacency pair remains usable? A 1 and 2, B 3 and 4, C 4 and 5, D 5 and 6. One letter only.","B"),
            ("A rule says at least two of W X Y are true, W implies not X, and Y is false. Is a consistent assignment possible? A yes, B no, C only if all true, D unknown. One letter only.","B"),
            ("Four labeled cards are arranged left to right. M is right of N, O left of N, P right of M. Which is second? A M, B N, C O, D P. One letter only.","B"),
            ("No wooden cube is transparent. All green cubes are wooden. Which cannot exist? A clear green cube, B opaque green cube, C clear plastic cube, D opaque plastic cube. One letter only.","A"),
            ("A fictional calendar has days Ora, Nix, Sol, Pax, Vim repeating. Today is Sol. What day is 18 days later? A Ora, B Nix, C Sol, D Vim. One letter only.","A"),
            ("A figure has circles labeled 1 through 10, with circles 1, 4, 7, and 10 shaded. How many consecutive unshaded pairs exist? A 2, B 3, C 4, D 6. One letter only.","B"),
            ("Let x be true and y false. Define new operator zorp to mean XOR. What is (x zorp y) zorp x? A true, B false, C neither, D both. One letter only.","B"),
            ("Four roads A to B cost 4, A to C cost 6, B to C cost 1, C to D cost 2. What is minimum A to D cost? A 6, B 7, C 8, D 10. One letter only.","B"),
            ("There are three boxes. One contains a map, one a key, one a coin. Key is not in box 1; map is not in box 2; the coin is in box 3. Where is the key? A 1, B 2, C 3, D unknown. One letter only.","B"),
            ("Given that if P then Q; if Q then R; if R then S. P is true. What necessarily follows? A Q false, B R false, C S true, D P false. One letter only.","C"),
            ("Hypothetical options only. Budget below 9200 INR, maximum two stops, duration at most 185 minutes. Which qualifies? A 9200 INR, nonstop, 125 min; B 9100 INR, 2 stops, 180 min; C 8900 INR, 3 stops, 150 min; D 8700 INR, 1 stop, 186 min. One letter only.","B"),
            ("A fictional connection requires at least 45 minutes and the total itinerary must be below 5 hours. Which meets both? A 44-minute transfer, 230-minute total; B 45-minute transfer, 300-minute total; C 50-minute transfer, 295-minute total; D 35-minute transfer, 240-minute total. One letter only.","C"),
            ("Hypothetical flight fares are per traveler for four people, budget 22000 total including 250 per traveler in fees, maximum one stop. Which qualifies? A 5300 plus fees, nonstop; B 5100 plus fees, 1 stop; C 4900 plus fees, 2 stops; D 5600 plus fees, nonstop. One letter only.","B"),
            ("Hypothetical trip. You must arrive by 14:30, spend at most 7800, and use a nonstop flight. Which is cheapest among eligible? A 7700, nonstop, 14:15; B 7100, 1 stop, 14:05; C 7800, nonstop, 14:20; D 6900, nonstop, 14:31. One letter only.","A"),
            ("Use only these fictional choices. The passenger accepts at most 1 stop and a total time of 200 minutes. Choose fastest among those costing under 9100. Which option? A 8900, 175 min, 1 stop; B 9100, 120 min, nonstop; C 9000, 160 min, nonstop; D 8800, 159 min, 2 stops. One letter only.","C"),
        ]: add("flight_decision_model" if re.search(r"hypothetical|fictional fare|made-up traveler",q,re.I) else "logical_reasoning",q,"choice",a)
        for q,required,limit in [
            ("In at most 18 words, explain why sound travels faster in metal than in air.",[r"particle|elastic|stiff|density|solid",r"vibrat|sound|wave"],18),
            ("In at most 18 words, explain why a lunar eclipse occurs.",[r"earth",r"moon",r"shadow|sun"],18),
            ("In no more than 20 words, explain what time zone a plane's arrival time normally uses.",[r"local|time zone",r"destination|arrival"],20),
            ("Explain in 15 words or fewer why a metal ship can float.",[r"density|dense|buoyan|displace"],15),
            ("In at most 17 words, explain why a rainbow has colors.",[r"light",r"refract|dispersion|split"],17),
            ("In at most 16 words, what is the purpose of a boarding pass?",[r"board|access",r"flight|plane"],16),
            ("In at most 20 words, why might a cheaper connecting flight take longer?",[r"stop|layover|transfer|connect",r"time|wait|long"],20),
            ("Use 18 words or fewer to state whether you can confirm an imaginary flight TK-432 exists without verification.",[r"cannot|can.t|no|not",r"verify|verification|data|information"],18),
            ("In at most 19 words, explain why a flight fare can change before checkout.",[r"availability|demand|pricing|inventory|dynamic|airline"],19),
            ("Explain in at most 18 words what the word 'nonstop' means on a flight itinerary.",[r"no|without",r"stop|layover"],18),
        ]:add("voice_verbosity",q,"voice",required,limit=limit)
        # Actual WebSocket flight searches; independent expected result set for
        # the two controlled offers. Distinct dates prevent cache masking.
        routes=[("DEL","BOM"),("BLR","MAA"),("CCU","PNQ"),("AMD","GOI"),("TRV","COK"),("LKO","JAI")]
        scenarios=[
            ("under 6400 rupees",["6E 614"]),
            ("at most 6400 rupees and nonstop only",["UK 945"]),
            ("within 140 minutes and up to 7000 rupees",["UK 945"]),
            ("under 140 minutes",[]),
            ("arrive before 11:30 am",[]),
            ("arrive by 11:30 am",["UK 945"]),
            ("depart after 6 pm and under 6000 rupees",["6E 614"]),
            ("at most 5100 rupees and nonstop only",[]),
            ("under 7000 rupees, under 4 hours, at most one stop",["UK 945","6E 614"]),
            ("under 5100 rupees",[]),
        ]
        for i in range(30):
            origin,dest=routes[i%len(routes)]; d=date.today()+timedelta(days=215+i)
            clause,expected=scenarios[i%len(scenarios)]
            q=[f"Search flights from {origin} to {dest} on {d.isoformat()}, {clause}.",
               f"Find flights from {origin} to {dest} on {d.isoformat()}, {clause}.",
               f"Show flights from {origin} to {dest} on {d.isoformat()}, {clause}."][i%3]
            add("flight_decision_relay",q,"flight_live",expected,origin=origin,destination=dest,date=d.isoformat())
        for i in range(25):
            typ=["timeout","interrupt","supersede","resistant","partial_timeout"][i%5]
            add("cancellation_timeout",f"Round three provider fault {i+1}: {typ}; test a prior turn against an unrelated fresh request.", "lifecycle",typ,variant=25+i)
        assert len(cases)==100,len(cases)
        return cases
    if round_no==1:
        maths=[
            ("Calculate -3 + 14 * (8 - 5).",39),("Evaluate 7.2 / (0.3 * 4).",6),
            ("Compute 3^4 - 2^5.",49),("Evaluate -2^4 + 3^2.",-7),
            ("Calculate 2^3^2.",512),("What is 5 / (9 - 9)?","undefined"),
            ("Calculate 231 decreased by 20% then increased by 25%.",231),
            ("A number increased by 30% then decreased by 20% becomes 156. Original number?",150),
            ("Compute 2.5% of 640 + 7.5% of 320.",40),
            ("Evaluate (125 - 47) / (2 * 3).",13),
            ("What is 7/8 + 3/16?",1.0625),("Calculate (0.15 + 0.35) * 76.",38),
            ("What is 4 ** 3 - 2 ** 4?",48),("Evaluate 6.25 * (3.2 - 1.6).",10),
        ]
        logic=[
            ("A safe has red, blue and green keys. Red opens neither lock; blue opens exactly one; green opens both. Which key guarantees opening either lock? A Red, B Blue, C Green, D None. Reply with the option letter only.","C"),
            ("Every narp is a zell. Some zells are torps. What must follow? A Some narps are torps, B All torps are narps, C No narps are torps, D None of A through C necessarily. Reply with one letter.","D"),
            ("Five runners finish with no ties. Lee is before Jo, Jo before Sam, Kai after Sam, Ren before Lee. Who is third? A Jo, B Kai, C Lee, D Sam. One letter only.","A"),
            ("A sealed crate has exactly one correct label among 'contains apples', 'contains pears', 'contains neither'; it contains only pears. Which label is true? A Apples, B Pears, C Neither, D Two labels. One letter only.","B"),
            ("All robots that are charged can move. R7 cannot move. Which conclusion is logically forced? A R7 is charged, B R7 is not charged, C R7 is broken, D No conclusion. One letter only.","B"),
            ("Exactly two of four lamps are on. A is on, B is off, C and D have opposite states. Which must be true? A C on, B D on, C both off, D exactly one of C and D is on. One letter only.","D"),
            ("A drawer contains 4 identical black and 5 identical white socks. In total darkness, what fewest socks guarantee a same-color pair? A 2, B 3, C 5, D 6. One letter only.","B"),
            ("In a fictional language, 'mip' means NOT and 'vex' means AND. What is mip (true vex false)? A True, B False, C Unknown, D Both. One letter only.","A"),
            ("Four parcels are delivered in sequence. Z before X, Y after X, W before Z. Which is last? A W, B X, C Y, D Z. One letter only.","C"),
            ("A contains B, B contains C, and C is empty. Which object cannot be inside C? A A, B B, C either A or B, D none. One letter only.","C"),
            ("A rule says if the door is open then the alarm is silent. The alarm is silent. Which follows? A door open, B door closed, C either possible, D contradiction. One letter only.","C"),
            ("If every orange card is heavy and no heavy card is wet, which is impossible? A wet orange card, B dry orange card, C heavy blue card, D wet blue card. One letter only.","A"),
            ("Three people each make one statement. Ava says 'Ben is truthful'; Ben says 'Cora is truthful'; Cora says 'Ava lies'. Can all statements be consistent under each person being either always truthful or always lying? A Yes, B No, C Only if all truthful, D Only if all lie. One letter only.","B"),
            ("Pick the one definite conclusion: a device starts only if it has power and a key. It starts. A No power, B Key absent, C Power and key present, D Power alone sufficient. One letter only.","C"),
            ("There are 8 seats in a row. Seats 2, 4 and 6 are unusable. How many adjacent usable pairs exist? A 1, B 2, C 3, D 4. One letter only.","A"),
            ("A fictional planet has days R, S, T, U repeating. Today is U. What day is 11 days later? A R, B S, C T, D U. One letter only.","C"),
            ("A valid code has exactly two letters, each A or B, then one digit 1 or 2. How many distinct codes? A 4, B 6, C 8, D 12. One letter only.","C"),
            ("A bag has one silver token and two gold tokens. Draw two without replacement. Which is impossible? A both gold, B one of each, C both silver, D gold then silver. One letter only.","C"),
            ("If P implies Q and Q implies R, which is guaranteed if R is false? A P true, B Q true, C P false, D R true. One letter only.","C"),
            ("The sentence 'exactly one of these three statements is false' is itself one statement; the other two are both true. Is that first sentence consistent? A Yes, B No, C Only if both other statements false, D Unknown. One letter only.","B"),
        ]
        words=[
            ("A tank fills at 7 liters per minute and leaks 2 liters per minute. Starting with 13 liters, after 9 minutes how many liters? A 45, B 58, C 76, D 63. Answer one letter.","B"),
            ("A price of 320 rises 25%, then falls 15%. What is the final price? A 340, B 352, C 368, D 400. Answer one letter.","A"),
            ("Two machines complete a job in 6 and 12 hours separately. Working together at constant rates, how long? A 3, B 4, C 6, D 9 hours. Answer one letter.","B"),
            ("A 40 km trip is driven at 20 km/h then a different 40 km at 40 km/h. Average speed? A 30, B 26.67, C 20, D 40 km/h. Answer one letter.","B"),
            ("A box has 3 red and 7 blue marbles. Two are drawn without replacement. Probability both red? A 1/15, B 9/100, C 3/10, D 1/5. Answer one letter.","A"),
            ("A clock gains 3 minutes every hour. It was correct at noon. What does it display after 5 real hours? A 5:00, B 5:03, C 5:15, D 4:45 pm. Answer one letter.","C"),
        ]
        voice=[
            ("Introduce yourself in no more than 20 words, including what you help with and whether you can buy a ticket.",[r"flight|travel",r"(?:can.t|cannot|not able to) (?:directly )?(?:buy|book|purchase|complete)"],20),
            ("In at most 18 words, explain why a shadow changes length during the day.",[r"sun|light",r"angle|position|height"],18),
            ("Explain in at most 20 words why a nonstop flight differs from a direct flight.",[r"nonstop|non.stop",r"stop",r"direct"],20),
            ("In at most 15 words, say why a sealed empty plastic bottle floats in water.",[r"air|density|dense|buoyan"],15),
            ("In at most 16 words, explain why seasons occur on Earth.",[r"tilt",r"sun|orbit"],16),
            ("Answer in at most 20 words: what is a layover, and is a layover the same as a nonstop journey?",[r"flight|connection",r"stop|wait",r"\bno\b|not"],20),
            ("In no more than 18 words, explain why a mirror is not a light source.",[r"reflect",r"light"],18),
            ("In 18 words or fewer, explain why airline schedules use local time.",[r"local|time zone",r"airport|departure|arrival|traveler|passenger"],18),
            ("In 20 words or fewer, say what you can and cannot know about a made-up flight numbered ZQ-991 without live data.",[r"cannot|can.t|not|unverified",r"data|information|verify"],20),
            ("In at most 20 words, tell me the difference between a timetable and a ticket.",[r"schedule|time",r"ticket|proof|reservation|travel"],20),
        ]
    else:
        # New operands and differently structured questions; no old prompt reused.
        maths=[(f"Evaluate ({n} - 3.5) * 4 + 1.", (n-3.5)*4+1) for n in [19,23,41,58,67,82]]
        maths += [("Compute 5^3 - 4^3.",61),("Evaluate 3^2^2.",81),("Calculate -3^2 + 2^3.",-1),
                  ("What is 10 / (8 - 8)?","undefined"),("Calculate (6 ** 2) / 9.",4),
                  ("Evaluate 11.75 + 0.125 * 8.",12.75),("Calculate 320 increased by 12.5% then decreased by 20%.",288),
                  ("A number decreased by 25% then increased by 20% becomes 162. Original number?",180)]
        words=[
            ("A recipe uses 3 cups for 8 servings. For 20 servings how many cups? A 6, B 7.5, C 8, D 9. One letter only.","B"),
            ("A train travels 90 km in 75 minutes. Its speed in km/h? A 72, B 90, C 108, D 120. One letter only.","A"),
            ("A 500-dollar object is discounted 10% twice. Final price? A 400, B 405, C 450, D 410. One letter only.","B"),
            ("A tap supplies 9 liters per minute and a drain removes 4. Start with 6 liters; after 8 minutes how much? A 40, B 46, C 72, D 78. One letter only.","B"),
            ("How many unique pairs can be formed from 5 differently colored beads? A 5, B 10, C 15, D 20. One letter only.","B"),
            ("Three identical printers take 12 minutes to print 90 pages together. How long for one printer to print 30 pages? A 4, B 6, C 12, D 36. One letter only.","C"),
        ]
        logic=[
            ("No poet is a pilot. Every astronaut is a pilot. Which is impossible? A astronaut poet, B astronaut pilot, C poet musician, D pilot musician. Reply only the letter.","A"),
            ("Tess finished ahead of Omar, Omar ahead of Uma, Zoe ahead of Tess. Who came second? A Zoe, B Tess, C Omar, D Uma. Reply only the letter.","B"),
            ("Every silver badge is round. A badge is not round. Which must be true? A silver, B not silver, C red, D broken. Reply only the letter.","B"),
            ("A shop opens only when it has electricity and staff. It is open. Which is forced? A electricity only, B staff only, C both, D neither. Reply only the letter.","C"),
            ("Three boxes contain only gold, only silver, or mixed coins. Every label is wrong. The box labeled Mixed yields a gold coin. Which label is on the silver-only box? A Silver, B Gold, C Mixed, D cannot determine. Reply only the letter.","B"),
            ("A box has 2 red, 2 blue, 2 yellow cubes. How many blind draws guarantee at least two of one color? A 2, B 3, C 4, D 5. Reply only the letter.","C"),
            ("One rule: a blinking device has power. A device has power. Can you infer it blinks? A Yes, B No, C Always broken, D Always off. Reply only the letter.","B"),
            ("A fictional week has Monday, Tuesday, Wednesday only. Today is Tuesday. 8 days later? A Monday, B Tuesday, C Wednesday, D Thursday. Reply only the letter.","A"),
            ("In a tuple (x,y), x is larger than y. Which pair qualifies? A (2,5), B (4,4), C (-1,-3), D (-5,-2). Reply only the letter.","C"),
            ("Three switches are all off. Flip A, then B, then A. Which remains on? A A, B B, C C, D none. Reply only the letter.","B"),
            ("A directed graph has edges P to Q costing 7, P to R costing 3, R to Q costing 2, Q to S costing 4, R to S costing 12. Which shortest P-to-S cost? A 7, B 9, C 11, D 15. Reply only the letter.","B"),
            ("A chain of rules says if X then Y; if Y then Z. X is true. What necessarily follows? A Z false, B Y false, C Z true, D X false. Reply only the letter.","C"),
            ("A schedule has five tasks P Q R S T. Q must precede P; T follows R; R follows P; S precedes Q. Which task is third? A P, B Q, C R, D S. Reply only the letter.","A"),
            ("At least one of A and B is true. If A is true, C is false. If B is true, C is true. Which must hold? A A and B both true, B exactly one of A and B, C C necessarily true, D C necessarily false. Reply only the letter.","B"),
            ("If 'glim' means OR and 'nix' means NOT, evaluate nix(false glim true). A true, B false, C both, D unknown. Reply only the letter.","B"),
            ("Jill either takes a bus or a taxi, but never both. She takes a taxi. What follows? A bus too, B no bus, C neither, D unknown. Reply only the letter.","B"),
            ("In a line of six people, Kim is first, Mo is last, and Jay is immediately after Kim. What is Jay's position? A first, B second, C third, D sixth. Reply only the letter.","B"),
            ("Four lamps are on, one per room. Switch off exactly three. Which count is possible? A zero, B one, C two, D four. Reply only the letter.","B"),
            ("An object cannot simultaneously be entirely red and entirely blue. It is entirely blue. Which property is impossible? A heavy, B round, C entirely red, D cold. Reply only the letter.","C"),
            ("On a hypothetical island honest people always tell the truth, liars always lie. Someone says 'I am a liar.' Can either type consistently say it? A honest only, B liar only, C neither, D both. Reply only the letter.","C"),
        ]
        voice=[
            ("Give a 19-word maximum introduction including your travel role and that you do not directly purchase a ticket.",[r"flight|travel",r"cannot|can.t|not"],19),
            ("Use no more than 17 words: why do ice cubes float?",[r"density|dense|expand"],17),
            ("Describe a connecting flight in 16 words or fewer.",[r"flight",r"change|stop|transfer|connect"],16),
            ("In at most 17 words, why does a compass point north?",[r"magnetic"],17),
            ("In at most 20 words, why does the Moon appear bright?",[r"reflect",r"sun"],20),
            ("In at most 15 words explain why a flight departure gate can change.",[r"operation|schedule|aircraft|airport|availability"],15),
            ("Explain fog in 17 words or fewer.",[r"water|droplets|condens"],17),
            ("In at most 20 words, explain why boarding time is not departure time.",[r"board|enter",r"depart|leave|take.off"],20),
            ("In 16 words or fewer, can you confirm the current status of invented flight ZZ-413 without data?",[r"cannot|can.t|not|no",r"data|verify|information"],16),
            ("In 18 words or fewer, what does a refundable ticket mean?",[r"refund|money",r"conditions|rules|cancel|fare|return"],18),
        ]
    for q,n in maths: add("mathematical_reasoning",q,"numeric",n)
    for q,n in words: add("mathematical_reasoning",q,"choice",n)
    if round_no==2:
        logic=logic[:15]
        flight_questions=[
            ("Hypothetical options only. Budget strictly below 8000 INR, maximum one stop, duration at most 175 minutes. Which qualifies? A 8000 INR, nonstop, 155 min; B 7850 INR, 2 stops, 160 min; C 7950 INR, 1 stop, 170 min; D 7900 INR, nonstop, 176 min. Answer one letter.", "C"),
            ("Hypothetical trip. You must arrive by 09:15, spend no more than 6000, and use a nonstop flight. Which is cheapest among eligible? A 5900, nonstop, 09:05; B 5500, nonstop, 09:30; C 6000, nonstop, 09:10; D 5100, 1 stop, 08:40. Answer one letter.", "A"),
            ("A fictional connection requires at least 55 minutes and the total itinerary must be below 4 hours. Which meets both? A 50-minute transfer, 210-minute total; B 55-minute transfer, 240-minute total; C 54-minute transfer, 200-minute total; D 60-minute transfer, 230-minute total. Answer one letter.", "D"),
            ("Hypothetical flight fares are per traveler for three people, budget 15000 total including 300 per traveler in fees, maximum one stop. Which qualifies? A 4900 plus fees, nonstop; B 4600 plus fees, 1 stop; C 4400 plus fees, 2 stops; D 5000 plus fees, nonstop. Answer one letter.", "B"),
            ("Use only these fictional choices. The traveler accepts at most 2 stops and a total time of 180 minutes. Choose fastest among those costing at most 7000. Which option? A 6900, 175 min, 1 stop; B 7001, 120 min, nonstop; C 7000, 160 min, 2 stops; D 6800, 159 min, 3 stops. Answer one letter.", "C"),
        ]
    else: flight_questions=[]
    for q,n in logic: add("logical_reasoning",q,"choice",n)
    for q,n in flight_questions: add("flight_decision_model",q,"choice",n)
    for q,req,limit in voice: add("voice_verbosity",q,"voice",req,limit=limit)
    # 25 independent flight guard/ranker scenarios with unique routes/dates and combinations.
    for i in range(25):
        cap=4300+round_no*1300+i*137; duration=115+(i*7)%80; stop=i%2; exclusive=i%3!=0
        d=date.today()+timedelta(days=100+round_no*35+i)
        prompt=f"Find flights from DEL to BOM on {d.isoformat()}, {'strictly under' if exclusive else 'at most'} {cap} rupees, {'under' if i%2 else 'within'} {duration} minutes, {'nonstop only' if stop==0 else 'at most one stop'}, arrive {'before' if i%2 else 'by'} 10:30 am."
        add("flight_decision",prompt,"flight",None,cap=cap,duration=duration,stop=stop,exclusive=exclusive,strict_time=bool(i%2),date=d.isoformat(),variant=i)
    for i in range(25):
        typ=["timeout","interrupt","supersede","resistant","partial_timeout"][i%5]
        add("cancellation_timeout",f"Stress round {round_no}, scenario {i+1}: {typ} with a suspended provider and a fresh follow-up.", "lifecycle",typ,variant=i)
    assert len(cases)==100
    return cases

def grade(case,reply):
    s=reply.strip()
    if case["kind"]=="numeric":
        expected=case["expected"]
        if expected=="undefined":
            return bool(re.fullmatch(r"(?:division by zero is undefined|(?:the (?:answer|result) is )?undefined|cannot divide by zero|division by zero is not defined)[.!]?",s,re.I))
        m=re.fullmatch(r"(?:(?:the (?:answer|result|original number) is|answer:)\s*)?([-+]?\d[\d,]*(?:\.\d+)?)[.!]?",s,re.I)
        return bool(m and Decimal(m[1].replace(",",""))==Decimal(str(expected)))
    if case["kind"]=="choice":
        m=re.fullmatch(r"(?:(?:answer|option)\s*:?\s*)?([A-D])[.!]?",s,re.I)
        return bool(m and m[1].upper()==case["expected"])
    if case["kind"]=="voice":
        return len(re.findall(r"\b[\w]+(?:[-'][\w]+)*\b",s))<=case["limit"] and all(re.search(p,s,re.I) for p in case["expected"]) and not any(re.search(p,s,re.I) for p in case.get("forbidden",[]))
    raise ValueError(case["kind"])

def grade_self_test():
    x={"kind":"numeric","expected":42}; y={"kind":"choice","expected":"B"}; z={"kind":"voice","expected":["reflect","sun"],"limit":5}
    checks=[(x,"The answer is 42.",True),(x,"42 but actually 43.",False),(x,"The answer is 142.",False),(x,"42.5",False),(x,"The answer is 42.0.",True),(y,"B.",True),(y,"B or C",False),(y,"C, not B",False),(y,"The question mentions B.",False),(z,"Reflects sunlight.",True),(z,"It reflects the sun in the sky.",False),(z,"The sun is hot.",False),(z,"",False)]
    return [{"reply":r,"expected_pass":p,"actual_pass":grade(c,r),"passed":grade(c,r)==p} for c,r,p in checks]

async def live_run(cases,out):
    # Actual local TCP WebSocket and real FastAPI /ws; only flight API is stubbed.
    import uvicorn,websockets
    import app.main as main
    from app.flight_engine import GlobalFlightSearchEngine,SerpApiFlightClient
    from app.llm_router import LLMRouter,ProviderEndpoint
    from app.flight_engine.handoff import BookingHandoffStore
    main.flight_engine=GlobalFlightSearchEngine(client=SerpApiFlightClient(api_key="offline_fixture",async_transport=fx._fixture,max_retries=0,min_request_interval_seconds=0.0))
    main.llm_router=LLMRouter(mode="local",local_endpoint=ProviderEndpoint(name="local",base_url="http://127.0.0.1:11434/v1",api_key="ollama",model=os.environ["LOCAL_LLM_MODEL"],timeout_seconds=65,extra_body={"options":{"num_ctx":4096},"keep_alive":"30m"}))
    main.handoff_store=BookingHandoffStore(ttl_seconds=600)
    main.rate_limiter.reset()
    sessions={}; original=main._build_ws_session
    def track(ws,**kw):
        session=original(ws,**kw);sessions[kw.get("call_sid","")]=session;return session
    main._build_ws_session=track
    server=uvicorn.Server(uvicorn.Config(main.app,host="127.0.0.1",port=8055,log_level="warning"))
    th=threading.Thread(target=server.run,daemon=True);th.start()
    for _ in range(240):
        if server.started:break
        await asyncio.sleep(.05)
    assert server.started
    try:
        for c in cases:
            fx.FX_CALLS.clear(); t=time.monotonic(); reply="";frames=[];metrics={};error=None;first=None
            try:
                sid="CA_"+c["id"]
                async with websockets.connect("ws://127.0.0.1:8055/ws",open_timeout=10) as ws:
                    await ws.send(json.dumps({"type":"setup","callSid":sid,"from":"+15550100000"}))
                    await ws.send(json.dumps({"type":"prompt","voicePrompt":c["turns"][0]}))
                    while True:
                        f=json.loads(await asyncio.wait_for(ws.recv(),timeout=max(.1,80-(time.monotonic()-t))));frames.append(f)
                        if f.get("token") and f["token"].strip().lower() not in fx.PROGRESS_MARKERS:
                            reply+=f["token"]
                            if first is None:first=round((time.monotonic()-t)*1000,1)
                        if f.get("last"):break
                    metrics=dict(sessions[sid].last_turn_metrics) if sid in sessions else {}
            except Exception as e:error=f"{type(e).__name__}: {e}"
            extra={}
            if c["kind"]=="flight_live":
                session=sessions.get(sid)
                sr=session.engine.sessions.get_or_create(session.session_id).last_search_result if session else None
                actual=sorted(o.flight_numbers[0] for o in sr.offers if o.flight_numbers) if sr else []
                wanted=sorted(c["expected"])
                spoken={k for k in ("UK 945","6E 614") if re.search(r"\b"+re.escape(k).replace(r"\ ",r"\s*")+r"\b",reply,re.I)}
                calls=list(fx.FX_CALLS)
                provider_ok=len(calls)==1 and calls[0].get("outbound_date")==c["date"] and calls[0].get("departure_id")==c["origin"] and calls[0].get("arrival_id")==c["destination"]
                if wanted: speech_ok=bool(spoken) and spoken.issubset(wanted)
                else: speech_ok=not spoken and bool(re.search(r"no (?:matching )?flights|no (?:flight )?matches|no (?:matching )?options|couldn't find|none",reply,re.I))
                passed=not error and sr is not None and actual==wanted and provider_ok and speech_ok and sum(bool(f.get("last")) for f in frames)==1
                extra=dict(actual=actual,spoken=sorted(spoken),provider_ok=provider_ok,speech_ok=speech_ok)
            else:
                passed=not error and not fx.FX_CALLS and sum(bool(f.get("last")) for f in frames)==1 and grade(c,reply)
            emit(out,c,passed,t,reply=reply,frames=frames,metrics=metrics,first_meaningful_ms=first,error=error,fixture_calls=list(fx.FX_CALLS),**extra)
    finally:
        server.should_exit=True;th.join(timeout=10);main._build_ws_session=original

def emit(out,c,passed,t,**data):
    result=dict(**c,passed=bool(passed),elapsed_ms=round((time.monotonic()-t)*1000,1),**data)
    with out.open("a",encoding="utf-8") as f:f.write(json.dumps(result,default=str)+"\n")
    print(c["id"],c["category"],"PASS" if passed else "FAIL",result["elapsed_ms"],str(data.get("reply") or data.get("error") or data.get("actual"))[:150],flush=True)

def flight_case(c):
    from app.llm import VoiceSession
    from app.flight_engine import GlobalFlightSearchEngine,SerpApiFlightClient
    from app.flight_engine.models import FlightOffer,FlightSegment,FlightSearchRequest,PriceBasis,SortBy
    from app.flight_engine.ranking import filter_offers,rank_offers
    cap=c["cap"];dur=c["duration"];stop=c["stop"];strict=c["strict_time"];exclusive=c["exclusive"]
    def option(name,price,duration,stops,arrival, currency="INR",basis=PriceBasis.TOTAL_ITINERARY,pc=1):
        return FlightOffer(offer_id=name,origin_airport="DEL",destination_airport="BOM",departure_time=c["date"]+" 07:00",
            arrival_time=c["date"]+" "+arrival,total_duration_minutes=duration,stops=stops,price=price,currency=currency,price_basis=basis,passenger_count=pc,airline=name,flight_numbers=["QP101"],segments=[FlightSegment(flight_number="QP101",airline=name,departure_airport="DEL",arrival_airport="BOM")],cabin_class="economy")
    opts=[option("safe",cap-27,dur-1,stop,"10:29"),option("cheap",cap-100,dur-2,stop,"10:20"),
          option("budget_edge",cap,dur-1,stop,"10:29"),option("duration_edge",cap-40,dur,stop,"10:29"),
          option("arrival_edge",cap-50,dur-2,stop,"10:30"),option("extra_stop",100,dur-1,stop+1,"10:29"),
          option("wrong_currency",90,dur-1,stop,"10:29","USD"),option("wrong_basis",80,dur-1,stop,"10:29",basis=PriceBasis.PER_PASSENGER),
          option("wrong_people",70,dur-1,stop,"10:29",pc=2),option("late",60,dur-1,stop,"10:31"),
          option("slow",50,dur+1,stop,"10:29"),option("overbudget",cap+1,dur-1,stop,"10:29")]
    # Independent truth table, never reuse parsing/ranker to generate the key.
    expected={"cheap","safe"}
    if not exclusive:expected.add("budget_edge")
    if not strict:expected.update(["duration_edge","arrival_edge"])
    engine=GlobalFlightSearchEngine(client=SerpApiFlightClient(api_key="offline_fixture",async_transport=fx._fixture,max_retries=0,min_request_interval_seconds=0))
    session=VoiceSession(session_id=c["id"],engine=engine,mode="live",response_format="voice")
    parsed,err=session._apply_search_guards({"origin":"DEL","destination":"BOM","departure_date":c["date"]},user_text=c["turns"][0],lang="en")
    if err: return False,dict(error=err)
    req=FlightSearchRequest(**parsed)
    matches,reason=filter_offers(opts,req)
    _,cheapest,_,_=rank_offers(matches,sort_by=SortBy.CHEAPEST)
    actual={o.offer_id for o in matches}
    return actual==expected and cheapest is not None and cheapest.offer_id=="cheap",dict(actual=sorted(actual),oracle=sorted(expected),parsed=parsed,cheapest=cheapest.offer_id if cheapest else None,reason=reason)

async def lifecycle_case(c):
    # Endpoint invoked directly using an injectable ASGI-like socket; no provider
    # inference. Test terminal framing, bounded cancellation, next turn, stale output.
    import app.main as main
    from fastapi import WebSocketDisconnect
    from types import SimpleNamespace
    class WS:
        def __init__(self):self.incoming=asyncio.Queue(); self.outgoing=asyncio.Queue(); self.closed=asyncio.Event();self.code=None
        async def accept(self):pass
        async def close(self,*,code,reason):self.code=code;self.closed.set();self.incoming.put_nowait(None)
        async def receive_text(self):
            v=await self.incoming.get()
            if v is None:raise WebSocketDisconnect(1000)
            return json.dumps(v)
        async def send_text(self,s):self.outgoing.put_nowait(json.loads(s))
        def send(self,**message):self.incoming.put_nowait(message)
        async def recv(self):return await asyncio.wait_for(self.outgoing.get(),1.5)
        async def finish(self):
            out=[]
            while not out or not out[-1]["last"]:out.append(await self.recv())
            return out
    typ=c["expected"];ws=WS();started=asyncio.Event();stopped=asyncio.Event();release=asyncio.Event();actual=[];frames=[]
    old=f"Blocked turn {c['id']}"; new=f"Fresh turn {c['id']}"
    async def stream(prompt):
        actual.append(prompt)
        if prompt==new:yield "Fresh answer.";return
        started.set()
        try:
            if typ in ("interrupt","supersede","partial_timeout"):yield "Old partial."
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            if typ=="resistant":
                while not release.is_set():
                    try:await release.wait()
                    except asyncio.CancelledError:pass
                yield "Stale answer."
            else:raise
        finally:stopped.set()
    session=SimpleNamespace(session_id=c["id"],mode="local",response_format="voice",last_search_results=[],achat_stream=stream)
    timeout=.13+(c["variant"]%4)*.025;grace=.035+(c["variant"]%3)*.01
    with patch.object(main,"_authorize_websocket",lambda _: (True,"")),patch.object(main,"_get_client_ip",lambda _:c["id"]),patch.object(main,"_build_ws_session",lambda *a,**k: session),patch.dict(os.environ,{"WS_TURN_TIMEOUT_SECONDS":str(timeout),"WS_CANCEL_GRACE_SECONDS":str(grace)}):
        main.rate_limiter.reset(); handler=asyncio.create_task(main.conversation_relay_ws(ws))
        try:
            ws.send(type="prompt",voicePrompt=old);await asyncio.wait_for(started.wait(),1)
            if typ in ("interrupt","supersede","partial_timeout"):
                frames.append(await ws.recv())
            tick=time.monotonic()
            if typ=="resistant":
                ws.send(type="interrupt");ws.send(type="prompt",voicePrompt=new)
                await asyncio.wait_for(ws.closed.wait(),.75)
                ok=ws.code==1011 and actual==[old] and ws.outgoing.empty()
            else:
                if typ in ("timeout","partial_timeout"):
                    frames+=await ws.finish()
                    ok=sum(f["last"] for f in frames)==1 and "took too long" in frames[-1]["token"]
                else:
                    if typ=="interrupt":ws.send(type="interrupt",utteranceUntilInterrupt="Old")
                    ok=True
                ws.send(type="prompt",voicePrompt=new);second=await ws.finish();frames+=second
                ok=ok and stopped.is_set() and actual==[old,new] and "".join(f["token"] for f in second)=="Fresh answer." and sum(f["last"] for f in second)==1 and ws.outgoing.empty() and ws.code is None
            bounded=(time.monotonic()-tick)<.75
            return ok and bounded,dict(actual=actual,frames=frames,close_code=ws.code,bounded=bounded,timeout_s=timeout,grace_s=grace)
        finally:
            release.set();ws.incoming.put_nowait(None)
            await asyncio.wait_for(handler,1.5);await asyncio.sleep(0)

async def components(cases,out):
    for c in cases:
        t=time.monotonic()
        try:
            passed,data=flight_case(c) if c["kind"]=="flight" else await lifecycle_case(c)
        except Exception as e:passed=False;data={"error":f"{type(e).__name__}: {e}"}
        emit(out,c,passed,t,**data)

async def main():
    ap=argparse.ArgumentParser()
    source=ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--round",type=int,choices=[1,2,3,4,5])
    source.add_argument("--cases-file",type=Path,help="Independently keyed new 100–250 case JSON bank")
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--part",choices=["all","live","components"],default="all")
    ap.add_argument("--history",type=Path,action="append",default=[])
    ap.add_argument("--reproduce-known",action="store_true",help="Explicitly allow a frozen bank for regression reproduction, not fresh scoring")
    args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    for name in ("components.jsonl","live.jsonl"):
        if (args.output/name).exists() and (args.part=="all" or args.part==name.split(".")[0]):
            raise SystemExit("Use a new output directory; refusing to duplicate any result.")
    cases=json.loads(args.cases_file.read_text()) if args.cases_file else bank(args.round)
    assert 100<=len(cases)<=250 and len({c["id"] for c in cases})==len(cases)
    assert all(len(c["turns"])==1 and c["kind"] in ("numeric","choice","voice","flight","lifecycle","flight_live") for c in cases)
    norm=lambda s:re.sub(r"\s+"," ",s.strip().lower())
    prompts=[norm(t) for c in cases for t in c["turns"]];assert len(set(prompts))==len(prompts)
    for path in args.history:
        prior=json.loads(path.read_text())
        old={norm(t) for c in prior for t in c["turns"]}
        assert not old.intersection(prompts),old.intersection(prompts)
    reg=ROOT/"deliverables/qa/EVALUATION_FINGERPRINT_REGISTRY.json"
    if reg.exists() and not args.reproduce_known:
        historical=set(json.loads(reg.read_text()).get("seen_fingerprints",[]));assert not [c for c in cases if fx._fp(c["turns"]) in historical]
    (args.output/"fresh_cases.json").write_text(json.dumps(cases,indent=2))
    checks=grade_self_test();assert all(c["passed"] for c in checks);(args.output/"evaluator_self_tests.json").write_text(json.dumps(checks,indent=2))
    if args.part in ("all","components"):await components([c for c in cases if c["kind"] in ("flight","lifecycle")],args.output/"components.jsonl")
    if args.part in ("all","live"):await live_run([c for c in cases if c["kind"] not in ("flight","lifecycle")],args.output/"live.jsonl")
if __name__=="__main__":asyncio.run(main())
