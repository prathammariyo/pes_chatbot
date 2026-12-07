"""Evaluate the chatbot. Run from project root:  python tests/test_bot.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chatbot.engine import Engine  # noqa: E402

# (message, expected intent)  - none of these exact sentences are in the training patterns
CASES = [
    ("hello there", "greeting"), ("hey", "greeting"), ("good morning bot", "greeting"),
    ("thank you very much", "thanks"), ("ok bye", "goodbye"),
    ("who made you", "bot_identity"),
    ("tell me about your college", "about_college"), ("when was pesce established", "about_college"),
    ("is pesce naac accredited", "accreditation"), ("which university are you affiliated to", "accreditation"),
    ("what courses are there", "courses_ug"), ("which branches do you have", "courses_ug"),
    ("do you offer mtech", "courses_pg"), ("which pg courses do you offer", "courses_pg"),
    ("how do i apply for admission", "admission_process"), ("what is the admission procedure", "admission_process"),
    ("kcet counselling details", "admission_process"),
    ("how much are the fees", "fees"), ("what is the fee for first year", "fees"),
    ("any scholarship for students", "scholarship"),
    ("how are placements", "placements"), ("what is the highest package", "placements"),
    ("which companies come for recruitment", "placements"),
    ("is there hostel", "hostel"), ("hostel facilities for girls", "hostel"),
    ("does the college have a library", "library"), ("canteen food", "canteen"),
    ("sports facilities", "sports"), ("is there a bus facility", "transport"),
    ("where is the college located", "location"), ("how to reach pesce", "location"),
    ("phone number of the college", "contact"), ("email address to contact", "contact"),
    ("academic calendar", "academics"), ("exam timetable", "academics"),
    ("do you have incubator", "research"), ("any workshops on python", "skill_programs"),
    ("latest news", "events"), ("tell me about alumni", "alumni"),
    ("which branch should i choose", "recommend_branch"),
    ("tell me about the cse department", "department_info"),
    # typos
    ("wat are the fess", "fees"), ("plasements detials", "placements"), ("hostle facilty", "hostel"),
    ("admision procces", "admission_process"), ("libary timings", "library"),
    ("whre is the colege", "location"), ("scolarship detials", "scholarship"),
]

RECS = [  # interest text -> expected top branch code
    ("I love coding and building apps", "cse"),
    ("I am interested in machine learning and neural networks", "aiml"),
    ("I like building robots and drones", "robotics"),
    ("I enjoy electric vehicles and solar energy", "eee"),
    ("I love cars and engines", "auto"),
    ("I like designing buildings and bridges", "civil"),
    ("I want to design chips and work in semiconductors", "vlsi"),
    ("I enjoy data analysis and statistics", "ds"),
    ("I like embedded systems and iot", "ece"),
]


def main():
    eng = Engine()
    ok = 0
    for i, (msg, exp) in enumerate(CASES):
        r = eng.respond(f"t{i}", msg)
        good = r["intent"] == exp
        ok += good
        if not good:
            print(f"FAIL  {msg!r:50} expected={exp:18} got={r['intent']} ({r['confidence']})")
    print(f"\nIntent accuracy: {ok}/{len(CASES)} = {100*ok/len(CASES):.1f}%")

    rok = 0
    for msg, exp in RECS:
        recs = eng.recommend(msg)
        top = recs[0][0]["code"] if recs else None
        rok += top == exp
        if top != exp:
            print(f"FAIL  recommender {msg!r}: expected={exp} got={top}")
    print(f"Branch Finder accuracy: {rok}/{len(RECS)}")

    # multi-turn follow-up memory
    s = "memo"
    print("\n--- follow-up demo ---")
    for m in ["tell me about the department", "ECE", "what about mechanical", "placements", "and for ise?"]:
        r = eng.respond(s, m)
        print(f"U: {m:35} -> {r['intent']:16} dept={r['dept']}")


if __name__ == "__main__":
    main()
