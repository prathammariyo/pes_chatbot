"""PESCE Bot NLP engine.

Pipeline for every message:
  1. normalise      -> lowercase, strip punctuation
  2. spell-correct  -> fix typos using a vocabulary built from our own data
  3. synonyms/stem  -> "jobs", "salary", "placed" -> "placement" ...
  4. entity detect  -> which department did the user mention?
  5. classify       -> TF-IDF + Logistic Regression  (+ similarity score)
  6. dialogue       -> follow-up memory, Branch Finder mode, fallback
"""
import csv
import datetime
import difflib
import json
import os
import random
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
LOGS = os.path.join(BASE, "logs")

CONF_THRESHOLD = 0.30      # below this -> "I did not understand"
STOPWORDS = set(
    "a an the is are am to of in on at for and or do does can could would should "
    "will i me my we you your it this that please there be been".split()
)
# words with the same meaning for our domain are mapped to one word
SYNONYMS = {
    "job": "placement", "jobs": "placement", "salary": "placement", "package": "placement",
    "lpa": "placement", "recruiter": "placement", "recruiters": "placement",
    "placed": "placement", "placements": "placement", "companies": "placement",
    "cost": "fee", "tuition": "fee", "pay": "fee", "payment": "fee", "fees": "fee",
    "apply": "admission", "admit": "admission", "admissions": "admission",
    "enroll": "admission", "join": "admission", "kcet": "admission",
    "comedk": "admission", "ugcet": "admission",
    "dorm": "hostel", "dormitory": "hostel", "accommodation": "hostel", "mess": "hostel",
    "cafeteria": "canteen", "bus": "transport", "buses": "transport",
    "address": "location", "located": "location", "reach": "location",
    "phone": "contact", "email": "contact", "mail": "contact", "call": "contact",
    "branches": "branch", "streams": "branch", "courses": "course", "programs": "course",
    "programmes": "course", "program": "course",
    "scholarships": "scholarship", "hi": "hello", "hii": "hello", "hey": "hello",
    "thanks": "thank", "bye": "goodbye",
}


def normalize(text):
    text = text.lower().replace("&", " and ")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def stem(tok):
    """Tiny suffix stripper (no external NLP library needed)."""
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        tok = tok[:-1]
    if len(tok) > 6 and tok.endswith("ing"):
        tok = tok[:-3]
    elif len(tok) > 5 and tok.endswith("ed"):
        tok = tok[:-2]
    return tok


class Engine:
    def __init__(self):
        with open(os.path.join(DATA, "intents.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        with open(os.path.join(DATA, "departments.json"), encoding="utf-8") as f:
            self.depts = json.load(f)
        self.base_url = cfg["base_url"]
        self.intents = {i["tag"]: i for i in cfg["intents"]}
        self.sessions = {}
        self._build_vocab()
        self._train_classifier()
        self._build_recommender()
        os.makedirs(LOGS, exist_ok=True)

    # ------------------------------------------------------------------ setup
    def _build_vocab(self):
        words = set()
        self.freq = {}
        for it in self.intents.values():
            for p in it["patterns"]:
                for w in normalize(p).split():
                    self.freq[w] = self.freq.get(w, 0) + 1
                words.update(normalize(p).split())
        for d in self.depts:
            words.update(normalize(d["profile"]).split())
            for a in d["aliases"]:
                words.update(normalize(a).split())
        words.update(SYNONYMS.keys())
        self.vocab = sorted(w for w in words if len(w) > 2)
        # dept aliases, longest first so "cse ds" beats "cse"
        self.alias_list = sorted(
            [(normalize(a), d) for d in self.depts for a in d["aliases"]],
            key=lambda x: -len(x[0]),
        )

    def spell_correct(self, text):
        """Return (corrected_text, list_of_(wrong, right))."""
        out, changes = [], []
        known = set(self.vocab) | STOPWORDS
        for tok in normalize(text).split():
            if tok in known or len(tok) < 4 or tok.isdigit():
                out.append(tok)
                continue
            cands = difflib.get_close_matches(tok, self.vocab, n=4, cutoff=0.72)
            if cands:
                # break ties toward words that are common in our data (fess -> fees, not mess)
                best = max(cands, key=lambda w: difflib.SequenceMatcher(None, tok, w).ratio()
                           + 0.03 * np.log1p(self.freq.get(w, 0)))
                changes.append((tok, best))
                out.append(best)
            else:
                out.append(tok)
        return " ".join(out), changes

    def preprocess(self, text):
        """normalised text -> stemmed, synonym-mapped, stopword-free string."""
        toks = []
        for t in normalize(text).split():
            if t in STOPWORDS:
                continue
            t = SYNONYMS.get(t, t)
            toks.append(SYNONYMS.get(stem(t), stem(t)))
        return " ".join(toks)

    def _train_classifier(self):
        X, y = [], []
        for tag, it in self.intents.items():
            for p in it["patterns"]:
                X.append(self.preprocess(p))
                y.append(tag)
        self.pattern_text, self.pattern_tags = X, np.array(y)
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        M = self.vec.fit_transform(X)
        self.pattern_matrix = M
        self.clf = LogisticRegression(C=30, max_iter=2000)
        self.clf.fit(M, y)

    def _build_recommender(self):
        """Branch Finder: TF-IDF over each UG department's interest profile."""
        self.rec_depts = [d for d in self.depts if d["code"] not in ("mca", "mba", "mtech")]
        docs = [self.preprocess(d["profile"]) for d in self.rec_depts]
        self.rec_vec = TfidfVectorizer(sublinear_tf=True)
        self.rec_matrix = self.rec_vec.fit_transform(docs)
        self.rec_terms = set(self.rec_vec.vocabulary_)

    # --------------------------------------------------------------- analysis
    def detect_dept(self, text):
        t = " " + normalize(text) + " "
        for alias, d in self.alias_list:
            if f" {alias} " in t:
                return d
        return None

    def classify(self, text):
        proc = self.preprocess(text)
        if not proc:
            return "fallback", 0.0, []
        v = self.vec.transform([proc])
        proba = self.clf.predict_proba(v)[0]
        sims = cosine_similarity(v, self.pattern_matrix)[0]
        ranked = []
        for i, tag in enumerate(self.clf.classes_):
            best_sim = sims[self.pattern_tags == tag].max()
            ranked.append((tag, 0.5 * proba[i] + 0.5 * best_sim))
        ranked.sort(key=lambda x: -x[1])
        # sim-only score is more honest about "never seen this" than proba
        return ranked[0][0], float(ranked[0][1]), ranked[:3]

    def recommend(self, text, top=3):
        """Returns list of (dept, score, matched_words)."""
        proc = self.preprocess(text)
        v = self.rec_vec.transform([proc])
        if v.nnz == 0:
            return []
        scores = cosine_similarity(v, self.rec_matrix)[0]
        user_words = {}
        for t in normalize(text).split():
            user_words.setdefault(self.preprocess(t), t)
        res = []
        for i in np.argsort(-scores)[:top]:
            if scores[i] <= 0.02:
                continue
            d = self.rec_depts[i]
            prof = set(self.preprocess(d["profile"]).split())
            matched = [w for s, w in user_words.items() if s in prof and s]
            res.append((d, float(scores[i]), matched))
        return res

    # ---------------------------------------------------------------- dialogue
    def _state(self, sid):
        return self.sessions.setdefault(sid, {"last_intent": None, "dept": None, "awaiting": None, "turns": 0})

    def link(self, path):
        return self.base_url + path

    def _greeting_prefix(self):
        h = datetime.datetime.now().hour
        return "Good morning" if h < 12 else "Good afternoon" if h < 17 else "Good evening"

    def respond(self, sid, message):
        st = self._state(sid)
        st["turns"] += 1
        corrected, changes = self.spell_correct(message)
        dept = self.detect_dept(corrected)
        result = self._route(st, message, corrected, dept)
        result["corrected"] = corrected if changes else None
        result["changes"] = changes
        self._log(sid, message, result)
        return result

    def _route(self, st, raw, text, dept):
        low = normalize(text)

        # --- Branch Finder conversation mode --------------------------------
        if st["awaiting"] == "interests":
            if re.search(r"\b(cancel|stop|skip|never ?mind|exit|no)\b", low):
                st["awaiting"] = None
                return self._reply("Okay, cancelled. What else would you like to know?", "recommend_branch", 1.0,
                                   ["Courses offered", "Placements"])
            recs = self.recommend(text)
            if recs:
                st["awaiting"] = None
                return self._format_recs(recs)
            return self._reply(
                "I couldn't pick up any interests from that. Try words like *coding, robots, circuits, cars, buildings, "
                "business, data, AI, electric vehicles, chips*. (Or say *skip*.)", "recommend_branch", 0.5,
                ["I love coding and AI", "I like building robots", "I enjoy electronics"])

        intent, conf, ranked = self.classify(text)

        # --- follow-up handling:  "what about ECE?"  /  "and fees?" -------------
        follow = bool(re.match(r"^(and|what about|how about|also|ok and|then)\b", low))
        only_dept = dept is not None and len(low.split()) <= 4
        if st["last_intent"] and (follow or only_dept) and (conf < 0.55 or intent in ("department_info", "fallback")):
            if dept and st["last_intent"] in ("department_info", "placements", "fees", "admission_process"):
                intent, conf = st["last_intent"], max(conf, 0.6)
            elif follow and conf < CONF_THRESHOLD and st["last_intent"]:
                intent, conf = st["last_intent"], 0.5
        if dept is None and st["dept"] and intent in ("placements", "fees") and re.search(r"\b(there|that|this|same|it)\b", low):
            dept = st["dept"]   # pronoun reference to the department discussed earlier

        # --- direct interest statement:  "I love coding, which branch?" ------
        if intent == "recommend_branch" or (conf < 0.55 and re.search(r"\b(i like|i love|i enjoy|interested in|passion)\b", low)):
            recs = self.recommend(text)
            if recs:
                return self._format_recs(recs)
            if intent == "recommend_branch":
                st["awaiting"] = "interests"
                st["last_intent"] = "recommend_branch"
                return self._reply(
                    "Tell me what you enjoy, in your own words, and I'll rank PESCE's branches for you.\n\n"
                    "Example: *\"I love coding and AI\"* or *\"I like building robots and electronics\"*.",
                    "recommend_branch", conf,
                    ["I love coding and AI", "I like building robots", "I enjoy cars and engines", "I like designing buildings"])

        if conf < CONF_THRESHOLD or intent == "fallback":
            return self._fallback(ranked, st)

        it = self.intents[intent]
        st["last_intent"] = intent
        if dept:
            st["dept"] = dept

        # --- department aware answers -------------------------------------
        if intent == "department_info":
            if dept:
                return self._reply(
                    f"**{dept['name']}**\nSyllabus, faculty, labs and HOD details are on the department page:\n"
                    f"[{dept['name']} page]({self.link(dept['url'])})",
                    intent, conf, ["Placements", "Fee structure", "Branch Finder"], dept=dept["code"])
            return self._reply("Which department are you interested in?", intent, conf,
                               it["suggestions"])

        reply = random.choice(it["responses"])
        if dept and intent in ("placements", "fees", "admission_process"):
            reply += f"\n\nFor **{dept['name']}** specifically: [department page]({self.link(dept['url'])})"
        return self._reply(reply, intent, conf, it["suggestions"], dept=dept["code"] if dept else None)

    def _format_recs(self, recs):
        medals = ["🥇", "🥈", "🥉"]
        top = recs[0][1]
        lines = ["Based on your interests, here are the **best-matching branches at PESCE**:\n"]
        for i, (d, score, matched) in enumerate(recs):
            pct = int(round(100 * score / top)) if i else 100
            why = f" (because you mentioned *{', '.join(matched[:3])}*)" if matched else ""
            lines.append(f"{medals[i]} **{d['name']}** - match {pct}%{why}\n   [View department]({self.link(d['url'])})")
        lines.append("\nWant to refine it? Tell me more interests, or ask about placements/fees for any branch.")
        return self._reply("\n".join(lines), "recommend_branch", 0.95,
                           ["Placements", "Fee structure", "Admission process"], dept=recs[0][0]["code"])

    def _fallback(self, ranked, st):
        sugg = []
        for tag, sc in ranked[:2]:
            if tag in self.intents and sc > 0.12:
                sugg.append(self.intents[tag]["label"])
        msg = "Sorry, I didn't quite get that. "
        if sugg:
            msg += "Did you mean one of these?"
        else:
            msg += "I can help with admissions, courses, fees, placements, hostel, location and contact details."
        return self._reply(msg, "fallback", 0.0, sugg or ["Courses offered", "Admission process", "Placements", "Contact"])

    def _reply(self, text, intent, conf, suggestions, dept=None):
        return {"reply": text, "intent": intent, "confidence": round(float(conf), 2),
                "suggestions": suggestions, "dept": dept}

    # ----------------------------------------------------------------- logging
    def _log(self, sid, message, res):
        path = os.path.join(LOGS, "chat_log.csv")
        new = not os.path.exists(path)
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["time", "session", "message", "intent", "confidence"])
            w.writerow([datetime.datetime.now().isoformat(timespec="seconds"), sid[:8], message,
                        res["intent"], res["confidence"]])
        if res["intent"] == "fallback":
            p2 = os.path.join(LOGS, "unanswered.csv")
            new = not os.path.exists(p2)
            with open(p2, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["time", "message"])
                w.writerow([datetime.datetime.now().isoformat(timespec="seconds"), message])
