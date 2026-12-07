# PESCE College Enquiry Chatbot (NLP project, Python)

A chatbot for P.E.S. College of Engineering, Mandya (https://pesce.ac.in/). English only.

## Run it (3 commands)
```
pip install -r requirements.txt
python app.py
# open http://127.0.0.1:5000        (analytics page: /admin)
```
Evaluate accuracy: `python tests/test_bot.py`

## How it works (explain this in your viva)
User message -> **1. Normalise** (lowercase, remove punctuation) -> **2. Spell-correct** (difflib fuzzy matching against our own vocabulary, "plasements" -> "placements") -> **3. Synonym mapping + stemming** ("jobs", "salary", "package" -> placement) -> **4. Entity extraction** (finds department names like CSE, ECE, "data science") -> **5. Intent classification** (TF-IDF vectoriser with 1-2 word n-grams + Logistic Regression, blended with cosine similarity for a confidence score) -> **6. Dialogue manager** -> reply.

## Special features
1. **Branch Finder (unique)** - type interests in plain English ("I love coding and robots") and the bot ranks PESCE's branches with a match % and the reason. Uses TF-IDF vectors of each department's interest profile + cosine similarity.
2. **Follow-up memory** - "tell me about the department" -> "ECE" -> "what about mechanical?" -> "placements" -> "and for ISE?" works.
3. **Spelling correction** with frequency-aware tie-breaking.
4. **Confidence + "Did you mean"** fallback chips for unclear questions.
5. **Voice input** (English) via the browser speech API (Chrome/Edge).
6. **Unanswered-question log + /admin analytics** - shows what students ask and what the bot failed on, so you can improve it.

## Files
- `data/intents.json` - all questions (patterns) and answers. **Edit this to teach the bot new things.**
- `data/departments.json` - departments, aliases, links and Branch Finder interest profiles.
- `chatbot/engine.py` - the NLP code. `app.py` - Flask server. `templates/` + `static/` - web page.

## Notes
- Facts come from the public homepage and menu of pesce.ac.in. Fees, phone numbers, hostel and library details were not copied (the bot links to the official pages); fill them into `intents.json` after checking with the college.
- The accuracy test sentences are different from the training patterns, but written by the same person, so real-world accuracy will be lower. Add more patterns as `/admin` shows misses.
- `/admin` has no password; do not deploy publicly as is.
