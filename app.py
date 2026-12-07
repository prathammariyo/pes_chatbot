"""PESCE College Enquiry Chatbot - web server.  Run:  python app.py   then open http://127.0.0.1:5000"""
import csv
import html
import os
from collections import Counter

from flask import Flask, jsonify, render_template, request

from chatbot.engine import Engine, LOGS

app = Flask(__name__)
engine = Engine()          # trains the model once at start-up (takes ~1 second)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    message = (data.get("message") or "").strip()[:500]
    sid = str(data.get("session_id") or "anon")[:64]
    if not message:
        return jsonify({"reply": "Please type a question.", "intent": "empty", "confidence": 0, "suggestions": []})
    return jsonify(engine.respond(sid, message))


def _read(name):
    path = os.path.join(LOGS, name)
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


@app.route("/admin")
def admin():
    """Tiny analytics page: what do students ask, and what could the bot NOT answer?
    (No login - for a college demo only. Protect it before real deployment.)"""
    chats, missed = _read("chat_log.csv"), _read("unanswered.csv")
    top = Counter(r["intent"] for r in chats).most_common(10)
    rows = "".join(f"<tr><td>{html.escape(k)}</td><td>{v}</td></tr>" for k, v in top)
    miss = "".join(f"<li>{html.escape(r['message'])}</li>" for r in missed[-30:][::-1])
    return (
        "<body style='font-family:sans-serif;max-width:700px;margin:30px auto'>"
        f"<h2>PESCE Bot analytics</h2><p>Total questions: <b>{len(chats)}</b> | Unanswered: <b>{len(missed)}</b></p>"
        f"<h3>Top intents</h3><table border=1 cellpadding=6>{rows}</table>"
        f"<h3>Questions the bot could not answer (add these to intents.json!)</h3><ul>{miss}</ul></body>"
    )


if __name__ == "__main__":
    app.run(debug=False, port=5000)
