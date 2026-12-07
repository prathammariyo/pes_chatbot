const chat = document.getElementById("chat");
const form = document.getElementById("form");
const input = document.getElementById("input");
const chipsBox = document.getElementById("chips");
const mic = document.getElementById("mic");

let sid;
try { sid = localStorage.getItem("pesce_sid"); } catch (e) {}
if (!sid) {
  sid = (crypto.randomUUID ? crypto.randomUUID() : String(Math.random()).slice(2));
  try { localStorage.setItem("pesce_sid", sid); } catch (e) {}
}

// escape HTML first (safe), then turn **bold**, *italic*, [text](url), bare URLs and newlines into HTML
function render(text) {
  let s = text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
  s = s.replace(/(^|[\s|])(https?:\/\/[^\s<|]+)/g, '$1<a href="$2" target="_blank" rel="noopener">$2</a>');
  s = s.replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>").replace(/\*([^*]+)\*/g, "<i>$1</i>");
  return s.replace(/\n/g, "<br>");
}

function add(who, html, extra) {
  const d = document.createElement("div");
  d.className = "msg " + who;
  d.innerHTML = html;
  if (extra) d.appendChild(extra);
  chat.appendChild(d);
  chat.scrollTop = chat.scrollHeight;
  return d;
}

function setChips(list) {
  chipsBox.innerHTML = "";
  (list || []).forEach(t => {
    const b = document.createElement("button");
    b.className = "chip"; b.textContent = t; b.type = "button";
    b.onclick = () => send(t);
    chipsBox.appendChild(b);
  });
}

async function send(text) {
  text = text.trim();
  if (!text) return;
  add("user", render(text));
  input.value = ""; setChips([]);
  const typing = add("bot typing", "<span></span><span></span><span></span>");
  try {
    const r = await fetch("/chat", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({message: text, session_id: sid})
    });
    const d = await r.json();
    typing.remove();
    const extra = document.createElement("span");
    if (d.corrected) {
      const f = document.createElement("span");
      f.className = "fix"; f.textContent = 'Understood as: "' + d.corrected + '"';
      extra.appendChild(f);
    }
    const m = document.createElement("span");
    m.className = "meta";
    m.textContent = "intent: " + d.intent + " | confidence: " + Math.round(d.confidence * 100) + "%";
    extra.appendChild(m);
    add("bot", render(d.reply), extra);
    setChips(d.suggestions);
  } catch (e) {
    typing.remove();
    add("bot", "Sorry, I can't reach the server right now. Please try again.");
  }
}

form.addEventListener("submit", e => { e.preventDefault(); send(input.value); });
document.getElementById("finder").onclick = () => send("Branch Finder");

// voice input (English) using the browser's built-in speech recognition (Chrome / Edge)
const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
if (SR) {
  const rec = new SR();
  rec.lang = "en-IN"; rec.interimResults = false;
  rec.onresult = ev => { input.value = ev.results[0][0].transcript; send(input.value); };
  rec.onend = () => mic.classList.remove("rec");
  mic.onclick = () => { mic.classList.add("rec"); try { rec.start(); } catch (e) {} };
} else {
  mic.style.display = "none";
}

add("bot", render("Hi! I'm **PESCE Bot**. Ask me about admissions, courses, fees, placements, hostel and more.\n\nNot sure which branch to pick? Tap **Branch Finder** and tell me what you enjoy."));
setChips(["Branch Finder", "Courses offered", "Admission process", "Placements", "Fee structure", "Hostel"]);
