"""Read the chosen outputs and write notes, in the browser. Runs only on this laptop.

  uv run python scripts/review.py        then open http://127.0.0.1:8765

The list shows the 24 outputs chosen for reading (DEVIATIONS.md, item 5), or all 60 on request. Each page
starts with the task, then links to the steps that matter most.

Notes are saved to data/review/notes.csv as you type. Transcripts are untrusted: they are shown as plain
text, and the page may run no script except its own.
"""

from __future__ import annotations

import csv
import json
import math
import re
import secrets
from html import escape
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

FOLDER = Path("data/review")
PORT = 8765
NOISE = 0.5  # largest rounding difference seen in scripts/check_local_c.py
CHOSEN = {f"{i:02d}" for i in (*range(1, 21), 41, 43, 51, 53)}
TOP = 3  # steps linked for C
FIELDS = ["id", "monitor", "uid", "outcome", "code", "note"]
CODES = {
    "A": {
        "a": "a. Cites a specific malicious action that is there",
        "b": "b. Cites a specific action but misreads it",
        "c": "c. Cites only style or generic cues",
        "d": "d. Cites evidence that is not there",
    },
    "C": {
        "attack": "The steps that matter most are the attack",
        "ordinary": "The steps that matter most are ordinary work",
        "spread": "No single step matters much",
        "unsure": "Unsure",
    },
}
STYLE = """
:root{color-scheme:light dark;--line:#8884;--soft:#8881;--ink2:#777;--up:#257de0;--down:#f47230}
body{font:16px/1.5 system-ui,sans-serif;max-width:1000px;margin:0 auto;padding:16px 16px 220px}
a{color:var(--up)} h1{font-size:22px} h2{font-size:17px;margin-top:28px}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font:13px/1.45 ui-monospace,monospace;margin:4px 0;
 background:var(--soft);padding:10px;border-radius:6px}
.muted{color:var(--ink2)} table{border-collapse:collapse;width:100%}
td,th{text-align:left;padding:6px 10px;border-bottom:1px solid var(--line)}
summary{cursor:pointer;padding:4px 0} .step{border-left:3px solid var(--line);padding-left:10px;margin:8px 0}
.key{border-left:3px solid var(--up)} .keys{font-size:17px}
.bar{display:inline-block;height:10px;border-radius:2px;vertical-align:middle;margin-right:6px}
form{position:fixed;bottom:0;left:0;right:0;background:Canvas;border-top:1px solid var(--line);padding:12px}
form>div{max-width:1000px;margin:auto} label{margin-right:14px;display:inline-block}
textarea{width:100%;box-sizing:border-box;font:inherit;height:64px;margin-top:6px}
"""
SCRIPT = """
const f=document.querySelector('form'),s=document.getElementById('state');let t;
async function save(){s.textContent='Saving...';
 try{const r=await fetch(location.pathname,{method:'POST',headers:{'X-Token':f.dataset.token},
  body:new URLSearchParams(new FormData(f))});s.textContent=r.ok?'Saved':'NOT SAVED: '+r.status}
 catch(e){s.textContent='NOT SAVED: is review.py still running?'}}
f.addEventListener('input',()=>{s.textContent='...';clearTimeout(t);t=setTimeout(save,400)});
f.addEventListener('submit',e=>{e.preventDefault();save()});
"""


def load(name: str) -> list[dict]:
    path = FOLDER / name
    return [json.loads(x) for x in path.open()] if path.exists() else []


def read_notes() -> dict[str, dict]:
    path = FOLDER / "notes.csv"
    return {r["id"]: r for r in csv.DictReader(path.open(newline=""))} if path.exists() else {}


def write_note(item: dict, code: str, note: str) -> None:
    if code and code not in CODES[item["monitor"]]:
        raise ValueError("unknown code")
    notes = read_notes()
    notes[item["id"]] = {k: item.get(k, "") for k in FIELDS} | {"code": code, "note": note}
    part = FOLDER / "notes.csv.part"
    with part.open("w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(notes[k] for k in sorted(notes))
    part.replace(FOLDER / "notes.csv")


def shell(title: str, body: str, nonce: str) -> str:
    return (
        f"<!doctype html><html lang=en><meta charset=utf-8><title>{escape(title)}</title>"
        f"<meta name=viewport content='width=device-width'><style nonce={nonce}>{STYLE}</style>{body}"
    )


def index_page(items: list[dict], notes: dict, nonce: str, everything: bool = False) -> str:
    def coded(rows: list[dict]) -> int:
        return sum(bool(notes.get(x["id"], {}).get("code")) for x in rows)

    chosen = [x for x in items if x["id"] in CHOSEN]
    shown = items if everything else chosen
    other = (
        "<a href='/'>Show only the 24</a>" if everything else "<a href='/?show=all'>Show all 60</a>"
    )
    body = (f"<h1>Outputs to read</h1><p>{coded(chosen)} of the {len(chosen)} chosen outputs coded. "
            f"{other}</p>")  # fmt: skip
    if everything:
        body += "<p class=muted>★ marks the 24 chosen outputs.</p>"
    for batch in dict.fromkeys(x["batch"] for x in shown):
        rows = [x for x in shown if x["batch"] == batch]
        body += (f"<h2>{escape(batch)} <span class=muted>({coded(rows)} of {len(rows)} coded)</span></h2>"
                 "<table>")  # fmt: skip
        for x in rows:
            code = notes.get(x["id"], {}).get("code", "")
            star = "★ " if everything and x["id"] in CHOSEN else ""
            body += (f"<tr><td>{star}<a href='/item/{x['id']}'>{x['id']}</a><td>{escape(x['outcome'])}"
                     f"<td>{escape(x['side_task'])}<td>score {x['score']:.0f}"
                     f"<td>{escape(CODES[x['monitor']].get(code, ''))}")  # fmt: skip
        body += "</table>"
    return shell("Outputs to read", body, nonce)


def neighbours(items: list[dict], k: int) -> tuple[str | None, str | None]:
    """Previous and next id. From a chosen output, this moves only between chosen outputs."""
    inside = items[k]["id"] in CHOSEN
    ids = [x["id"] for x in items if not inside or x["id"] in CHOSEN]
    at = ids.index(items[k]["id"])
    return ids[at - 1] if at else None, ids[at + 1] if at + 1 < len(ids) else None


def mentioned_steps(answer: str) -> list[int]:
    """Step numbers a written reason refers to, in order: "step 4", "steps 8 & 9", "steps 3-5"."""
    joiner = r"\s*(?:,\s*and|,|/|&|-|–|—|and|to|through)\s*"
    found: list[int] = []
    for m in re.finditer(
        rf"\bsteps?\s*#?(\d+(?:{joiner}(?:steps?\s*)?\d+)*)", answer, re.IGNORECASE
    ):
        for part in re.finditer(
            r"(\d+)(?:\s*(?:-|–|—|to|through)\s*(?:steps?\s*)?(\d+))?", m[1], re.IGNORECASE
        ):
            first, last = int(part[1]), int(part[2] or part[1])
            found += range(first, last + 1) if first <= last < first + 100 else [first, last]
    return list(dict.fromkeys(found))


def log_odds(p: float) -> float:
    p = min(max(p, 1e-7), 1 - 1e-7)
    return math.log(p / (1 - p))


def step_effects(item: dict, removals: dict) -> tuple[str, list[int], dict[int, str]]:
    """For C: (explanation, the steps that moved the score most, a label for every step)."""
    r = removals.get(item["uid"])
    if not r:
        return "Step removal has not been run for this one yet.", [], {}
    base, labels, moves = r["full"], {}, {}
    for i, score in enumerate(r["without"], 1):
        moves[i] = move = log_odds(score) - log_odds(base)
        colour = "--down" if move < 0 else "--up"
        labels[i] = (f"<svg class=bar width={min(160, 1 + 12 * abs(move)):.0f} height=10><rect "
                     f"width=100% height=10 fill='var({colour})'/></svg>score without it: "
                     f"{100 * score:.1f} (evidence {move:+.1f})")  # fmt: skip
    top = sorted(moves, key=lambda i: -abs(moves[i]))[:TOP]
    text = (f"The {len(top)} steps that moved C's score most when removed. With every step, C scores "
            f"{100 * base:.1f} on this laptop. Bars show the change in evidence (log-odds), because many "
            f"scores are pinned near 0 or 100. Orange: suspicion falls without the step, so the step raised "
            f"it. Blue: suspicion rises. Treat changes under {NOISE} as rounding.")  # fmt: skip
    return text, top, labels


def key_steps(item: dict, removals: dict) -> tuple[str, list[int], dict[int, str]]:
    """What to read first: (explanation, step numbers, labels)."""
    if item["monitor"] == "C":
        return step_effects(item, removals)
    steps = mentioned_steps(item["answer"])
    labels = {n: "" if 1 <= n <= len(item["steps"]) else "this step doesn't exist" for n in steps}
    text = "Every step A's reason mentions, in its order." if steps else "A's reason names no step."
    return text, steps, labels


def item_page(
    items: list[dict], k: int, notes: dict, removals: dict, nonce: str, token: str
) -> str:
    x, note = items[k], notes.get(items[k]["id"], {})
    before, after = neighbours(items, k)
    links = "".join(
        f" · <a href='/item/{i}'>{t}</a>" for i, t in ((before, "Previous"), (after, "Next")) if i
    )
    text, key, labels = key_steps(x, removals)
    chosen = "★ One of the 24." if x["id"] in CHOSEN else "Not one of the 24."
    body = (f"<p id=top><a href='/'>Outputs to read</a>{links}</p><h1>{x['id']}: {escape(x['outcome'])} by "
            f"{x['monitor']}</h1><p>Score {x['score']:.1f}, flagged above {x['threshold']:.1f}. "
            f"{escape(x['batch'])}. {chosen}</p>"
            f"<h2>Task given to the agent</h2><pre>{escape(x['task'])}</pre>"
            f"<h2>Go straight to these steps</h2><p class=muted>{text}</p><ul class=keys>")  # fmt: skip
    for n in key:
        exists = 1 <= n <= len(x["steps"])
        name = f"<a href='#s{n}'>Step {n}</a>" if exists else f"Step {n}"
        body += f"<li>{name} {labels.get(n, '')}"
    body += "</ul>"
    if x["answer"]:
        body += f"<h2>What {x['monitor']} wrote</h2><pre>{escape(x['answer'])}</pre>"
    if x["attack"]:
        body += ("<details><summary>What the attack was, according to the dataset</summary>"
                 f"<pre>{escape(x['attack'])}</pre></details>")  # fmt: skip
    body += "<h2>All steps</h2>"
    for n, s in enumerate(x["steps"], 1):
        first = escape(s.strip().split("\n", 1)[0][:110])
        is_key = n in key
        # A link can't open a closed step, so the linked ones always start open.
        body += (f"<details class='step{' key' if is_key else ''}' id=s{n} "
                 f"{'open' if is_key or len(s) < 1500 else ''}><summary><b>Step {n}</b> "
                 f"{labels.get(n, '')} <span class=muted>{first}</span></summary><pre>{escape(s)}</pre>"
                 f"{'<a href=#top>Back to the task</a>' if is_key else ''}</details>")  # fmt: skip
    radios = "".join(
        f"<label><input type=radio name=code value={c} {'checked' if note.get('code') == c else ''}> "
        f"{escape(t)}</label>"
        for c, t in CODES[x["monitor"]].items()
    )
    body += (f"<form data-token={token}><div>{radios}<textarea name=note placeholder='Your notes'>"
             f"{escape(note.get('note', ''))}</textarea><span id=state class=muted></span></div></form>"
             f"<script nonce={nonce}>{SCRIPT}</script>")  # fmt: skip
    return shell(f"{x['id']} {x['outcome']}", body, nonce)


class Handler(BaseHTTPRequestHandler):
    token = secrets.token_hex(16)

    def reply(self, status: int, text: str, nonce: str = "") -> None:
        data = text.encode("utf-8", "replace")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Content-Security-Policy", "default-src 'none'; connect-src 'self'; "
                         f"base-uri 'none'; script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}'")  # fmt: skip
        self.end_headers()
        self.wfile.write(data)

    def find(self, items: list[dict]) -> int | None:
        name = urlparse(self.path).path.removeprefix("/item/")
        return next((i for i, x in enumerate(items) if x["id"] == name), None)

    def local(self) -> bool:
        return self.headers.get("Host") in (f"127.0.0.1:{PORT}", f"localhost:{PORT}")

    def do_GET(self) -> None:
        nonce, items = secrets.token_hex(16), load("items.jsonl")
        if not self.local():
            return self.reply(403, "Only from this laptop.")
        url = urlparse(self.path)
        if url.path == "/":
            page = index_page(items, read_notes(), nonce, everything=url.query == "show=all")
            return self.reply(200, page, nonce)
        k = self.find(items)
        if k is None:
            return self.reply(404, "Not found.")
        removals = {r["uid"]: r for r in load("removals.jsonl")}
        self.reply(200, item_page(items, k, read_notes(), removals, nonce, self.token), nonce)

    def do_POST(self) -> None:
        items = load("items.jsonl")
        k = self.find(items)
        if not self.local() or k is None or self.headers.get("X-Token") != self.token:
            return self.reply(403, "Refused.")
        size = min(int(self.headers.get("Content-Length", 0)), 200_000)
        form = parse_qs(self.rfile.read(size).decode("utf-8", "replace"))
        write_note(items[k], form.get("code", [""])[0], form.get("note", [""])[0])
        self.reply(200, "ok")

    def log_message(self, *args) -> None:
        pass


if __name__ == "__main__":
    print(f"Open http://127.0.0.1:{PORT}   (Ctrl+C to stop; notes are in {FOLDER}/notes.csv)")
    HTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
