"""Stage 5: put the disputed lines in front of a human.

One self-contained HTML file with the line images embedded, so it can be
emailed to a relative who will open it by double-clicking and nothing else. No
install, no server, no account. That is not a nicety: it is the difference
between a verifier who helps and one who never starts.

Two modes over one queue, because the same person checks both languages. German
mode judges a line image against the engines' candidate readings. Latvian mode
judges a German segment against its translation. Worst confidence first, so an
hour of attention lands where it changes the text.
"""

from __future__ import annotations

import base64
import html
import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


@dataclass
class ReviewItem:
    """One question for the human."""

    id: str
    mode: str  # "de" or "lv"
    confidence: float
    #: German mode: the line image. Latvian mode: unused.
    image: str = ""
    #: German mode: engine name -> reading. Latvian mode: unused.
    candidates: dict[str, str] = field(default_factory=dict)
    #: Latvian mode: the German source and the proposed translation.
    source: str = ""
    proposed: str = ""
    note: str = ""
    page: str = ""
    line: int = -1


def encode_crop(crop: np.ndarray, max_height: int = 140) -> str:
    """Embed a line image as a data URI, downscaled to review size."""
    if crop.shape[0] > max_height:
        scale = max_height / crop.shape[0]
        crop = cv2.resize(crop, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, buffer = cv2.imencode(".png", crop)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buffer.tobytes()).decode("ascii")


def items_from_decisions(decisions, page: str, crops: dict[int, np.ndarray], threshold: float):
    """Build German-mode review items from Stage 4 output."""
    items: list[ReviewItem] = []
    for line in decisions:
        if not line.needs_review(threshold):
            continue
        disputed = line.disputed
        note = "; ".join(
            f"{d.reason.value}: " + " / ".join(sorted(set(d.variants.values())))
            for d in disputed
        )
        candidates: dict[str, str] = {}
        for name in {n for d in disputed for n in d.variants}:
            candidates[name] = " ".join(
                d.variants.get(name, d.chosen) for d in line.decisions
            ).strip()
        items.append(
            ReviewItem(
                id=f"{page}:{line.line_index}",
                mode="de",
                confidence=line.confidence,
                image=encode_crop(crops[line.line_index]) if line.line_index in crops else "",
                candidates=candidates,
                note=note,
                page=page,
                line=line.line_index,
            )
        )
    return items


def items_from_translations(segments, page: str) -> list[ReviewItem]:
    """Build Latvian-mode review items from Stage 8 output."""
    items: list[ReviewItem] = []
    for segment in segments:
        if not segment.needs_review:
            continue
        notes = list(segment.warnings)
        if segment.missing_terms:
            notes.append("terms dropped: " + ", ".join(segment.missing_terms))
        if segment.critique and segment.critique.strip().upper() != "OK":
            notes.append(segment.critique.strip())
        items.append(
            ReviewItem(
                id=f"{page}:lv:{segment.index}",
                mode="lv",
                confidence=0.5 if segment.missing_terms else 0.7,
                source=segment.source,
                proposed=segment.text,
                note=" | ".join(notes),
                page=page,
                line=segment.index,
            )
        )
    return items


_TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>HistoryLator review &mdash; __TITLE__</title>
<style>
 :root{--bg:#faf8f4;--fg:#1c1a17;--muted:#6b6459;--line:#ddd6c9;--accent:#8a5a2b;--ok:#2e6b45}
 @media(prefers-color-scheme:dark){:root{--bg:#171614;--fg:#eee8de;--muted:#9a9285;--line:#38352f;--accent:#d09a5e;--ok:#6cc08a}}
 *{box-sizing:border-box}
 body{margin:0;background:var(--bg);color:var(--fg);
      font:16px/1.55 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
 header{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--line);
        padding:14px 20px;display:flex;gap:16px;align-items:center;flex-wrap:wrap;z-index:5}
 h1{font-size:17px;margin:0;font-weight:650}
 .bar{flex:1;height:7px;background:var(--line);border-radius:4px;overflow:hidden;min-width:120px}
 .bar>i{display:block;height:100%;background:var(--ok);width:0}
 main{max-width:900px;margin:0 auto;padding:24px 20px 120px}
 .card{border:1px solid var(--line);border-radius:10px;padding:20px;margin-bottom:18px;
       background:color-mix(in srgb,var(--bg) 88%,var(--fg) 4%)}
 .meta{color:var(--muted);font-size:13px;margin-bottom:10px;
       display:flex;gap:12px;flex-wrap:wrap;align-items:center}
 .tag{border:1px solid var(--line);border-radius:20px;padding:1px 10px;font-size:12px}
 .crop{width:100%;background:#fff;border:1px solid var(--line);border-radius:6px;
       padding:6px;margin:8px 0 14px;overflow-x:auto}
 .crop img{display:block;image-rendering:-webkit-optimize-contrast;max-width:none}
 .src{font-size:15px;color:var(--muted);border-left:3px solid var(--line);
      padding-left:12px;margin:6px 0 14px;white-space:pre-wrap}
 .opt{display:flex;gap:12px;align-items:flex-start;width:100%;text-align:left;cursor:pointer;
      border:1px solid var(--line);background:transparent;color:inherit;border-radius:8px;
      padding:11px 14px;margin-bottom:8px;font:inherit}
 .opt:hover{border-color:var(--accent)}
 .opt.sel{border-color:var(--accent);box-shadow:inset 0 0 0 1px var(--accent)}
 .key{flex:none;width:24px;height:24px;border-radius:5px;background:var(--line);
      color:var(--fg);font-size:12px;display:grid;place-items:center;font-weight:700}
 .who{color:var(--muted);font-size:12px}
 .txt{flex:1;word-break:break-word}
 textarea{width:100%;font:15px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace;padding:11px;
          border:1px solid var(--line);border-radius:8px;background:var(--bg);color:var(--fg)}
 .note{color:var(--accent);font-size:13px;margin:10px 0 0}
 footer{position:fixed;bottom:0;left:0;right:0;background:var(--bg);
        border-top:1px solid var(--line);padding:12px 20px;display:flex;gap:10px;
        justify-content:center;flex-wrap:wrap}
 button.act{font:inherit;padding:9px 18px;border-radius:8px;border:1px solid var(--line);
            background:transparent;color:inherit;cursor:pointer}
 button.act.go{background:var(--accent);color:#fff;border-color:var(--accent);font-weight:600}
 kbd{border:1px solid var(--line);border-radius:4px;padding:0 5px;font-size:12px}
 .done{text-align:center;padding:60px 20px}
 .hint{color:var(--muted);font-size:13px;text-align:center;margin-top:10px}
</style></head><body>
<header>
  <h1>HistoryLator</h1>
  <span class="tag" id="pos"></span>
  <div class="bar"><i id="prog"></i></div>
  <span class="tag" id="mode"></span>
</header>
<main id="main"></main>
<footer>
  <button class="act go" id="confirm">Confirm <kbd>Enter</kbd></button>
  <button class="act" id="edit">Edit <kbd>E</kbd></button>
  <button class="act" id="skip">Unsure <kbd>S</kbd></button>
  <button class="act" id="back">Back <kbd>&larr;</kbd></button>
  <button class="act" id="save">Save answers</button>
</footer>
<script>
const ITEMS = __ITEMS__;
const KEY = "historylator:" + __PAGEKEY__;
let answers = {}, at = 0, editing = false;

try { answers = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) { answers = {}; }
const persist = () => { try { localStorage.setItem(KEY, JSON.stringify(answers)); } catch (e) {} };

const esc = s => String(s).replace(/[&<>"']/g, c =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function options(item) {
  if (item.mode === "lv") return [{ who: "proposed", text: item.proposed }];
  const seen = new Map();
  for (const [who, text] of Object.entries(item.candidates)) {
    if (!text) continue;
    if (seen.has(text)) seen.get(text).push(who); else seen.set(text, [who]);
  }
  return [...seen].map(([text, whos]) => ({ who: whos.join(" + "), text }));
}

function render() {
  const main = document.getElementById("main");
  if (at >= ITEMS.length) {
    main.innerHTML = `<div class="done"><h2>All ${ITEMS.length} reviewed.</h2>
      <p class="hint">Press <b>Save answers</b> and send the file back.</p></div>`;
    document.getElementById("pos").textContent = "done";
    document.getElementById("prog").style.width = "100%";
    return;
  }
  const item = ITEMS[at];
  const prior = answers[item.id];
  const opts = options(item);

  document.getElementById("pos").textContent = `${at + 1} / ${ITEMS.length}`;
  document.getElementById("prog").style.width =
    (100 * Object.keys(answers).length / ITEMS.length) + "%";
  document.getElementById("mode").textContent =
    item.mode === "lv" ? "German \\u2192 Latvian" : "reading the page";

  let body = `<div class="card"><div class="meta">
      <span class="tag">page ${esc(item.page)}</span>
      <span class="tag">line ${item.line}</span>
      <span>confidence ${(item.confidence * 100).toFixed(0)}%</span>
      ${prior ? '<span class="tag">answered</span>' : ""}</div>`;

  if (item.image) body += `<div class="crop"><img src="${item.image}" alt="line"></div>`;
  if (item.source) body += `<div class="src">${esc(item.source)}</div>`;

  opts.forEach((opt, i) => {
    const chosen = prior && prior.text === opt.text ? " sel" : "";
    body += `<button class="opt${chosen}" data-i="${i}">
        <span class="key">${i + 1}</span>
        <span class="txt">${esc(opt.text)}<br><span class="who">${esc(opt.who)}</span></span>
      </button>`;
  });

  if (editing || (prior && prior.action === "edit")) {
    const start = prior && prior.text ? prior.text : (opts[0] ? opts[0].text : "");
    body += `<textarea id="free" rows="3">${esc(start)}</textarea>`;
  }
  if (item.note) body += `<p class="note">${esc(item.note)}</p>`;
  body += `</div><p class="hint">Number keys choose &middot; <kbd>E</kbd> type your own
    &middot; <kbd>S</kbd> if you cannot tell &middot; <kbd>Enter</kbd> confirms</p>`;

  main.innerHTML = body;
  main.querySelectorAll(".opt").forEach(el =>
    el.addEventListener("click", () => pick(+el.dataset.i)));
  const free = document.getElementById("free");
  if (free) free.focus();
}

function pick(i) {
  const item = ITEMS[at], opt = options(item)[i];
  if (!opt) return;
  answers[item.id] = { action: "choose", text: opt.text, from: opt.who };
  persist(); editing = false; at++; render();
}

function confirm_() {
  const item = ITEMS[at];
  if (!item) return;
  const free = document.getElementById("free");
  if (free) answers[item.id] = { action: "edit", text: free.value.trim() };
  else if (!answers[item.id]) {
    const first = options(item)[0];
    if (first) answers[item.id] = { action: "choose", text: first.text, from: first.who };
  }
  persist(); editing = false; at++; render();
}

document.getElementById("confirm").onclick = confirm_;
document.getElementById("edit").onclick = () => { editing = true; render(); };
document.getElementById("skip").onclick = () => {
  const item = ITEMS[at];
  if (item) { answers[item.id] = { action: "unsure", text: "" }; persist(); }
  editing = false; at++; render();
};
document.getElementById("back").onclick = () => { if (at > 0) at--; editing = false; render(); };
document.getElementById("save").onclick = () => {
  const blob = new Blob([JSON.stringify({ page: __PAGEKEY__, answers }, null, 2)],
                        { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "review-" + __PAGEKEY__ + ".json";
  a.click();
};

addEventListener("keydown", e => {
  if (e.target.tagName === "TEXTAREA") {
    if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) { e.preventDefault(); confirm_(); }
    return;
  }
  if (e.key >= "1" && e.key <= "9") { e.preventDefault(); pick(+e.key - 1); }
  else if (e.key === "Enter") { e.preventDefault(); confirm_(); }
  else if (e.key.toLowerCase() === "e") { e.preventDefault(); editing = true; render(); }
  else if (e.key.toLowerCase() === "s") { e.preventDefault(); document.getElementById("skip").click(); }
  else if (e.key === "ArrowLeft") { e.preventDefault(); document.getElementById("back").click(); }
});

render();
</script></body></html>
"""


def build_review(items: list[ReviewItem], title: str, page_key: str) -> str:
    """Render the queue as one standalone HTML file.

    Sorted by confidence so the worst readings come first: the reviewer's
    attention is the scarcest resource in this project, and it should be spent
    where the text is most likely wrong.
    """
    ordered = sorted(items, key=lambda item: item.confidence)
    payload = json.dumps(
        [
            {
                "id": item.id, "mode": item.mode, "confidence": item.confidence,
                "image": item.image, "candidates": item.candidates,
                "source": item.source, "proposed": item.proposed,
                "note": item.note, "page": item.page, "line": item.line,
            }
            for item in ordered
        ],
        ensure_ascii=False,
    )
    return (
        _TEMPLATE
        .replace("__ITEMS__", payload)
        .replace("__PAGEKEY__", json.dumps(page_key))
        .replace("__TITLE__", html.escape(title))
    )


def write_review(items: list[ReviewItem], out_path: Path, title: str, page_key: str) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(build_review(items, title, page_key), encoding="utf-8")
    return out_path
