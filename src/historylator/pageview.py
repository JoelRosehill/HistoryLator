"""Everything one page needs in the editor, assembled from disk.

The machine's output and the human's corrections are two different things and
are kept in two different places. This module joins them for display and, the
first time a page is opened, seeds the human's copy from the machine's.

Seeding happens once and never again. If the pipeline is re-run over a page
somebody has already corrected, the new machine output does not overwrite their
work: it arrives as `machine` beside each line, so the editor can show what
changed and the human decides. Silently replacing a corrected page with a fresh
guess is the one unrecoverable mistake this program could make.
"""

from __future__ import annotations

import json
from pathlib import Path

from .projects import Project

#: Below this, the engines disagreed enough that a human should look.
REVIEW_BELOW = 0.90


def _consensus(project: Project, page: str) -> dict:
    path = project.stage("consensus") / f"{page}.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def _modernisation(word: str) -> str | None:
    """Whether picking this reading would modernise the writer's spelling.

    The reviewer is the authority and is never blocked, but they should not
    have to remember which of two spellings is the writer's own. An engine that
    reads "mußte" where the writer wrote "musste" is offering a correction the
    adjudicator already refused on purpose, and a chip that says so is the
    difference between a considered decision and a tired click.
    """
    from .config import glossary

    gloss = glossary()
    bare = word.strip(".,;:!?\"'()[]")
    if bare in gloss.eszett_map:
        return f"modern spelling; this writer wrote {gloss.eszett_map[bare]}"
    if bare in gloss.rejected:
        return f"modernised; this writer wrote {gloss.rejected[bare]}"
    return None


def _hints(line: dict) -> list[dict]:
    """The words the engines read differently, with what each one said.

    This is the single most useful thing the interface has. The engines already
    disagreed on exactly these words and recorded their readings, so correcting
    one is picking from a short list rather than squinting at the image and
    retyping. Everything else on the line was unanimous and is very likely
    right.
    """
    hints = []
    for word in line.get("decisions", []):
        variants = {k: v for k, v in (word.get("variants") or {}).items() if v}
        distinct = sorted(set(variants.values()))
        if len(distinct) < 2 and word.get("confidence", 1.0) >= REVIEW_BELOW:
            continue
        options = [v for v in distinct if v != word.get("chosen")]
        hints.append({
            "chosen": word.get("chosen", ""),
            "options": options,
            "notes": {option: note for option in options
                      if (note := _modernisation(option))},
            "by": variants,
            "reason": word.get("reason", ""),
            "confidence": round(float(word.get("confidence", 0)), 2),
        })
    return hints


def _translation_segments(project: Project, page: str) -> list[dict]:
    """The raw Latvian for this page, if stage 8 has run over it."""
    path = project.stage("translation") / "lv_raw" / "lv_raw.json"
    if not path.exists():
        return []
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []

    out = []
    for row in rows:
        anchor = row.get("anchor", "")
        if not anchor.startswith(f"{page}:") and f"-{page}:" not in anchor:
            continue
        verify = row.get("verify") or {}
        out.append({
            "anchor": anchor,
            "source": row.get("source", ""),
            "text": row.get("text", ""),
            "machine": row.get("text", ""),
            "done": False,
            "flags": list(row.get("warnings") or []) + list(row.get("missing_terms") or []),
            "checked": bool(verify.get("approved")) if verify else None,
            "issues": [
                f"{i.get('stage', '')}: {i.get('problem', '')}"
                for i in (verify.get("outstanding") or [])
            ],
        })
    return out


def seed(project: Project, page: str) -> dict:
    """The human's starting copy, built from the machine's output."""
    consensus = _consensus(project, page)
    lines = [
        {
            "index": line.get("index", i),
            "text": line.get("text", ""),
            "machine": line.get("text", ""),
            "confidence": round(float(line.get("confidence", 0)), 2),
            "hints": _hints(line),
            "done": False,
        }
        for i, line in enumerate(consensus.get("lines", []))
    ]
    return {
        "page": page,
        "de": {"lines": lines},
        "lv": {"segments": _translation_segments(project, page)},
    }


def _merge(stored: dict, fresh: dict) -> bool:
    """Keep every word the human typed; refresh only the machine's side.

    Called when a page is re-scanned after somebody has already corrected it,
    and when a translation arrives for a page that has already been opened.
    Their text stays exactly as they left it. What updates is the evidence
    beside it: the new machine reading and the new per-word disagreements, so
    the editor can show that the engines now say something different without
    touching the human's line.

    Returns whether anything new was added, because that has to be written
    back. It used not to be: the merge ran on every open and was thrown away,
    so a page opened before its translation existed kept showing the Latvian
    while the book's progress counted none of it, and the count only caught up
    if somebody happened to type in that page.
    """
    by_index = {line.get("index"): line for line in fresh.get("de", {}).get("lines", [])}
    for line in stored.get("de", {}).get("lines", []):
        new = by_index.get(line.get("index"))
        if not new:
            continue
        line["machine"] = new["machine"]
        line["hints"] = new["hints"]
        line["confidence"] = new["confidence"]
        line["changed"] = bool(line.get("text") and line["text"] != new["machine"])

    stored_anchors = {s.get("anchor") for s in stored.get("lv", {}).get("segments", [])}
    added = False
    for segment in fresh.get("lv", {}).get("segments", []):
        if segment["anchor"] not in stored_anchors:
            stored.setdefault("lv", {}).setdefault("segments", []).append(segment)
            added = True
    return added


def load(project: Project, page: str) -> dict:
    """The page as the editor should see it, seeding on first open."""
    stored = project.read_edits(page)
    fresh = seed(project, page)

    if not stored:
        if fresh["de"]["lines"] or fresh["lv"]["segments"]:
            project.write_edits(page, fresh)
        data = fresh
    else:
        if _merge(stored, fresh):
            project.write_edits(page, stored)
        data = stored

    status = project.status(page)
    data["status"] = status.as_dict()
    data["has_image"] = status.restored or status.has_image
    return data


def save(project: Project, page: str, incoming: dict) -> dict:
    """Apply an edit from the browser, field by field.

    Deliberately not a wholesale replacement. The browser sends text and done
    flags; it does not get to overwrite the machine's readings, the per-word
    hints, or anything else it was merely shown. A stale or malformed tab
    cannot erase the evidence a reviewer is working from.
    """
    stored = project.read_edits(page) or seed(project, page)

    incoming_lines = {int(x["index"]): x for x in incoming.get("de", {}).get("lines", [])
                      if isinstance(x, dict) and str(x.get("index", "")).isdigit()}
    for line in stored.get("de", {}).get("lines", []):
        update = incoming_lines.get(line.get("index"))
        if not update:
            continue
        if "text" in update:
            line["text"] = str(update["text"])
        if "done" in update:
            line["done"] = bool(update["done"])

    incoming_segments = {x.get("anchor"): x for x in incoming.get("lv", {}).get("segments", [])
                         if isinstance(x, dict)}
    for segment in stored.get("lv", {}).get("segments", []):
        update = incoming_segments.get(segment.get("anchor"))
        if not update:
            continue
        if "text" in update:
            segment["text"] = str(update["text"])
        if "done" in update:
            segment["done"] = bool(update["done"])

    project.write_edits(page, stored)
    return project.status(page).as_dict()


def verified_text(project: Project, page: str) -> str:
    """The human's German, in the writer's own lineation."""
    stored = project.read_edits(page)
    return "\n".join(line.get("text", "")
                     for line in stored.get("de", {}).get("lines", []))


def export_verified(project: Project, page: str) -> Path:
    """Write the corrected German where stage 7 expects to find it."""
    out = project.stage("verified") / f"{page}.txt"
    from .projects import write_atomic

    write_atomic(out, verified_text(project, page) + "\n")
    return out
