"""Stage 7: turn verified lines into paragraphs the translator can use.

Worth being clear about the stakes, because they are lower here than anywhere
else in the pipeline. The diplomatic text in `data/05_verified/` keeps the
writer's own lineation and is the authoritative artifact; nothing in this module
can change it. Paragraphs exist only to give the translator enough context to
resolve pronouns and register. So a misplaced boundary costs a little
translation quality, never fidelity, and heuristics plus honest flagging beat
elaborate machinery.

Two signals, and only one of them turned out to be usable.

Punctuation is primary: a line ending in sentence-final punctuation whose
successor begins with a capital. On page 54 that finds seven of the eight true
boundaries.

Indentation is corroborating only. It should be the better signal, and on a
flatbed scan it would be, but a bound book photographed flat still curves into
its spine and the gutter shadow widens down the page. After trimming, true
paragraph starts on page 54 show left offsets of +118, -98 and -157: no signal
at all in the lower half. So indentation raises confidence where it agrees and
is ignored where it does not.
"""

from __future__ import annotations

import json
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path

# Sentence-final punctuation, allowing the closing quotes and trailing dashes
# this writer puts after it. Page 54 line 18 ends "Dörfer. —" and without the
# dash class that paragraph boundary is missed.
SENTENCE_END = re.compile(r'[.!?][\"»“”\'\s—–-]*$')
OPENING = '„"»«\'‚' + "‘“"


@dataclass
class Paragraph:
    """One paragraph, with everything needed to trace it back to the page."""

    index: int
    text: str
    pages: list[str] = field(default_factory=list)
    lines: list[tuple[str, int]] = field(default_factory=list)
    confidence: float = 1.0
    notes: list[str] = field(default_factory=list)

    @property
    def anchor(self) -> str:
        if not self.lines:
            return ""
        (first_page, first_line), (last_page, last_line) = self.lines[0], self.lines[-1]
        if first_page == last_page:
            return f"{first_page}:{first_line}-{last_line}"
        return f"{first_page}:{first_line}-{last_page}:{last_line}"


@dataclass
class SourceLine:
    page: str
    index: int
    text: str
    left: int | None = None


def read_verified(verified_dir: Path, layout_dir: Path) -> list[SourceLine]:
    """Load verified pages in order, attaching each line's left margin."""
    lines: list[SourceLine] = []
    for path in sorted(verified_dir.glob("*.txt")):
        page = path.stem
        margins: dict[int, int] = {}
        manifest = layout_dir / page / "lines.json"
        if manifest.exists():
            data = json.loads(manifest.read_text(encoding="utf-8"))
            margins = {ln["index"]: ln["box"][0] for ln in data["lines"]}

        for i, raw in enumerate(path.read_text(encoding="utf-8").splitlines()):
            text = raw.replace("  [unverified]", "").rstrip()
            if not text:
                continue
            lines.append(SourceLine(page=page, index=i, text=text, left=margins.get(i)))
    return lines


def join_wrapped(previous: str, following: str) -> str:
    """Join two source lines into running text.

    Hyphenation cannot be a single rule, because the writer was not consistent.
    Page 54 carries both cases: `geschäftli-` / `ches` joins into one word, and
    `Solda` / `ten leben` breaks across lines with no hyphen at all. A trailing
    hyphen is honoured as a word break; its absence means a space.
    """
    previous = previous.rstrip()
    following = following.lstrip()
    if previous.endswith("-") and not previous.endswith("--"):
        return previous[:-1] + following
    return f"{previous} {following}"


def starts_paragraph(previous: str, following: str) -> bool:
    """Whether a new paragraph begins at `following`."""
    stripped = following.lstrip(OPENING + " ")
    if not stripped:
        return False
    return bool(SENTENCE_END.search(previous.rstrip())) and stripped[:1].isupper()


def body_margin(lines: list[SourceLine]) -> float | None:
    margins = [ln.left for ln in lines if ln.left is not None]
    return statistics.median(margins) if len(margins) >= 5 else None


def compose(lines: list[SourceLine]) -> list[Paragraph]:
    """Group verified lines into paragraphs, carrying across page boundaries.

    A paragraph is not ended by running out of page: a sentence that starts on
    54 finishes on 55, so grouping ignores page breaks entirely and records
    every page a paragraph touches.
    """
    if not lines:
        return []

    margin = body_margin(lines)
    paragraphs: list[Paragraph] = []
    current: list[SourceLine] = [lines[0]]
    boundary_notes: list[str] = []

    def flush(notes: list[str]) -> None:
        text = current[0].text
        for line in current[1:]:
            text = join_wrapped(text, line.text)
        paragraph = Paragraph(
            index=len(paragraphs),
            text=text.strip(),
            pages=sorted({ln.page for ln in current}, key=lambda p: p),
            lines=[(ln.page, ln.index) for ln in current],
            notes=list(notes),
        )
        if notes:
            paragraph.confidence = 0.7
        paragraphs.append(paragraph)

    for previous, line in zip(lines, lines[1:]):
        if not starts_paragraph(previous.text, line.text):
            current.append(line)
            continue

        # Each boundary's note describes that boundary alone. Carrying the
        # previous one forward made every paragraph report the first
        # paragraph's problem.
        notes: list[str] = []
        # Indentation corroborates but never decides: on a bound book the
        # gutter shadow destroys the margin signal down the lower half.
        if margin is not None and line.left is not None:
            offset = line.left - margin
            if offset < 0:
                notes.append(
                    f"boundary from punctuation only; line {line.index} on "
                    f"{line.page} is not indented ({offset:+.0f}px)"
                )
        flush(boundary_notes)
        boundary_notes = notes
        current = [line]

    flush(boundary_notes)
    return paragraphs


def write_reading(paragraphs: list[Paragraph], out_dir: Path, name: str = "reading") -> Path:
    """Write the reading text plus its anchors."""
    out_dir.mkdir(parents=True, exist_ok=True)

    text_path = out_dir / f"{name}.txt"
    text_path.write_text(
        "\n\n".join(p.text for p in paragraphs) + "\n", encoding="utf-8"
    )

    (out_dir / f"{name}.json").write_text(
        json.dumps(
            {
                "paragraphs": [
                    {
                        "index": p.index, "text": p.text, "anchor": p.anchor,
                        "pages": p.pages, "lines": [list(x) for x in p.lines],
                        "confidence": p.confidence, "notes": p.notes,
                    }
                    for p in paragraphs
                ]
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return text_path


def compose_all(verified_dir: Path, layout_dir: Path, out_dir: Path) -> list[Paragraph]:
    paragraphs = compose(read_verified(verified_dir, layout_dir))
    if paragraphs:
        write_reading(paragraphs, out_dir)
    return paragraphs
