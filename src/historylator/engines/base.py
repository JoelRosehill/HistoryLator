"""Shared interface for transcription engines.

Every engine takes one line crop and returns one LineReading. Keeping the unit
at a single line is what makes the ensemble work: three engines reading the same
crop produce directly comparable strings, and a disagreement localises to a
handful of characters rather than a paragraph.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np


@dataclass
class LineReading:
    """One engine's reading of one line."""

    engine: str
    text: str
    confidence: float = 0.0
    #: Per-character confidence where the engine reports it. Kraken does;
    #: generative models do not, so theirs stays empty and `confidence` carries
    #: whatever single number is available.
    char_confidence: list[float] = field(default_factory=list)
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and bool(self.text.strip())


@runtime_checkable
class Engine(Protocol):
    """What every transcription engine must provide."""

    name: str

    def read_line(self, crop: np.ndarray) -> LineReading: ...

    def read_lines(self, crops: list[np.ndarray]) -> list[LineReading]: ...


class BatchMixin:
    """Sequential batching, for engines with no native batch call."""

    def read_lines(self, crops: list[np.ndarray]) -> list[LineReading]:
        return [self.read_line(crop) for crop in crops]  # type: ignore[attr-defined]


def transcription_prompt(protected_terms: list[str]) -> str:
    """The instruction given to every generative engine.

    Written against one specific failure: a language model reading historical
    handwriting produces fluent modern German, silently replacing the forms that
    carry the document's value. Naming the terms is not enough on its own, which
    is why Stage 4 checks the output mechanically as well, but it measurably
    reduces how often the substitution happens in the first place.
    """
    terms = ", ".join(sorted(protected_terms)[:40])
    return (
        "Transcribe this single line of handwritten German exactly as it is "
        "written.\n\n"
        "Rules:\n"
        "1. Reproduce the original spelling. This writer never uses the letter "
        "'ß' and always writes 'ss'. Never introduce 'ß'.\n"
        "2. Do not modernise, correct, or standardise anything. Keep archaic "
        "and regional forms, and keep the writer's own capitalisation, "
        "including capitals inside compound words.\n"
        "3. Do not complete or extend the line. Transcribe only what is there.\n"
        "4. Where a character is genuinely unreadable write [?]. Never guess a "
        "plausible word to fill a gap.\n"
        "5. Output the line text only, with no commentary, quotes or labels.\n\n"
        f"Period terms that appear in this document and must be kept: {terms}."
    )


def load_crops(manifest: Path) -> list[tuple[int, np.ndarray]]:
    """Load line crops written by Stage 2, in reading order."""
    import cv2
    import json

    data = json.loads(manifest.read_text(encoding="utf-8"))
    page_dir = manifest.parent
    out: list[tuple[int, np.ndarray]] = []
    for line in data["lines"]:
        path = page_dir / f"line_{line['index']:03d}.png"
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(f"line crop missing: {path}")
        out.append((line["index"], image))
    return out
