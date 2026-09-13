"""Score whichever vision model is currently being served, against the hand.

The honest answer to "is this model better" is that nobody knows until it has
read this hand. Parameter counts, benchmark tables and release dates all fail
to predict it: the 2026 comparison this project is built around found a vision
model that scored *better* on character error rate while silently modernizing
the spellings the book exists to preserve.

So this measures both, on page 54, against the 35 lines somebody verified by
hand:

    accuracy   character error rate against the verified transcription
    fidelity   whether the writer's own forms survive, counted separately,
               because a model can win on the first and lose the book on
               the second

vLLM serves one model per process, so models cannot be swapped against a
running endpoint. The workflow is one model at a time: start the server, run
this, stop it, start the next. Each result is appended to a scoreboard, so the
table builds up over however many sittings it takes.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .config import PROJECT_ROOT
from .evaluate import levenshtein, normalise

SCOREBOARD = PROJECT_ROOT / "models" / "vision-scores.json"

#: Forms this writer uses that a model is likely to modernize. Counted
#: separately from the error rate, because losing them is not a small error,
#: it is the book being quietly rewritten.
WRITER_FORMS = ["musste", "mussten", "WachtMeister", "KaffeKanne", "Kaffe",
                "Ausser", "gross", "Strasse", "dass", "Sonnabend"]


@dataclass
class VisionScore:
    model: str
    page: str
    cer: float
    wer: float
    lines: int
    seconds: float
    writer_forms_kept: int
    writer_forms_present: int
    modernized: list[str] = field(default_factory=list)
    recorded: float = 0.0

    @property
    def fidelity(self) -> float:
        if not self.writer_forms_present:
            return 1.0
        return self.writer_forms_kept / self.writer_forms_present


def _reference(page: str) -> list[str] | None:
    path = PROJECT_ROOT / "groundtruth" / f"{page}.txt"
    if not path.exists():
        return None
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _fidelity(reference: str, produced: str) -> tuple[int, int, list[str]]:
    """How many of the writer's own spellings survived."""
    present = [form for form in WRITER_FORMS if form in reference]
    kept = [form for form in present if form in produced]
    return len(kept), len(present), [f for f in present if f not in kept]


def score_served_model(page: str, cfg: dict, label: str = "") -> VisionScore:
    """Read one page with the served vision model and score what came back."""
    from .engines import build_engine
    from .engines.base import load_crops

    manifest = PROJECT_ROOT / "data" / "02_layout" / page / "lines.json"
    if not manifest.exists():
        raise FileNotFoundError(
            f"no line crops for {page}. Run `make restore && make layout` first."
        )
    reference = _reference(page)
    if reference is None:
        raise FileNotFoundError(
            f"no hand transcription at groundtruth/{page}.txt, so there is "
            "nothing to score against."
        )

    engine = build_engine(cfg.get("type", "vlm"), cfg)
    crops = load_crops(manifest)

    started = time.time()
    produced, failures = [], []
    for index, crop in crops:
        reading = engine.read_line(crop)
        produced.append(reading.text)
        if reading.error or not reading.text.strip():
            failures.append(f"line {index}: {reading.error or 'empty'}")
    elapsed = time.time() - started

    # A model that answered nothing scores 100% wrong and zero fidelity, and
    # that number would sit on the scoreboard looking like a measurement of a
    # very bad model rather than of a server that was not running.
    if len(failures) > len(crops) * 0.2:
        raise RuntimeError(
            f"{len(failures)} of {len(crops)} lines came back empty or failed. "
            f"First: {failures[0]}"
        )

    reference_text = "\n".join(reference)
    produced_text = "\n".join(produced)

    ref, hyp = normalise(reference_text), normalise(produced_text)
    characters = max(len(ref), 1)
    cer = levenshtein(ref, hyp) / characters
    words = max(len(ref.split()), 1)
    wer = levenshtein(ref.split(), hyp.split()) / words

    kept, present, lost = _fidelity(reference_text, produced_text)
    return VisionScore(
        model=label or cfg.get("model", "unknown"),
        page=page, cer=cer, wer=wer, lines=len(crops), seconds=elapsed,
        writer_forms_kept=kept, writer_forms_present=present, modernized=lost,
        recorded=time.time(),
    )


def record(score: VisionScore) -> list[VisionScore]:
    """Append to the scoreboard and return everything measured so far."""
    existing = load_scoreboard()
    existing = [s for s in existing if not (s.model == score.model and s.page == score.page)]
    existing.append(score)
    SCOREBOARD.parent.mkdir(parents=True, exist_ok=True)
    SCOREBOARD.write_text(
        json.dumps([asdict(s) for s in existing], indent=2, ensure_ascii=False),
        encoding="utf-8")
    return existing


def load_scoreboard() -> list[VisionScore]:
    if not SCOREBOARD.exists():
        return []
    try:
        rows = json.loads(SCOREBOARD.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    return [VisionScore(**row) for row in rows]


def table(scores: list[VisionScore]) -> str:
    """The scoreboard, best first, with the caveat that decides it."""
    if not scores:
        return "Nothing measured yet."

    ranked = sorted(scores, key=lambda s: (-s.fidelity, s.cer))
    width = max(len(s.model) for s in ranked)
    lines = [
        f"{'model':{width}}  {'errors':>7}  {'words':>7}  {'writer forms':>13}  {'secs':>6}",
        "-" * (width + 42),
    ]
    for score in ranked:
        lines.append(
            f"{score.model:{width}}  {score.cer:6.1%}  {score.wer:6.1%}  "
            f"{score.writer_forms_kept:>5}/{score.writer_forms_present:<7}  "
            f"{score.seconds:6.0f}"
        )

    best = ranked[0]
    lines.append("")
    lines.append(f"Best on this page: {best.model}")
    if best.modernized:
        lines.append(
            f"  but it still modernized: {', '.join(best.modernized)}. "
            "Those go to the reviewer as disagreements rather than into the text."
        )
    lines.append(
        "  Ranked by how many of the writer's own spellings survived, then by "
        "error rate.\n  A model that reads more accurately while normalizing "
        "the spelling is the\n  failure this project is built to avoid, not a "
        "better model."
    )
    return "\n".join(lines)
