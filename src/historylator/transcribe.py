"""Stages 3 and 4 joined: read the lines, then decide what they say.

Split into two commands that share a cache, because they have very different
costs. Transcription is minutes of GPU time per page and is worth doing once.
Adjudication is milliseconds of text processing, and the voting rules will be
tuned many times as the book progresses. Caching each engine's raw readings to
`data/03_htr/` means every later re-adjudication is free.

Engines run one at a time and are released between. On 22 GB the vision model
alone is 18 GB, so two resident at once is not a slowdown, it is an allocation
failure part-way through a page.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .adjudicate import LineDecision, adjudicate_line, needs_tiebreak, summarise
from .config import DATA_DIR, glossary, project
from .engines import build_engine
from .engines.base import LineReading, load_crops
from .review import ReviewItem, items_from_decisions

log = logging.getLogger(__name__)


@dataclass
class PageReadings:
    """Every engine's reading of every line on one page."""

    page: str
    #: engine name -> line index -> text
    readings: dict[str, dict[int, str]] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    def for_line(self, index: int, order: list[str]) -> list[LineReading]:
        """Readings for one line, in the configured engine order.

        Order matters downstream: `Column.text` breaks ties by it, so the
        faithful character-level engine must come first.
        """
        out: list[LineReading] = []
        for name in order:
            text = self.readings.get(name, {}).get(index)
            if text is not None:
                out.append(LineReading(engine=name, text=text, confidence=0.9))
        return out

    @property
    def line_indices(self) -> list[int]:
        seen: set[int] = set()
        for per_engine in self.readings.values():
            seen.update(per_engine)
        return sorted(seen)


def _cache_path(htr_dir: Path, page: str, engine: str) -> Path:
    return htr_dir / page / f"{engine}.json"


def read_cached(htr_dir: Path, page: str, engine: str) -> dict[int, str] | None:
    path = _cache_path(htr_dir, page, engine)
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return {int(k): v for k, v in data["lines"].items()}


def write_cached(htr_dir: Path, page: str, engine: str, lines: dict[int, str]) -> Path:
    path = _cache_path(htr_dir, page, engine)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"page": page, "engine": engine, "lines": {str(k): v for k, v in lines.items()}},
                   indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return path


def transcribe_page(
    manifest: Path,
    htr_dir: Path,
    engine_names: list[str],
    cfg: dict,
    force: bool = False,
    on_line=None,
) -> PageReadings:
    """Run each engine over one page's line crops, caching as it goes.

    A failing engine is recorded and skipped rather than raised: losing one
    engine costs the ensemble a vote, while raising costs the whole run.

    `on_line(engine, index, total, text)` is called after every line, so a
    watcher can colour the page in as it is read. This is the slowest stage by
    a wide margin, and without it a page sits on the screen saying "reading"
    for a minute with nothing to show for it.
    """
    page = manifest.parent.name
    result = PageReadings(page=page)
    crops: list[tuple[int, np.ndarray]] | None = None

    for name in engine_names:
        if not force:
            cached = read_cached(htr_dir, page, name)
            if cached is not None:
                log.info("%s/%s: using cached readings", page, name)
                result.readings[name] = cached
                continue

        if crops is None:
            crops = load_crops(manifest)

        settings = cfg.get(name, {}) or {}
        # A slot's implementation is separable from its name, so the same run
        # order can be driven by replay engines offline without a GPU.
        kind = settings.get("type", name)
        try:
            engine = build_engine(kind, {**settings, "as_engine": name})
        except Exception as exc:
            result.errors.append(f"{name} unavailable: {type(exc).__name__}: {exc}")
            continue

        lines: dict[int, str] = {}
        try:
            for position, (index, crop) in enumerate(crops, start=1):
                reading = engine.read_line(crop)
                if reading.error:
                    result.errors.append(f"{name} line {index}: {reading.error}")
                lines[index] = reading.text
                if on_line is not None:
                    on_line(name, index, len(crops), reading.text)
        finally:
            # Release before the next engine loads. Two 18 GB models resident
            # at once is an allocation failure, not a slowdown.
            del engine

        # An engine that gave back nothing but blanks did not read the page,
        # whatever it reported. Storing that as a reading is how a run with no
        # model installed still printed "35 lines" and cached the emptiness,
        # so the next run read the cache and never retried. The page then
        # carried on through adjudication and arrived at the reviewer as a
        # blank page rather than as a failure.
        if not any(text.strip() for text in lines.values()):
            result.errors.append(
                f"{name} read no text at all on {len(lines)} line(s); "
                "treating the engine as unavailable rather than as agreeing "
                "that the page is empty"
            )
            continue

        result.readings[name] = lines
        write_cached(htr_dir, page, name, lines)

    return result


def tiebreak_is_plausible(reading: str, existing: list[str], floor: float = 0.58) -> bool:
    """Whether a remote reading is close enough to any local one to be a vote.

    Measured on five handwritten lines of page 54, the remote engine averages
    about 22% character error, but the distribution is bimodal rather than
    uniformly mediocre: usually within a few percent, occasionally inventing an
    entirely different sentence. On one line it returned plausible German prose
    that shares almost nothing with the ink.

    An invention that gets an equal vote can swing a column to nonsense, and it
    arrives looking confident. So a reading that resembles neither local engine
    is discarded rather than counted, and the line stays unresolved for the
    human.

    The floor comes from measurement rather than taste. Across five lines,
    similarity against the true text was:

        line 4   0.51   60.0% CER   hallucinated
        line 29  0.65   36.4% CER   poor but genuinely tracking the ink
        line 13  0.94    7.0% CER
        line 8   0.95    5.7% CER
        line 21  1.00    0.0% CER

    0.58 is the gap between the invention and the worst honest reading. Two
    caveats worth keeping: five lines is a small sample, and in production the
    comparison is against the local engines rather than against truth, so the
    ratios run a little lower. Revisit once real kraken output exists.

    The asymmetry decides which way to err. Discarding a good outlier costs one
    review item. Accepting a hallucination costs a wrong word in the book.
    """
    from difflib import SequenceMatcher

    candidate = reading.strip()
    if not candidate:
        return False
    return any(
        SequenceMatcher(None, candidate, other.strip()).ratio() >= floor
        for other in existing if other.strip()
    )


def tiebreak(
    decisions: list[LineDecision],
    readings: PageReadings,
    manifest: Path,
    cfg: dict,
    order: list[str],
    budget: int,
) -> tuple[list[LineDecision], int]:
    """Ask the remote engine about the lines the local ones could not settle.

    Only unresolved columns benefit. A column a guard already decided is going to
    a human regardless, so a third opinion on it buys nothing and costs money.
    """
    disputed = [d for d in decisions if needs_tiebreak(d)]
    if not disputed:
        return decisions, 0

    settings = cfg.get("api", {}) or {}
    try:
        engine = build_engine(settings.get("type", "api"), {**settings, "as_engine": "api"})
    except Exception as exc:
        log.warning("tiebreaker unavailable, leaving lines unresolved: %s", exc)
        return decisions, 0

    if not getattr(engine, "available", True):
        log.warning("no API key set; %d line(s) stay unresolved", len(disputed))
        return decisions, 0

    if len(disputed) > budget:
        log.warning("capping tiebreak at %d of %d disputed lines", budget, len(disputed))
        disputed = disputed[:budget]

    crops = dict(load_crops(manifest))
    gloss = glossary()
    calls = discarded = 0
    by_index = {d.line_index: d for d in decisions}

    for decision in disputed:
        crop = crops.get(decision.line_index)
        if crop is None:
            continue
        reading = engine.read_line(crop)
        calls += 1
        if not reading.ok:
            continue

        local = readings.for_line(decision.line_index, order)
        if not tiebreak_is_plausible(reading.text, [r.text for r in local]):
            log.info(
                "line %d: discarding tiebreak reading, it resembles neither "
                "local engine", decision.line_index
            )
            discarded += 1
            continue

        by_index[decision.line_index] = adjudicate_line(
            decision.line_index, local + [reading], gloss
        )

    if discarded:
        log.warning("discarded %d hallucinated tiebreak reading(s)", discarded)
    return [by_index[d.line_index] for d in decisions], calls


def adjudicate_page(
    manifest: Path,
    htr_dir: Path,
    out_dir: Path,
    cfg: dict | None = None,
    use_tiebreak: bool = True,
) -> dict:
    """Combine cached readings into decisions and a review queue."""
    cfg = cfg if cfg is not None else project().get("htr", {})
    order = list(cfg.get("engines", ["kraken", "vlm"]))
    threshold = float(project().get("adjudicate", {}).get("review_threshold", 0.90))
    budget = int(cfg.get("tiebreak_budget", 500))
    page = manifest.parent.name

    readings = PageReadings(page=page)
    for name in order:
        cached = read_cached(htr_dir, page, name)
        if cached is not None:
            readings.readings[name] = cached
    if not readings.readings:
        raise FileNotFoundError(
            f"no cached readings for {page} in {htr_dir}; run `make htr` first"
        )

    gloss = glossary()
    decisions = [
        adjudicate_line(index, readings.for_line(index, order), gloss)
        for index in readings.line_indices
    ]

    calls = 0
    if use_tiebreak:
        decisions, calls = tiebreak(decisions, readings, manifest, cfg, order, budget)

    crops = dict(load_crops(manifest))
    items = items_from_decisions(decisions, page, crops, threshold)

    stats = summarise(decisions, threshold)
    stats["page"] = page
    stats["tiebreak_calls"] = calls

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{page}.json").write_text(
        json.dumps(
            {
                "page": page,
                "stats": stats,
                "engines": order,
                "lines": [
                    {
                        "index": d.line_index,
                        "text": d.text,
                        "confidence": d.confidence,
                        "errors": d.errors,
                        "decisions": [
                            {
                                "index": c.index, "chosen": c.chosen,
                                "reason": c.reason.value, "variants": c.variants,
                                "confidence": c.confidence,
                            }
                            for c in d.decisions
                        ],
                    }
                    for d in decisions
                ],
                "review_items": [asdict(item) for item in items],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return stats


def find_manifests(layout_dir: Path) -> list[Path]:
    return sorted(layout_dir.glob("*/lines.json"))


def estimate_cost(calls: int, cents_per_call: float = 0.012) -> str:
    """Rough spend for the remote tiebreaker.

    A line crop at 384 image tokens plus a short prompt, at V4-Flash pricing,
    is a small fraction of a cent. Reported so the number stays visible rather
    than assumed.
    """
    return f"{calls} call(s), about ${calls * cents_per_call / 100:.4f}"
