"""The pages that are never trained on, so a score means something.

Every page corrected in the editor is written twice: the verified German for
reading, and the same corrections as training pairs for fine-tuning. That is
the loop that makes the recogniser better at this particular hand. It also
destroys the ability to measure it, because scoring a page the model trained
on measures memorisation and reads exactly like accuracy.

So a few pages are held back. They are corrected like any other, but never
enter `groundtruth/`, and they are the only pages where a reported error rate
is a real statement about the book.

Nobody has to choose them. Config can name them explicitly and that always
wins, but when it does not, they are picked here, spread evenly through the
photographed pages, and written down the first time so they never drift. A
holdout that changes as pages are added measures nothing over time, which is
the whole reason config asks for names rather than a count.
"""

from __future__ import annotations

import json
from pathlib import Path

#: Enough to average over a bad page, few enough not to starve training.
DEFAULT_COUNT = 5

#: Below this the book is clearly still being photographed, and pages chosen
#: now would all come from the front of it.
ENOUGH_TO_CHOOSE = 20

RECORD = "holdout.json"


def photographed(raw_dir: Path) -> list[str]:
    """Page ids that have been photographed, in page order."""
    from .projects import IMAGE_SUFFIXES

    if not raw_dir.exists():
        return []
    return sorted({
        path.stem for path in raw_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    })


def choose(pages: list[str], count: int = DEFAULT_COUNT) -> list[str]:
    """Pick `count` pages spread evenly through the book.

    Spread rather than random because a hand changes over a long memoir: the
    pen runs dry, the writing tightens, the writer ages. Five pages clustered
    at the front would measure only how he wrote in the first chapter.

    Deterministic, so the same book gives the same answer and a lost record
    can be rebuilt.
    """
    if not pages:
        return []
    count = min(count, len(pages))
    # Midpoints of `count` equal slices. On a book of any real length this
    # avoids the first and last pages, which are atypical: title pages,
    # endpapers, a hand still warming up. On a handful of pages it cannot,
    # but a handful of pages is not a book being measured.
    step = len(pages) / count
    picked = {pages[min(int(step * (i + 0.5)), len(pages) - 1)] for i in range(count)}
    return sorted(picked)


def record_path(data_root: Path) -> Path:
    return data_root / RECORD


def load_record(data_root: Path) -> list[str]:
    path = record_path(data_root)
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return list(data.get("pages", []))


def save_record(data_root: Path, pages: list[str], reason: str) -> Path:
    path = record_path(data_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"pages": sorted(pages), "chosen": reason}, indent=1),
        encoding="utf-8",
    )
    return path


def resolve(data_root: Path, cfg: dict | None = None,
            count: int = DEFAULT_COUNT) -> tuple[list[str], str]:
    """The held-out pages for this book, and where they came from.

    Order of precedence: what config names, then what was chosen before, then
    a fresh choice which is written down immediately.
    """
    if cfg is None:
        from .config import project

        cfg = project()

    named = list((cfg.get("train", {}) or {}).get("holdout", []) or [])
    if named:
        return sorted(named), "named in config"

    remembered = load_record(data_root)
    if remembered:
        return sorted(remembered), f"chosen earlier, recorded in {RECORD}"

    pages = photographed(data_root / "00_raw")
    if len(pages) < min(ENOUGH_TO_CHOOSE, count):
        # Too early. Returning nothing is right: the guard has nothing to
        # protect yet, and choosing now would pick the only pages that exist.
        return [], f"only {len(pages)} page(s) photographed; too early to choose"

    picked = choose(pages, count)
    reason = f"spread through {len(pages)} photographed page(s)"
    save_record(data_root, picked, reason)
    return picked, reason


def is_held_out(page: str, data_root: Path, cfg: dict | None = None) -> bool:
    pages, _ = resolve(data_root, cfg)
    return page in pages
