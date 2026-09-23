"""Take the reviewer's answers back in, and turn them into ground truth.

This is the step that makes the human's time compound. Without it a review
session produces a JSON file that nobody reads: the corrections never reach the
text, and the fine-tuning loop that the whole precision argument depends on has
no data to start from. Every confirmed line here is one line of training
material for a model that will make the next thirty pages easier.

Verified text is the most expensive artifact in the project, measured in a
relative's attention rather than GPU hours, so overwriting it is deliberate and
noisy rather than silent.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)


@dataclass
class IngestResult:
    page: str
    confirmed: int = 0
    edited: int = 0
    unsure: int = 0
    untouched: int = 0
    changed_lines: list[int] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def verified_lines(self) -> int:
        return self.confirmed + self.edited + self.untouched

    def summary(self) -> str:
        return (
            f"{self.page}: {self.confirmed} confirmed, {self.edited} edited, "
            f"{self.unsure} left unsure, {self.untouched} already agreed"
        )


def load_answers(path: Path) -> tuple[str, dict[str, dict]]:
    """Read the file the review tool downloads."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if "answers" not in data:
        raise ValueError(f"{path} is not a review file: no 'answers' key")
    return str(data.get("page", "")), data["answers"]


def apply_answers(consensus: dict, answers: dict[str, dict]) -> IngestResult:
    """Overlay the reviewer's decisions onto a page's adjudicated lines.

    Three actions, and the third is the important one. `unsure` is not a
    failure to answer: it is the reviewer saying the page does not support a
    reading, which is real information. Those lines keep their machine text but
    are never promoted to ground truth, so an uncertain line can never end up
    teaching the model.
    """
    page = consensus["page"]
    result = IngestResult(page=page)

    unsure_lines: set[int] = set()
    for line in consensus["lines"]:
        index = line["index"]
        answer = answers.get(f"{page}:{index}")

        if answer is None:
            # Either unanimous, or queued and not reached. Both keep the
            # machine reading; only the first counts as verified.
            if line["confidence"] >= 0.95:
                result.untouched += 1
            else:
                result.warnings.append(f"line {index} was queued but not answered")
                unsure_lines.add(index)
            continue

        action = answer.get("action")
        text = (answer.get("text") or "").strip()

        if action == "unsure" or not text:
            result.unsure += 1
            unsure_lines.add(index)
            continue

        if text != line["text"]:
            result.changed_lines.append(index)
        line["text"] = text
        line["confidence"] = 1.0
        line["verified"] = True
        if action == "edit":
            result.edited += 1
        else:
            result.confirmed += 1

    consensus["unverified_lines"] = sorted(unsure_lines)
    return result


def diplomatic_text(consensus: dict) -> str:
    """The page as written, one source line per line.

    Lines the reviewer could not settle are marked rather than dropped. A gap
    that is visible can be returned to; a gap that is silent becomes a sentence
    that reads fine and is wrong.
    """
    unverified = set(consensus.get("unverified_lines", []))
    out: list[str] = []
    for line in consensus["lines"]:
        text = line["text"]
        if line["index"] in unverified:
            text = f"{text}  [unverified]"
        out.append(text)
    return "\n".join(out)


def training_pairs(consensus: dict, layout_dir: Path) -> list[dict]:
    """Verified lines paired with their crops, as fine-tuning material.

    Only lines a human confirmed, or that every engine agreed on, are included.
    A guess in the training set teaches the guess.
    """
    page = consensus["page"]
    unverified = set(consensus.get("unverified_lines", []))
    pairs: list[dict] = []
    for line in consensus["lines"]:
        index = line["index"]
        if index in unverified:
            continue
        if not (line.get("verified") or line["confidence"] >= 0.95):
            continue
        crop = layout_dir / page / f"line_{index:03d}.png"
        pairs.append({
            "page": page,
            "line": index,
            "image": str(crop.relative_to(crop.parents[2])) if crop.exists() else "",
            "text": line["text"],
            "source": "human" if line.get("verified") else "unanimous",
        })
    return pairs


def ingest_review(
    answers_path: Path,
    consensus_dir: Path,
    verified_dir: Path,
    groundtruth_dir: Path,
    layout_dir: Path,
    force: bool = False,
    held_out: list[str] | None = None,
) -> IngestResult:
    """Apply one review file and write the verified page plus training pairs.

    A page in `held_out` gets its verified text like any other and no training
    pairs at all. That is the whole holdout mechanism: the corrections are
    kept, so there is something to score against, and withheld from training,
    so the score is not measuring memorisation. It is enforced here because
    here is the only place training pairs are written, and the failure is
    silent and irreversible: once a page is in `groundtruth/` it can never
    honestly be scored again.
    """
    page, answers = load_answers(answers_path)

    consensus_path = consensus_dir / f"{page}.json"
    if not consensus_path.exists():
        raise FileNotFoundError(
            f"no adjudicated page at {consensus_path}; the review file names "
            f"page {page!r}"
        )
    consensus = json.loads(consensus_path.read_text(encoding="utf-8"))

    out_path = verified_dir / f"{page}.txt"
    previous = out_path.read_text(encoding="utf-8") if out_path.exists() else None

    result = apply_answers(consensus, answers)
    text = diplomatic_text(consensus)

    if previous is not None and previous != text and not force:
        differing = sum(1 for a, b in zip(previous.splitlines(), text.splitlines()) if a != b)
        raise FileExistsError(
            f"{out_path} already exists and {differing} line(s) would change. "
            "Re-run with --force if that is intended."
        )

    verified_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text + "\n", encoding="utf-8")

    consensus_path.write_text(
        json.dumps(consensus, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if page in set(held_out or []):
        result.warnings.append(
            f"{page} is a held-out page: verified text written, no training "
            "pairs. It stays unseen by training so it can be scored honestly."
        )
        log.info("%s: held out, no training pairs written", page)
        return result

    pairs = training_pairs(consensus, layout_dir)
    groundtruth_dir.mkdir(parents=True, exist_ok=True)
    (groundtruth_dir / f"{page}.lines.json").write_text(
        json.dumps({"page": page, "pairs": pairs}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    log.info("%s: %d training pair(s)", page, len(pairs))
    return result


def count_groundtruth(groundtruth_dir: Path) -> tuple[int, int]:
    """Pages and lines available for fine-tuning, for the retrain decision."""
    pages = sorted(groundtruth_dir.glob("*.lines.json"))
    lines = 0
    for path in pages:
        data = json.loads(path.read_text(encoding="utf-8"))
        lines += len(data.get("pairs", []))
    return len(pages), lines
