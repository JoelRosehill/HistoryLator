"""Measure how well the pipeline actually reads, on pages it has never seen.

Without this, fine-tuning is unfalsifiable. A model retrained on its own output
will score beautifully against the pages it memorised and may be worse on
everything else, and nothing in the pipeline would notice.

So the only number this module will report is against held-out pages: pages
with verified text that were deliberately kept out of `groundtruth/`. Asking it
to score a page that was trained on is refused rather than answered, because a
number that flatters is worse than no number.
"""

from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from .config import project


def levenshtein(a: list[str] | str, b: list[str] | str) -> int:
    """Edit distance, over characters or over tokens."""
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)

    previous = list(range(len(b) + 1))
    for i, item_a in enumerate(a, 1):
        current = [i]
        for j, item_b in enumerate(b, 1):
            current.append(min(
                previous[j] + 1,            # deletion
                current[j - 1] + 1,         # insertion
                previous[j - 1] + (item_a != item_b),  # substitution
            ))
        previous = current
    return previous[-1]


def normalise(text: str, ignore_case: bool = False) -> str:
    """Prepare text for comparison without hiding the errors that matter.

    Whitespace is collapsed and Unicode is composed, because neither carries
    meaning here. Case and orthography are left alone: this writer's `ss` and a
    model's eszett are exactly the difference worth measuring, and folding them
    together would report the pipeline's central failure as a success.
    """
    text = unicodedata.normalize("NFC", text)
    text = " ".join(text.split())
    return text.lower() if ignore_case else text


@dataclass
class PageScore:
    page: str
    cer: float
    wer: float
    characters: int
    words: int
    char_errors: int
    word_errors: int


@dataclass
class Evaluation:
    scores: list[PageScore] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def cer(self) -> float:
        total = sum(s.characters for s in self.scores)
        return sum(s.char_errors for s in self.scores) / total if total else 0.0

    @property
    def wer(self) -> float:
        total = sum(s.words for s in self.scores)
        return sum(s.word_errors for s in self.scores) / total if total else 0.0

    def summary(self) -> str:
        if not self.scores:
            return "no held-out pages to score"
        return (
            f"{len(self.scores)} held-out page(s): "
            f"CER {self.cer:.2%}, WER {self.wer:.2%}"
        )


def score_page(reference: str, hypothesis: str, page: str = "") -> PageScore:
    """Character and word error rate for one page against its verified text."""
    ref = normalise(reference)
    hyp = normalise(hypothesis)
    ref_words, hyp_words = ref.split(), hyp.split()

    char_errors = levenshtein(ref, hyp)
    word_errors = levenshtein(ref_words, hyp_words)

    return PageScore(
        page=page,
        cer=char_errors / len(ref) if ref else 0.0,
        wer=word_errors / len(ref_words) if ref_words else 0.0,
        characters=len(ref),
        words=len(ref_words),
        char_errors=char_errors,
        word_errors=word_errors,
    )


def trained_pages(groundtruth_dir: Path) -> set[str]:
    """Pages whose lines are in the training set, and so cannot be scored."""
    return {path.name.split(".")[0] for path in groundtruth_dir.glob("*.lines.json")}


def machine_text(consensus_path: Path) -> str:
    data = json.loads(consensus_path.read_text(encoding="utf-8"))
    return "\n".join(line["text"] for line in data["lines"])


def evaluate(
    verified_dir: Path,
    consensus_dir: Path,
    groundtruth_dir: Path,
    holdout: list[str] | None = None,
) -> Evaluation:
    """Score machine output against verified text, on held-out pages only."""
    result = Evaluation()
    trained = trained_pages(groundtruth_dir)
    wanted = set(holdout or project().get("train", {}).get("holdout", []) or [])

    for path in sorted(verified_dir.glob("*.txt")):
        page = path.stem
        if wanted and page not in wanted:
            continue

        if page in trained:
            # Refused rather than answered. A score against a page the model was
            # trained on measures memorisation, and reads as if it measured skill.
            result.skipped.append(page)
            result.warnings.append(
                f"{page} is in the training set; scoring it would measure "
                "memorisation, not accuracy"
            )
            continue

        consensus_path = consensus_dir / f"{page}.json"
        if not consensus_path.exists():
            result.skipped.append(page)
            result.warnings.append(f"{page} has no machine output to compare")
            continue

        reference = path.read_text(encoding="utf-8").replace("  [unverified]", "")
        result.scores.append(score_page(reference, machine_text(consensus_path), page))

    if not result.scores and not wanted:
        result.warnings.append(
            "no held-out pages, so there is nothing here that can be scored "
            "honestly. Five are chosen automatically once about 20 pages have "
            "been photographed; until then, or if you would rather pick them "
            "yourself, name them in train.holdout in config/project.yaml."
        )
    return result


def compare(current: Evaluation, previous_path: Path) -> list[str]:
    """Report the change since the last run, so a regression is visible."""
    if not previous_path.exists() or not current.scores:
        return []
    previous = json.loads(previous_path.read_text(encoding="utf-8"))
    lines = []
    for label, now, before in (
        ("CER", current.cer, previous.get("cer")),
        ("WER", current.wer, previous.get("wer")),
    ):
        if before is None:
            continue
        delta = now - before
        direction = "worse" if delta > 0.0005 else "better" if delta < -0.0005 else "unchanged"
        lines.append(f"{label} {before:.2%} -> {now:.2%} ({direction})")
    return lines


def write_scores(evaluation: Evaluation, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "cer": evaluation.cer,
                "wer": evaluation.wer,
                "pages": [
                    {
                        "page": s.page, "cer": s.cer, "wer": s.wer,
                        "characters": s.characters, "words": s.words,
                    }
                    for s in evaluation.scores
                ],
                "skipped": evaluation.skipped,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return path
