"""Stage 4: decide what the line actually says, and admit when it is unsure.

The rules are ordered, and the order is the design. Majority voting comes last,
because on the disagreements that matter most it gives the wrong answer: a
vision model's modern spelling is fluent, confident, and will out-vote the
faithful reading whenever a second generative engine agrees with it. So the two
guards run first and can overrule a majority.

Nothing here silently resolves a genuine ambiguity. A decision that needed a
guard is still flagged for the human, because a guard is a safe default, not
evidence about what is on the page.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from .align import Column, align
from .config import Glossary, glossary
from .engines.base import LineReading


class Reason(str, Enum):
    UNANIMOUS = "unanimous"
    PROTECTED_TERM = "protected-term"
    ORTHOGRAPHY_GUARD = "orthography-guard"
    MAJORITY = "majority"
    TIEBREAK = "tiebreak"
    UNRESOLVED = "unresolved"


#: Confidence attached to each outcome. A guarded decision is deliberately kept
#: below the review threshold: the guard chose safely, it did not read the page.
CONFIDENCE = {
    Reason.UNANIMOUS: 0.99,
    Reason.MAJORITY: 0.93,
    Reason.TIEBREAK: 0.88,
    Reason.PROTECTED_TERM: 0.80,
    Reason.ORTHOGRAPHY_GUARD: 0.80,
    Reason.UNRESOLVED: 0.40,
}


@dataclass
class Decision:
    """The outcome for one aligned column."""

    index: int
    chosen: str
    reason: Reason
    variants: dict[str, str] = field(default_factory=dict)
    confidence: float = 0.0

    @property
    def disputed(self) -> bool:
        return self.reason is not Reason.UNANIMOUS


@dataclass
class LineDecision:
    line_index: int
    decisions: list[Decision] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(d.chosen for d in self.decisions if d.chosen)

    @property
    def confidence(self) -> float:
        if not self.decisions:
            return 0.0
        return min(d.confidence for d in self.decisions)

    @property
    def disputed(self) -> list[Decision]:
        return [d for d in self.decisions if d.disputed]

    def needs_review(self, threshold: float) -> bool:
        return self.confidence < threshold


def _strip(token: str) -> str:
    return token.strip(".,;:!?\"'()[]„“»«")


def _protected_variant(column: Column, gloss: Glossary) -> str | None:
    """A variant that is a protected term, where the others are not.

    Period vocabulary is the first thing a language model replaces, and the
    replacement is always the more ordinary word. So when exactly one reading is
    a glossary term, it is the reading that came off the page.
    """
    protected = [v for v in column.readings if gloss.is_protected(_strip(v))]
    if len(protected) == 1 and len(column.readings) > 1:
        return protected[0]
    return None


def _older_variant(column: Column, gloss: Glossary) -> str | None:
    """Where one variant is merely the modern spelling of another, take the older.

    This is the documented failure mode of vision models on historical text:
    'Ausser' becomes 'Außer', 'sassen' becomes 'saßen'. Both are real German and
    only one is on the page.
    """
    for candidate in column.readings:
        demodernized = gloss.demodernize(_strip(candidate))
        if not demodernized:
            continue
        for other in column.readings:
            if other is candidate:
                continue
            if _strip(other) == demodernized:
                return other
    return None


def adjudicate_column(column: Column, gloss: Glossary) -> Decision:
    if column.unanimous:
        chosen = column.text
        return Decision(column.index, chosen, Reason.UNANIMOUS, dict(column.variants),
                        CONFIDENCE[Reason.UNANIMOUS])

    # Guards first: they exist precisely to overrule a confident majority.
    #
    # Orthography before protection, and the order is load-bearing. Where one
    # variant is the modern spelling of another, that settles it outright. The
    # protection check cannot decide these: the modernised form is often the
    # ordinary dictionary spelling and may itself be the glossary headword, in
    # which case protection would actively choose against the writer.
    older = _older_variant(column, gloss)
    if older is not None:
        return Decision(column.index, older, Reason.ORTHOGRAPHY_GUARD,
                        dict(column.variants), CONFIDENCE[Reason.ORTHOGRAPHY_GUARD])

    protected = _protected_variant(column, gloss)
    if protected is not None:
        return Decision(column.index, protected, Reason.PROTECTED_TERM,
                        dict(column.variants), CONFIDENCE[Reason.PROTECTED_TERM])

    top = column.text
    if column.votes(top) > len(column.variants) / 2:
        reason = Reason.TIEBREAK if "api" in column.variants else Reason.MAJORITY
        return Decision(column.index, top, reason, dict(column.variants), CONFIDENCE[reason])

    return Decision(column.index, top, Reason.UNRESOLVED, dict(column.variants),
                    CONFIDENCE[Reason.UNRESOLVED])


def adjudicate_line(
    line_index: int, readings: list[LineReading], gloss: Glossary | None = None
) -> LineDecision:
    """Combine every engine's reading of one line into a single decision."""
    gloss = gloss or glossary()
    result = LineDecision(line_index=line_index)
    result.errors = [f"{r.engine}: {r.error}" for r in readings if r.error]

    usable = {r.engine: r.text for r in readings if r.ok}
    if not usable:
        result.decisions = []
        return result

    for column in align(usable):
        result.decisions.append(adjudicate_column(column, gloss))
    return result


def needs_tiebreak(decision: LineDecision) -> bool:
    """Whether calling the remote engine on this line would change anything.

    Only unresolved columns benefit. A column settled by a guard is already
    decided and going to a human regardless, so paying for a third opinion on it
    buys nothing.
    """
    return any(d.reason is Reason.UNRESOLVED for d in decision.decisions)


def summarise(decisions: list[LineDecision], threshold: float = 0.90) -> dict:
    """Page-level counts, for the run log and the pilot gate."""
    columns = sum(len(d.decisions) for d in decisions)
    disputed = sum(len(d.disputed) for d in decisions)
    by_reason: dict[str, int] = {}
    for line in decisions:
        for decision in line.decisions:
            by_reason[decision.reason.value] = by_reason.get(decision.reason.value, 0) + 1
    return {
        "lines": len(decisions),
        "words": columns,
        "disputed_words": disputed,
        "disagreement_rate": (disputed / columns) if columns else 0.0,
        "lines_needing_review": sum(1 for d in decisions if d.needs_review(threshold)),
        "by_reason": by_reason,
    }
