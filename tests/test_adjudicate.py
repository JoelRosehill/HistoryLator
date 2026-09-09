"""Alignment and adjudication.

This is where the project's central claim is enforced, so the tests are written
around the failure it exists to prevent: fluent modern German out-voting the
words that are actually on the page.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from historylator.adjudicate import (  # noqa: E402
    Reason, adjudicate_line, needs_tiebreak, summarise,
)
from historylator.align import align, choose_reference, disagreement_rate, tokenize  # noqa: E402
from historylator.engines.base import LineReading  # noqa: E402


def read(**engines: str) -> list[LineReading]:
    """Readings in priority order; kraken first so it wins bare ties."""
    return [LineReading(name, text, 0.9) for name, text in engines.items()]


# --- alignment -------------------------------------------------------------


def test_identical_readings_align_to_unanimous_columns() -> None:
    columns = align({"kraken": "Nach der Badstube", "vlm": "Nach der Badstube"})
    assert len(columns) == 3
    assert all(c.unanimous for c in columns)
    assert disagreement_rate(columns) == 0.0


def test_substitution_is_isolated_to_one_column() -> None:
    columns = align({"kraken": "20 Werst von uns", "vlm": "20 Werft von uns"})
    disputed = [c for c in columns if not c.unanimous]
    assert len(disputed) == 1
    assert disputed[0].readings == {"Werst", "Werft"}


def test_insertion_does_not_shift_the_rest_of_the_line() -> None:
    """An extra word must not make every following word look disputed."""
    columns = align({
        "kraken": "gingen alle Knechte weg",
        "vlm": "gingen dann alle Knechte weg",
    })
    assert sum(1 for c in columns if not c.unanimous) <= 2
    assert any(c.variants.get("vlm") == "dann" for c in columns)


def test_deletion_is_recorded_as_absence() -> None:
    columns = align({"kraken": "fast alle Knechte", "vlm": "alle Knechte"})
    missing = [c for c in columns if "vlm" not in c.variants]
    assert len(missing) == 1
    assert missing[0].variants["kraken"] == "fast"


def test_reference_is_the_most_typical_reading_not_the_first() -> None:
    """Aligning to an outlier invents disagreements that are that engine's drift."""
    readings = {
        "outlier": "vollig anderer text hier",
        "kraken": "Sie sassen auf der Wiese",
        "vlm": "Sie sassen auf der Wiese",
    }
    assert choose_reference(readings) in {"kraken", "vlm"}


def test_empty_and_single_readings_are_safe() -> None:
    assert align({}) == []
    assert align({"kraken": "   "}) == []
    assert len(align({"kraken": "one two three"})) == 3
    assert tokenize("  a  b ") == ["a", "b"]


# --- the guards ------------------------------------------------------------


def test_protected_term_beats_a_plausible_substitution() -> None:
    result = adjudicate_line(0, read(kraken="20 Werst von uns", vlm="20 Werft von uns"))
    assert result.text == "20 Werst von uns"
    assert result.disputed[0].reason is Reason.PROTECTED_TERM


def test_protected_term_beats_a_majority() -> None:
    """Two generative engines agreeing on the ordinary word must not win.

    This is the case majority voting gets wrong, and the reason the guards run
    before the vote rather than after it.
    """
    result = adjudicate_line(
        0, read(kraken="zwei Dejouranten gingen", vlm="zwei Dejeuner gingen",
                api="zwei Dejeuner gingen")
    )
    assert "Dejouranten" in result.text
    assert result.disputed[0].reason is Reason.PROTECTED_TERM


@pytest.mark.parametrize(
    "old,modern",
    [("sassen", "saßen"), ("Ausser", "Außer"), ("spassige", "spaßige"),
     ("musste", "mußte")],
)
def test_orthography_guard_keeps_the_writer_form(old: str, modern: str) -> None:
    result = adjudicate_line(0, read(kraken=f"und {old} dort", vlm=f"und {modern} dort"))
    assert old in result.text
    assert modern not in result.text
    assert result.disputed[0].reason is Reason.ORTHOGRAPHY_GUARD


def test_a_term_covered_by_both_guards_still_resolves_correctly() -> None:
    """Sonnabend is both a protected term and a modernization target.

    Which guard fires is an implementation detail. That the writer's word
    survives, and that the line still goes to a human, is not.
    """
    result = adjudicate_line(0, read(kraken="am Sonnabend abend", vlm="am Samstag abend"))
    assert "Sonnabend" in result.text
    assert "Samstag" not in result.text
    assert result.disputed[0].reason in {Reason.PROTECTED_TERM, Reason.ORTHOGRAPHY_GUARD}
    assert result.needs_review(threshold=0.90)


def test_orthography_guard_works_regardless_of_engine_order() -> None:
    """The older form wins because it is older, not because kraken is listed first."""
    result = adjudicate_line(0, read(vlm="und saßen dort", kraken="und sassen dort"))
    assert "sassen" in result.text


def test_guarded_decisions_stay_below_the_review_threshold() -> None:
    """A guard is a safe default, not evidence. It must not close the question."""
    result = adjudicate_line(0, read(kraken="die Badstube", vlm="das Badezimmer"))
    assert result.needs_review(threshold=0.90)


# --- voting and escalation -------------------------------------------------


def test_majority_settles_an_ordinary_disagreement() -> None:
    result = adjudicate_line(
        0, read(kraken="wieder zu hause", vlm="wieder zu Hause", api="wieder zu hause")
    )
    assert result.text == "wieder zu hause"
    assert result.disputed[0].reason is Reason.TIEBREAK


def test_genuine_ambiguity_is_left_unresolved_and_escalated() -> None:
    result = adjudicate_line(0, read(kraken="manch spassige Geschichte",
                                     vlm="manch lustige Geschichte"))
    assert result.disputed[0].reason is Reason.UNRESOLVED
    assert needs_tiebreak(result)
    assert result.confidence < 0.5


def test_tiebreak_is_not_requested_when_guards_already_decided() -> None:
    """Paying for a third opinion on a settled column buys nothing."""
    result = adjudicate_line(0, read(kraken="20 Werst von uns", vlm="20 Werft von uns"))
    assert not needs_tiebreak(result)


def test_unanimous_lines_need_no_review() -> None:
    result = adjudicate_line(0, read(kraken="Nach der Badstube", vlm="Nach der Badstube"))
    assert result.confidence > 0.95
    assert not result.needs_review(threshold=0.90)
    assert result.disputed == []


# --- failure handling ------------------------------------------------------


def test_engine_error_is_recorded_and_the_rest_still_reads() -> None:
    readings = [
        LineReading("kraken", "Nach der Badstube", 0.9),
        LineReading("vlm", "", error="CUDA out of memory"),
    ]
    result = adjudicate_line(0, readings)
    assert result.text == "Nach der Badstube"
    assert "CUDA out of memory" in result.errors[0]


def test_all_engines_failing_yields_nothing_rather_than_a_guess() -> None:
    readings = [
        LineReading("kraken", "", error="model missing"),
        LineReading("vlm", "", error="connection refused"),
    ]
    result = adjudicate_line(0, readings)
    assert result.text == ""
    assert result.confidence == 0.0
    assert len(result.errors) == 2


def test_summary_counts_reasons() -> None:
    lines = [
        adjudicate_line(0, read(kraken="Nach der Badstube", vlm="Nach der Badstube")),
        adjudicate_line(1, read(kraken="20 Werst weit", vlm="20 Werft weit")),
        adjudicate_line(2, read(kraken="manch spassige Geschichte", vlm="manch lustige Geschichte")),
    ]
    stats = summarise(lines)
    assert stats["lines"] == 3
    assert stats["by_reason"]["protected-term"] == 1
    assert stats["by_reason"]["unresolved"] == 1
    assert stats["lines_needing_review"] == 2
    assert 0 < stats["disagreement_rate"] < 0.5


def test_orthography_guard_outranks_protection() -> None:
    """A regression, and the reason the guards run in the order they do.

    The writer spells it 'WachtMeister'. The glossary headword is the ordinary
    'Wachtmeister', which is also exactly what a model produces. With the
    protection check running first it fired on the *modernised* variant, because
    that was the one matching the glossary, and so actively chose against the
    writer. Orthography settles it before protection ever looks.
    """
    result = adjudicate_line(
        0, read(kraken="von dem WachtMeister vertreten", vlm="von dem Wachtmeister vertreten")
    )
    assert "WachtMeister" in result.text
    assert result.disputed[0].reason is Reason.ORTHOGRAPHY_GUARD


def test_internal_capitals_survive_a_majority() -> None:
    result = adjudicate_line(
        0,
        read(kraken="die kleine KaffeKanne tragen",
             vlm="die kleine Kaffeekanne tragen",
             api="die kleine Kaffeekanne tragen"),
    )
    assert "KaffeKanne" in result.text
