"""Stage 7 compose, error measurement, marker guarding, and place names.

Page 54 is the fixture throughout, because it happens to contain both of the
awkward cases these modules exist to handle: a hyphenated line break and an
unhyphenated one, on the same page, by the same hand.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from historylator import evaluate as ev  # noqa: E402
from historylator.compose import (  # noqa: E402
    SourceLine, compose, join_wrapped, starts_paragraph,
)
from historylator.config import glossary  # noqa: E402
from historylator.validate import (  # noqa: E402
    count_markers, markers_preserved, validate_latvian,
)


def lines(*items: tuple[str, int] | tuple[str, int, int]) -> list[SourceLine]:
    out = []
    for item in items:
        text, index = item[0], item[1]
        left = item[2] if len(item) > 2 else None
        out.append(SourceLine(page="p0054", index=index, text=text, left=left))
    return out


# --- joining wrapped lines -------------------------------------------------


def test_hyphenated_break_joins_into_one_word() -> None:
    assert join_wrapped("hatten sie geschäftli-", "ches zu erledigen") == (
        "hatten sie geschäftliches zu erledigen"
    )


def test_unhyphenated_break_keeps_the_space() -> None:
    """The same page breaks a word both ways. Neither rule can be the only one."""
    assert join_wrapped("aus seinem Solda", "ten leben erzählte") == (
        "aus seinem Solda ten leben erzählte"
    )


def test_an_em_dash_is_not_a_hyphenation_mark() -> None:
    assert join_wrapped("in die umliegenden Dörfer. —", "In unseren") == (
        "in die umliegenden Dörfer. — In unseren"
    )


# --- paragraph boundaries --------------------------------------------------


def test_sentence_end_plus_capital_starts_a_paragraph() -> None:
    assert starts_paragraph("dem frischen Gebäck hinterdrein trugen.", "Sonntags fuhren")


def test_trailing_dash_after_the_stop_still_counts() -> None:
    """Page 54 ends a paragraph 'Dörfer. —'. Without the dash class it is missed."""
    assert starts_paragraph("in die umliegenden Dörfer. —", "In unseren Leutezimmern")


def test_a_mid_sentence_line_break_does_not_split() -> None:
    assert not starts_paragraph("Zur Strafe für diese Neckerei musste er die kleine",
                                "KaffeKanne tragen während wir")


def test_a_stop_followed_by_lowercase_does_not_split() -> None:
    assert not starts_paragraph("es war 20 Werst.", "von uns entfernt")


def test_opening_quote_does_not_hide_the_capital() -> None:
    assert starts_paragraph("und sagte es laut.", "„ Ob der Kaffe fertig wär.")


def test_paragraphs_group_and_carry_anchors() -> None:
    result = compose(lines(
        ("Sonntags fuhren die beiden Herrn meistens", 7),
        ("schon frühe in die nächste Kreisstadt.", 8),
        ("In der Zeit ihrer Abwesenheit wurden sie", 9),
        ("von dem WachtMeister vertreten.", 10),
    ))
    assert len(result) == 2
    assert result[0].anchor == "p0054:7-8"
    assert result[1].text.startswith("In der Zeit")


def test_paragraphs_cross_page_boundaries() -> None:
    """A sentence starting on 54 finishes on 55; running out of page is not an end."""
    spanning = [
        SourceLine("p0054", 34, "Am Sonntag morgen nach dem Kaffee las mein Vater"),
        SourceLine("p0055", 0, "immer eine Predigt."),
    ]
    result = compose(spanning)
    assert len(result) == 1
    assert result[0].pages == ["p0054", "p0055"]
    assert result[0].anchor == "p0054:34-p0055:0"


def test_unindented_boundaries_are_flagged_individually() -> None:
    """A regression: notes accumulated, so every paragraph reported the first one's."""
    result = compose(lines(
        ("Erster Absatz endet hier.", 0, 200),
        ("Zweiter Absatz ohne Einzug.", 1, 10),
        ("Dritter Absatz ohne Einzug.", 2, 10),
        ("Vierter mit Einzug beginnt.", 3, 260),
        ("Fuellzeile eins", 4, 150),
        ("Fuellzeile zwei", 5, 150),
        ("Fuellzeile drei", 6, 150),
    ))
    flagged = [p for p in result if p.confidence < 1.0]
    assert len(flagged) >= 2
    for paragraph in flagged:
        assert len(paragraph.notes) == 1, "notes accumulated across boundaries"
        assert str(paragraph.lines[0][1]) in paragraph.notes[0]


def test_compose_of_nothing_is_empty_not_an_error() -> None:
    assert compose([]) == []


# --- uncertainty markers ---------------------------------------------------


def test_counting_markers() -> None:
    assert count_markers("ein [?] Wort und ein [??] Wort") == 2
    assert count_markers("keine Markierungen") == 0


def test_filling_in_an_illegible_word_is_rejected() -> None:
    """The last unguarded hole: fluent Latvian standing where evidence ran out."""
    ok, note = markers_preserved("Nach der [?] gab es Abendessen",
                                 "Pēc pirts bija vakariņas")
    assert not ok
    assert "uncertainty lost" in note


def test_copying_markers_through_is_accepted() -> None:
    ok, note = markers_preserved("Nach der [?] gab es Abendessen",
                                 "Pēc [?] bija vakariņas")
    assert ok and note == ""


def test_adding_a_marker_warns_but_does_not_fail() -> None:
    """Excess caution is not the failure mode worth blocking on."""
    ok, note = markers_preserved("Nach der Badstube", "Pēc [?] pirts")
    assert ok
    assert "added" in note


def test_validation_fails_a_translation_that_swallowed_a_marker() -> None:
    source = ("Nach der [?] gab es sofort das Abendessen und die Knechte "
              "gingen weg zu ihren Angehörigen in den Dörfern.")
    filled = ("Pēc pirts uzreiz bija vakariņas un kalpi aizgāja pie saviem "
              "piederīgajiem ciemos.")
    result = validate_latvian(source, filled)
    assert not result.ok
    assert any("uncertainty lost" in w for w in result.warnings)


def test_the_prompt_tells_the_model_about_markers() -> None:
    from historylator.translate import SEED_EXEMPLARS, Segment, build_prompt

    prompt = build_prompt(Segment(0, "Der [?] Mann"), glossary())
    assert "[?]" in prompt
    # And an exemplar demonstrates it, which a base model learns from far more
    # reliably than from the instruction.
    assert any("[?]" in target for _, target in SEED_EXEMPLARS)


# --- place names -----------------------------------------------------------


@pytest.mark.parametrize(
    "german,latvian",
    [("Riga", "Rīga"), ("Wenden", "Cēsis"), ("Wolmar", "Valmiera"),
     ("Mitau", "Jelgava"), ("Dorpat", "Tartu"), ("Düna", "Daugava"),
     ("Livland", "Vidzeme"), ("Kurland", "Kurzeme")],
)
def test_baltic_place_doublets(german: str, latvian: str) -> None:
    assert glossary().terms[german]["lv"] == latvian
    assert glossary().kinds[german] == "places"


def test_declined_place_names_pass_enforcement() -> None:
    source = "Sie fuhren nach Wenden und über die Düna nach Riga in Livland."
    good = "Viņi devās uz Cēsīm un pāri Daugavai uz Rīgu Vidzemē."
    assert glossary().missing_terms(source, good, "lv") == []


def test_transliterated_german_place_names_are_caught() -> None:
    """Left alone, a model invents a town that does not exist."""
    source = "Sie fuhren nach Wenden und über die Düna nach Riga in Livland."
    bad = "Viņi devās uz Vendenu un pāri Dinai uz Rīgu Līvzemē."
    assert set(glossary().missing_terms(source, bad, "lv")) == {"Wenden", "Düna", "Livland"}


def test_people_section_exists_and_is_empty_until_the_book_names_someone() -> None:
    assert "people" not in set(glossary().kinds.values())


# --- error measurement -----------------------------------------------------


def test_levenshtein_basics() -> None:
    assert ev.levenshtein("kitten", "sitting") == 3
    assert ev.levenshtein("same", "same") == 0
    assert ev.levenshtein("", "abc") == 3
    assert ev.levenshtein(["a", "b"], ["a", "c"]) == 1


def test_perfect_transcription_scores_zero() -> None:
    text = "Ausser zwei Dejouranten gingen alle Knechte weg"
    score = ev.score_page(text, text)
    assert score.cer == 0.0 and score.wer == 0.0


def test_one_wrong_word_shows_in_both_rates() -> None:
    score = ev.score_page("20 Werst von uns", "20 Werft von uns")
    assert 0 < score.cer < 0.1
    assert score.wer == pytest.approx(0.25)


def test_normalisation_keeps_the_errors_that_matter() -> None:
    """Folding orthography would report the pipeline's central failure as success."""
    assert ev.normalise("Sie  sassen   dort") == "Sie sassen dort"
    assert ev.normalise("sassen") != ev.normalise("saßen")
    assert ev.score_page("Sie sassen", "Sie saßen").cer > 0


def test_scoring_a_trained_page_is_refused_not_answered(tmp_path: Path) -> None:
    """A score against a memorised page reads exactly like a score against skill."""
    verified = tmp_path / "verified"
    consensus = tmp_path / "consensus"
    groundtruth = tmp_path / "groundtruth"
    for d in (verified, consensus, groundtruth):
        d.mkdir()

    (verified / "p0054.txt").write_text("Ausser zwei Dejouranten\n", encoding="utf-8")
    (consensus / "p0054.json").write_text(
        json.dumps({"lines": [{"text": "Ausser zwei Dejouranten"}]}), encoding="utf-8")
    (groundtruth / "p0054.lines.json").write_text(
        json.dumps({"page": "p0054", "pairs": []}), encoding="utf-8")

    result = ev.evaluate(verified, consensus, groundtruth)
    assert result.scores == []
    assert "p0054" in result.skipped
    assert any("memorisation" in w for w in result.warnings)


def test_a_held_out_page_is_scored(tmp_path: Path) -> None:
    verified = tmp_path / "verified"
    consensus = tmp_path / "consensus"
    groundtruth = tmp_path / "groundtruth"
    for d in (verified, consensus, groundtruth):
        d.mkdir()

    (verified / "p0060.txt").write_text("Ausser zwei Dejouranten\n", encoding="utf-8")
    (consensus / "p0060.json").write_text(
        json.dumps({"lines": [{"text": "Außer zwei Dejeuner"}]}), encoding="utf-8")

    result = ev.evaluate(verified, consensus, groundtruth)
    assert len(result.scores) == 1
    assert result.scores[0].page == "p0060"
    assert result.cer > 0


def test_no_holdout_configured_is_called_out(tmp_path: Path) -> None:
    for name in ("verified", "consensus", "groundtruth"):
        (tmp_path / name).mkdir()
    result = ev.evaluate(tmp_path / "verified", tmp_path / "consensus",
                         tmp_path / "groundtruth")
    assert any("held-out" in w for w in result.warnings)


def test_regression_against_the_previous_run_is_reported(tmp_path: Path) -> None:
    previous = tmp_path / "scores.json"
    previous.write_text(json.dumps({"cer": 0.02, "wer": 0.08}), encoding="utf-8")

    current = ev.Evaluation(scores=[ev.PageScore("p0060", 0.05, 0.12, 100, 20, 5, 2)])
    report = " ".join(ev.compare(current, previous))
    assert "worse" in report
