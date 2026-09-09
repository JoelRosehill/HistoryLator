"""Latvian glossary enforcement.

Latvian declines heavily, so the naive check (does the citation form appear in
the output?) rejects correct translations. These tests pin the stem-matching
behaviour that makes enforcement usable.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from historylator.config import glossary  # noqa: E402

# A real sentence from page 54, plus the terms it must carry into Latvian.
SOURCE = (
    "Nach der Badstube gab es sofort das Abendessen. Ausser zwei Dejouranten "
    "gingen alsdann fast alle Knechte weg. Die Kreisstadt lag 20 Werst von uns."
)


@pytest.mark.parametrize(
    "german,latvian",
    [
        ("Gutshof", "muiža"),
        ("Badstube", "pirts"),
        ("Knecht", "kalps"),
        ("Magd", "kalpone"),
        ("Krug", "krogs"),
        ("Riege", "rija"),
        ("Werst", "verste"),
        ("Dejourant", "dežurants"),
        ("Sonnabend", "sestdiena"),
        ("Predigt", "sprediķis"),
    ],
)
def test_latvian_rendering_is_fixed(german: str, latvian: str) -> None:
    """These are realia words, not stylistic choices. They do not vary by segment."""
    assert glossary().terms[german]["lv"] == latvian


def test_every_term_has_a_latvian_form_and_stem() -> None:
    for term, meta in glossary().terms.items():
        assert "lv" in meta, f"{term} has no Latvian rendering"
        assert "lv_stem" in meta, f"{term} has no Latvian stem"
        assert meta["lv_stem"] in meta["lv"], f"{term}: stem is not a prefix of the form"


def test_inflected_latvian_is_accepted() -> None:
    """The whole point of stems: declined forms must not be flagged as missing."""
    translation = (
        "Pēc pirts uzreiz bija vakariņas. Bez diviem dežurantiem gandrīz visi "
        "kalpi aizgāja. Apriņķa pilsēta atradās divdesmit verstis no mums."
    )
    assert glossary().missing_terms(SOURCE, translation, "lv") == []


def test_paraphrase_is_rejected() -> None:
    """Plausible, fluent, and wrong. Every substituted term must be named."""
    translation = (
        "Pēc saunas uzreiz bija vakariņas. Bez diviem dežurantiem gandrīz visi "
        "strādnieki aizgāja. Pilsēta atradās divdesmit kilometri no mums."
    )
    missing = glossary().missing_terms(SOURCE, translation, "lv")
    assert set(missing) == {"Badstube", "Knecht", "Werst", "Kreisstadt"}


def test_notes_carry_the_latvian_note_when_present() -> None:
    notes = " ".join(glossary().translation_notes("die Riege und der Gutshof", "lv"))
    assert "rija" in notes and "muiža" in notes
    # The Riege note explains why the Latvian is the original word.
    assert "borrowing" in notes


def test_english_still_works_alongside_latvian() -> None:
    """English is deferred, not removed. The same call must serve both."""
    notes = " ".join(glossary().translation_notes("die Badstube", "en"))
    assert "bathhouse" in notes
    assert glossary().expected_terms("die Badstube", "en") == {"Badstube": "bathhouse"}


def test_unknown_language_yields_nothing_rather_than_guessing() -> None:
    assert glossary().translation_notes(SOURCE, "fr") == []
    assert glossary().expected_terms(SOURCE, "fr") == {}
