"""Page 54 is the normalization fixture.

The pipeline's failure mode is not garbled output, which is obvious. It is
plausible, fluent, modern German that quietly replaces what the writer
actually put on the page. These tests make that failure loud.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from historylator.config import glossary  # noqa: E402

FIXTURE = ROOT / "groundtruth" / "p0054.txt"


def transcription() -> str:
    lines = [
        ln for ln in FIXTURE.read_text(encoding="utf-8").splitlines()
        if not ln.startswith("#")
    ]
    return "\n".join(lines)


# --- the writer's own forms must survive -----------------------------------

WRITER_FORMS = [
    "Ausser",       # not Außer
    "sassen",       # not saßen
    "spassige",     # not spaßige
    "musste",       # not mußte
    "mussten",      # not mußten
    "Sonnabend",    # not Samstag
    "Werst",        # not Werft / Wert
    "Dejouranten",  # not Dejeuner
    "Leutezimmern",
    "Badstube",
    "Kreisstadt",
    "Mägde",
    "Kreuzstich",
    "Mutti",
]


@pytest.mark.parametrize("form", WRITER_FORMS)
def test_writer_form_present(form: str) -> None:
    assert form in transcription(), f"{form!r} missing: something normalized it"


def test_no_eszett_anywhere() -> None:
    """This writer never uses the eszett. One appearing means an engine added it."""
    text = transcription()
    offenders = [ln for ln in text.splitlines() if "ß" in ln]
    assert not offenders, f"eszett introduced on: {offenders}"


def test_kaffe_and_kaffee_both_survive() -> None:
    """The writer spells it both ways on one page. Neither may be harmonized."""
    text = transcription()
    assert "Kaffe " in text or "KaffeKanne" in text, "short form 'Kaffe' lost"
    assert "Kaffee" in text, "long form 'Kaffee' lost"


def test_internal_capitals_kept() -> None:
    text = transcription()
    assert "KaffeKanne" in text
    assert "WachtMeister" in text


def test_line_breaks_not_reflowed() -> None:
    """A diplomatic text keeps the writer's lineation."""
    lines = [ln for ln in transcription().splitlines() if ln.strip()]
    assert len(lines) == 35, f"expected 35 written lines, got {len(lines)}"
    assert lines[0] == "Unsre Mutter schickt mich her,"
    assert lines[-1] == "Zuhörerinnen ."


def test_hyphenation_preserved_where_written() -> None:
    text = transcription()
    assert "geschäftli-" in text, "hyphen at line break was dropped"
    assert "zeig-" in text
    assert "Solda\nten leben" in text, "unhyphenated break was silently joined"


# --- the glossary must catch modernizations --------------------------------


@pytest.mark.parametrize(
    "modern,writer",
    [("Außer", "Ausser"), ("saßen", "sassen"), ("spaßige", "spassige"),
     ("Samstag", "Sonnabend")],
)
def test_glossary_reverses_modernization(modern: str, writer: str) -> None:
    assert glossary().demodernize(modern) == writer


@pytest.mark.parametrize("term", ["Werst", "Dejouranten", "Badstube", "Mägde"])
def test_terms_are_protected(term: str) -> None:
    assert glossary().is_protected(term)


def test_glossary_supplies_notes_for_period_terms() -> None:
    """The target language is explicit at the call site, never inherited."""
    source = "Ausser zwei Dejouranten gingen die Knechte"

    latvian = " ".join(glossary().translation_notes(source, "lv"))
    assert "dežurants" in latvian
    assert "kalps" in latvian

    english = " ".join(glossary().translation_notes(source, "en"))
    assert "duty man" in english
    assert "farmhand" in english
