"""Stage 8 translation.

The primary model is a base model, so most of what can go wrong is the model
not stopping, drifting back into German, or quietly dropping a period term.
These tests drive those paths with a scripted backend rather than a GPU.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from historylator.config import glossary  # noqa: E402
from historylator.translate import (  # noqa: E402
    SEED_EXEMPLARS, Segment, build_prompt, divergence,
    exemplars_from_verified, segment_text, translate_segment,
)

GERMAN = (
    "Nach der Badstube gab es sofort das Abendessen. Ausser zwei Dejouranten "
    "gingen alsdann fast alle Knechte weg zu ihren Angehörigen in den Dörfern."
)
GOOD_LATVIAN = (
    "Pēc pirts uzreiz bija vakariņas. Bez diviem dežurantiem tad gandrīz visi "
    "kalpi aizgāja pie saviem piederīgajiem ciemos."
)


class ScriptedBackend:
    """Returns queued responses and records what it was asked."""

    def __init__(self, completions=None, chats=None) -> None:
        self.completions = list(completions or [])
        self.chats = list(chats or [])
        self.prompts: list[str] = []
        self.chat_calls: list[tuple[str, str]] = []

    def complete(self, prompt: str, stops: list[str], max_tokens: int) -> str:
        self.prompts.append(prompt)
        return self.completions.pop(0) if self.completions else ""

    def chat(self, system: str, user: str, max_tokens: int) -> str:
        self.chat_calls.append((system, user))
        return self.chats.pop(0) if self.chats else "OK"


# --- prompting -------------------------------------------------------------


def test_prompt_ends_open_so_the_model_translates() -> None:
    """The trailing unterminated label is what makes a base model answer."""
    prompt = build_prompt(Segment(0, GERMAN), glossary())
    assert prompt.rstrip().endswith("LV:")
    assert f"DE: {GERMAN}" in prompt


def test_prompt_carries_the_glossary_for_terms_in_this_segment() -> None:
    prompt = build_prompt(Segment(0, GERMAN), glossary())
    assert "pirts" in prompt
    assert "dežurants" in prompt
    assert "kalps" in prompt
    # Terms absent from this segment must not be dragged in.
    assert "rija" not in prompt


def test_context_is_fenced_and_the_target_comes_last() -> None:
    """A regression that cost real translations.

    With context sitting loose in the middle of the prompt, both DeepSeek
    models sometimes translated a *context* paragraph and returned it as the
    answer: fluent, accurate, about the wrong sentences. Fencing the context
    and putting the target last fixed it, taking page 54 from one flagged
    segment of ten to zero.
    """
    # Deliberately not GERMAN, which duplicates a seed exemplar and would make
    # the ordering assertion find the exemplar rather than the target.
    target = "Der Krug am Wege war schon geschlossen als wir vorbeifuhren."
    segment = Segment(0, target, before="Der Werktag war früh beendet.", after="Die Mägde sangen.")
    prompt = build_prompt(segment, glossary())

    assert "NEPĀRTULKOT" in prompt
    assert "Der Werktag" in prompt

    # The context must be closed before the task is stated, and the task must
    # be the last thing the model reads.
    assert prompt.index("KONTEKSTA BEIGAS") < prompt.index(target)
    assert prompt.rstrip().endswith("LV:")


def test_context_is_omitted_entirely_when_there_is_none() -> None:
    prompt = build_prompt(Segment(0, GERMAN), glossary())
    assert "KONTEKSTS" not in prompt


def test_exemplars_come_from_the_book_once_verified_pairs_exist() -> None:
    """Seeds are a fallback for page one, not the permanent examples."""
    assert exemplars_from_verified([]) == SEED_EXEMPLARS

    pairs = [("kurz", "īsi"), (" ".join(["Wort"] * 25), " ".join(["vārds"] * 25))]
    chosen = exemplars_from_verified(pairs, limit=1)
    assert chosen[0][0].startswith("Wort"), "picked the uninformative short pair"


# --- the pass sequence -----------------------------------------------------


def test_clean_run_records_every_pass() -> None:
    draft = ScriptedBackend(completions=[GOOD_LATVIAN])
    check = ScriptedBackend(chats=["OK", GERMAN])
    result = translate_segment(Segment(0, GERMAN), draft, check)

    assert result.text == GOOD_LATVIAN
    assert result.passes == ["draft", "glossary", "backtranslate"]
    assert result.missing_terms == []
    assert not result.needs_review


def test_runaway_completion_is_cut_at_the_next_example() -> None:
    """A base model continues the pattern; the answer is what precedes it."""
    draft = ScriptedBackend(completions=[
        GOOD_LATVIAN + "\nDE: Die Mägde konnten nicht weggehen.\nLV: Kalpones nevarēja aiziet."
    ])
    result = translate_segment(Segment(0, GERMAN), draft, None)
    assert result.text == GOOD_LATVIAN
    assert "Mägde" not in result.text


def test_german_output_is_rejected_before_critique() -> None:
    """A broken draft must not be spent on a critique call."""
    draft = ScriptedBackend(completions=[GERMAN])
    check = ScriptedBackend(chats=["OK"])
    result = translate_segment(Segment(0, GERMAN), draft, check)

    assert result.needs_review
    assert result.passes == ["draft"]
    assert check.chat_calls == [], "critique was called on output already known bad"


def test_dropped_period_terms_are_named() -> None:
    paraphrased = (
        "Pēc saunas uzreiz bija vakariņas. Bez diviem dežurantiem gandrīz visi "
        "strādnieki aizgāja pie saviem piederīgajiem ciemos."
    )
    draft = ScriptedBackend(completions=[paraphrased])
    result = translate_segment(Segment(0, GERMAN), draft, None)

    assert set(result.missing_terms) == {"Badstube", "Knecht"}
    assert result.needs_review


def test_inflected_terms_are_not_reported_missing() -> None:
    draft = ScriptedBackend(completions=[GOOD_LATVIAN])
    result = translate_segment(Segment(0, GERMAN), draft, None)
    assert result.missing_terms == []


def test_critique_triggers_revision_and_recheck() -> None:
    # Long enough to be a plausible draft, so it reaches the critique pass;
    # wrong only in its vocabulary, which is what the critique is for.
    weak = (
        "Pēc saunas uzreiz bija vakariņas. Bez diviem dežurantiem tad gandrīz "
        "visi strādnieki aizgāja pie saviem piederīgajiem ciemos."
    )
    draft = ScriptedBackend(completions=[weak])
    check = ScriptedBackend(chats=[
        "Badstube must be 'pirts', not 'sauna'. Knechte must be 'kalpi'.",
        GOOD_LATVIAN,
        GERMAN,
    ])
    result = translate_segment(Segment(0, GERMAN), draft, check)

    assert "revise" in result.passes
    assert result.text == GOOD_LATVIAN
    assert result.missing_terms == [], "recheck after revision did not run"


def test_revision_failure_leaves_the_draft_intact() -> None:
    class Failing(ScriptedBackend):
        def chat(self, system, user, max_tokens):
            if "revise" in system.lower():
                raise RuntimeError("model unavailable")
            return super().chat(system, user, max_tokens)

    draft = ScriptedBackend(completions=[GOOD_LATVIAN])
    check = Failing(chats=["Something to fix.", GERMAN])
    result = translate_segment(Segment(0, GERMAN), draft, check)
    assert result.text == GOOD_LATVIAN


def test_draft_failure_is_reported_not_raised() -> None:
    class Broken:
        def complete(self, prompt, stops, max_tokens):
            raise RuntimeError("CUDA out of memory")

        def chat(self, system, user, max_tokens):
            return "OK"

    result = translate_segment(Segment(0, GERMAN), Broken(), None)
    assert result.text == ""
    assert "CUDA out of memory" in result.warnings[0]


# --- back-translation ------------------------------------------------------


def test_round_trip_divergence_flags_drift() -> None:
    draft = ScriptedBackend(completions=[GOOD_LATVIAN])
    check = ScriptedBackend(chats=["OK", "Ein völlig anderer Satz über Pferde und Wagen."])
    result = translate_segment(Segment(0, GERMAN), draft, check)

    assert result.divergence > 0.25
    assert any("diverged" in w for w in result.warnings)


def test_faithful_round_trip_does_not_flag() -> None:
    draft = ScriptedBackend(completions=[GOOD_LATVIAN])
    check = ScriptedBackend(chats=["OK", GERMAN])
    result = translate_segment(Segment(0, GERMAN), draft, check)
    assert result.divergence < 0.25
    assert result.warnings == []


def test_divergence_ignores_function_words() -> None:
    """Function words survive any round trip and would mask real drift."""
    assert divergence("Der Hund und die Katze", "Die Katze und der Hund") < 0.2
    assert divergence("Der Hund und die Katze", "Das Pferd und der Wagen") > 0.5
    assert divergence("etwas Text", "") == 1.0


# --- segmentation ----------------------------------------------------------


def test_segments_carry_neighbours_as_context() -> None:
    paragraphs = [f"Absatz {i}." for i in range(5)]
    segments = segment_text(paragraphs, context=2)

    assert len(segments) == 5
    assert segments[0].before == ""
    assert segments[2].before == "Absatz 0. Absatz 1."
    assert segments[2].after == "Absatz 3. Absatz 4."
    assert segments[-1].after == ""


# --- the exemplars themselves ----------------------------------------------


def test_seed_exemplars_pass_the_checks_they_teach() -> None:
    """A bad exemplar teaches the model to be bad, silently.

    The seeds are the only thing shaping output until verified pairs from the
    book exist, so they are held to the same standard as generated output.
    """
    from historylator.validate import validate_latvian

    gloss = glossary()
    for german, latvian in SEED_EXEMPLARS:
        validation = validate_latvian(german, latvian)
        assert validation.ok, f"exemplar fails validation: {validation.warnings}"
        missing = gloss.missing_terms(german, latvian, "lv")
        assert missing == [], f"exemplar drops period terms: {missing}"


def test_seed_exemplars_use_the_period_vocabulary() -> None:
    """The seeds must demonstrate the realia words, not paraphrase around them."""
    # Lowercased: a realia word at a sentence start is still that word.
    latvian = " ".join(target for _, target in SEED_EXEMPLARS).lower()
    for word in ("pirts", "kalpi", "kalpones", "verstis", "dežurantiem", "apriņķa"):
        assert word in latvian, f"seed exemplars never demonstrate {word!r}"
