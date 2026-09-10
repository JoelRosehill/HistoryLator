"""Stage 8: German to Latvian.

Two artifacts, kept apart on purpose:

    raw     correct grammar and case endings, no stylistic polish, German
            sentence order kept wherever Latvian permits. Flat and slightly
            literal, and easy to check against the German.
    fluent  the smoothing pass, run later and only over verified raw text.

Splitting them is a precision decision, not a workflow convenience. Smoothing
and translating at once lets a fluent rewrite bury a mistranslation, and once
buried it gets verified as correct. Raw first means the verifier compares
Latvian against German while the two still line up phrase by phrase.

The primary model is a base model, so the prompt is few-shot and the output is
validated rather than trusted. See validate.py.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Protocol

from .config import Glossary, glossary, project
from .validate import Validation, strip_completion, validate_latvian

log = logging.getLogger(__name__)


class Backend(Protocol):
    """Minimal model interface, so the passes can be tested without a GPU."""

    def complete(self, prompt: str, stops: list[str], max_tokens: int) -> str: ...
    def chat(self, system: str, user: str, max_tokens: int) -> str: ...


@dataclass
class Segment:
    """One paragraph, with the surrounding text it needs to be translated well."""

    index: int
    source: str
    before: str = ""
    after: str = ""


@dataclass
class TranslatedSegment:
    index: int
    source: str
    text: str
    passes: list[str] = field(default_factory=list)
    missing_terms: list[str] = field(default_factory=list)
    critique: str = ""
    backtranslation: str = ""
    divergence: float = 0.0
    validation: Validation | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def needs_review(self) -> bool:
        return bool(
            self.missing_terms
            or self.warnings
            or (self.validation and not self.validation.ok)
        )


# Few-shot exemplars. A base model learns the task from these rather than from
# an instruction, so they carry the register as well as the vocabulary: plain,
# warm, past tense, no modernising. They are replaced by verified pairs from the
# book itself as soon as any exist.
SEED_EXEMPLARS: list[tuple[str, str]] = [
    (
        "Sonntags fuhren die beiden Herrn meistens schon frühe in die nächste "
        "Kreisstadt welche 20 Werst von uns lag.",
        "Svētdienās abi kungi parasti jau agri devās uz tuvāko apriņķa pilsētu, "
        "kas atradās divdesmit verstis no mums.",
    ),
    (
        "Nach der Badstube gab es sofort das Abendessen. Ausser zwei Dejouranten "
        "gingen alsdann fast alle Knechte weg zu ihren Angehörigen in den Dörfern.",
        "Pēc pirts uzreiz bija vakariņas. Bez diviem dežurantiem tad gandrīz visi "
        "kalpi aizgāja pie saviem piederīgajiem ciemos.",
    ),
    (
        "Die Mägde konnten nicht weggehen. Wenigstens nicht alle, da sie doch "
        "melken mussten.",
        "Kalpones nevarēja aiziet. Vismaz ne visas, jo viņām taču bija jāslauc govis.",
    ),
    # Demonstrates the marker rule. A base model learns from the pattern far
    # more reliably than from the instruction above it.
    (
        "Der Wachtmeister erzählte mir manch [?] Geschichte aus seinem Leben.",
        "Vahmistrs man stāstīja ne vienu vien [?] stāstu no savas dzīves.",
    ),
]


def build_prompt(
    segment: Segment,
    gloss: Glossary,
    exemplars: list[tuple[str, str]] | None = None,
    lang: str = "lv",
) -> str:
    """Few-shot prompt for a base model.

    Structure matters more than wording here. The labelled DE/LV pairs establish
    a pattern the model completes, and the final unterminated 'LV:' is what makes
    it produce a translation rather than commentary.
    """
    exemplars = exemplars or SEED_EXEMPLARS
    notes = gloss.translation_notes(segment.source, lang)

    parts: list[str] = [
        "Tulko no vācu valodas latviski. Simbolus [?] un [??] apzīmē "
        "nesalasāmu vietu oriģinālā: pārkopē tos tieši tādus, nekad neaizpildi "
        "tos ar uzminētu vārdu."
    ]
    if notes:
        parts.append(
            "Vārdnīca / Glossar (šie termini jātulko tieši tā):\n" + "\n".join(notes)
        )

    for source, target in exemplars:
        parts.append(f"DE: {source}\nLV: {target}")

    # Context goes after the exemplars and behind a fence, never before them.
    # With it sitting loose in the middle of the prompt, both models sometimes
    # translated a context paragraph instead of the target one and returned it
    # as the answer: fluent, accurate, and about the wrong sentences. Pro did
    # it twice in ten, flash once. Fencing it and putting the real task last
    # removes the ambiguity about which German is the job.
    if segment.before or segment.after:
        context = " ".join(x for x in (segment.before, segment.after) if x)
        parts.append(
            "----- KONTEKSTS: NEPĀRTULKOT, tikai izpratnei -----\n"
            f"{context}\n"
            "----- KONTEKSTA BEIGAS -----"
        )

    parts.append(
        "Tagad iztulko TIKAI šo vienu rindkopu:\n"
        f"DE: {segment.source}\nLV:"
    )
    return "\n\n".join(parts)


CRITIQUE_SYSTEM = (
    "You check German-to-Latvian translations of a 20th-century family memoir. "
    "Report only concrete problems: meaning omitted, meaning added that is not "
    "in the German, a period term rendered with a modern or generic word, or a "
    "grammatical error in the Latvian. Be brief. If the translation is sound, "
    "reply exactly: OK"
)


def critique(
    backend: Backend, segment: TranslatedSegment, gloss: Glossary, lang: str = "lv"
) -> str:
    """Second opinion from a different model family.

    A model asked to check its own output agrees with itself. The point of using
    a separate family here is that its mistakes are not the same mistakes.
    """
    notes = gloss.translation_notes(segment.source, lang)
    user = (
        f"German:\n{segment.source}\n\nLatvian:\n{segment.text}\n\n"
        + ("Required terms:\n" + "\n".join(notes) if notes else "")
    )
    try:
        return backend.chat(CRITIQUE_SYSTEM, user, max_tokens=300).strip()
    except Exception as exc:
        log.warning("critique failed: %s", exc)
        return ""


def revise(
    backend: Backend, segment: TranslatedSegment, notes: str, gloss: Glossary
) -> str:
    """Apply the critique. Returns the original text if revision fails."""
    system = (
        "You revise Latvian translations. Apply the listed corrections and "
        "change nothing else. Output only the corrected Latvian text."
    )
    user = f"German:\n{segment.source}\n\nLatvian:\n{segment.text}\n\nCorrections:\n{notes}"
    try:
        revised = strip_completion(backend.chat(system, user, max_tokens=800))
        return revised or segment.text
    except Exception as exc:
        log.warning("revision failed: %s", exc)
        return segment.text


def back_translate(backend: Backend, text: str) -> str:
    system = (
        "Translate the Latvian text into German. Translate only; add nothing. "
        "Output only the German text."
    )
    try:
        return strip_completion(backend.chat(system, text, max_tokens=800))
    except Exception as exc:
        log.warning("back-translation failed: %s", exc)
        return ""


def divergence(original: str, returned: str) -> float:
    """How far a round trip drifted, 0 identical to 1 unrelated.

    Content words only. Function words survive a round trip regardless and would
    mask exactly the drift this is meant to find.
    """
    from .validate import WORD_RE

    def content(text: str) -> set[str]:
        return {w.lower() for w in WORD_RE.findall(text) if len(w) > 3}

    source_words, returned_words = content(original), content(returned)
    if not source_words:
        return 0.0
    if not returned_words:
        return 1.0
    overlap = len(source_words & returned_words) / len(source_words | returned_words)
    return 1.0 - overlap


def translate_segment(
    segment: Segment,
    draft_backend: Backend,
    check_backend: Backend | None = None,
    gloss: Glossary | None = None,
    exemplars: list[tuple[str, str]] | None = None,
    cfg: dict | None = None,
) -> TranslatedSegment:
    """Run the full pass sequence over one segment."""
    gloss = gloss or glossary()
    cfg = cfg if cfg is not None else project().get("translate", {})
    lang = cfg.get("target", "lv")
    threshold = float(cfg.get("backtranslation_divergence_threshold", 0.25))

    result = TranslatedSegment(index=segment.index, source=segment.source, text="")

    # 1. draft
    prompt = build_prompt(segment, gloss, exemplars, lang)
    try:
        raw = draft_backend.complete(prompt, stops=["\nDE:", "\n\n"], max_tokens=1024)
    except Exception as exc:
        result.warnings.append(f"draft failed: {type(exc).__name__}: {exc}")
        return result
    result.text = strip_completion(raw)
    result.passes.append("draft")

    result.validation = validate_latvian(segment.source, result.text)

    # One retry, because the common draft failures are transient rather than
    # structural. Measured on page 54, flash echoed the German source verbatim
    # on one segment of ten and translated the other nine correctly; the
    # segment it failed on was the one whose German is itself malformed, where
    # the writer broke a word across lines with no hyphen. A second attempt
    # costs a fraction of a cent and usually lands.
    if not result.validation.ok and cfg.get("retry_on_validation_failure", True):
        try:
            retry = strip_completion(
                draft_backend.complete(prompt, stops=["\nDE:", "\n\n"], max_tokens=1024)
            )
        except Exception as exc:
            retry = ""
            result.warnings.append(f"retry failed: {type(exc).__name__}: {exc}")
        if retry:
            retry_validation = validate_latvian(segment.source, retry)
            if retry_validation.ok:
                result.text = retry
                result.validation = retry_validation
                result.passes.append("retry")

    if not result.validation.ok:
        result.warnings.extend(result.validation.warnings)
        return result  # a broken draft is not worth critiquing

    # 2. glossary enforcement, mechanical
    result.missing_terms = gloss.missing_terms(segment.source, result.text, lang)
    result.passes.append("glossary")

    if check_backend is None:
        return result

    # 3. critique and 4. revise
    notes = critique(check_backend, result, gloss, lang)
    result.critique = notes
    if notes and notes.strip().upper() != "OK":
        result.text = revise(check_backend, result, notes, gloss)
        result.passes.append("revise")
        # Re-check: a revision can reintroduce what enforcement just caught.
        result.missing_terms = gloss.missing_terms(segment.source, result.text, lang)
        result.validation = validate_latvian(segment.source, result.text)
        if not result.validation.ok:
            result.warnings.extend(result.validation.warnings)

    # 5. back-translate
    returned = back_translate(check_backend, result.text)
    if returned:
        result.backtranslation = returned
        result.divergence = divergence(segment.source, returned)
        result.passes.append("backtranslate")
        # Advisory, not a gate. Measured over ten verified-good translations of
        # page 54, a faithful round trip diverged 29% to 67%: German simply
        # picks different synonyms and compounds coming back. That range
        # overlaps what a genuinely wrong translation scores, so no threshold
        # separates them, and the old 25% gate fired on all ten. The checks
        # that did catch real errors were the glossary (it caught the pro model
        # translating an entirely different paragraph) and validation (it
        # caught flash echoing the German source). Those are load-bearing;
        # this number is context for a human.
        if result.divergence > threshold:
            result.warnings.append(
                f"round trip diverged {result.divergence:.0%}; worth a look, "
                "though a faithful round trip on this material runs 29-67%"
            )
    return result


def segment_text(paragraphs: list[str], context: int = 2) -> list[Segment]:
    """Turn paragraphs into segments carrying their neighbours as context."""
    segments: list[Segment] = []
    for i, paragraph in enumerate(paragraphs):
        segments.append(
            Segment(
                index=i,
                source=paragraph,
                before=" ".join(paragraphs[max(i - context, 0):i]),
                after=" ".join(paragraphs[i + 1:i + 1 + context]),
            )
        )
    return segments


def exemplars_from_verified(pairs: list[tuple[str, str]], limit: int = 6) -> list[tuple[str, str]]:
    """Use the book's own verified translations as few-shot examples.

    The prompt improves as the book progresses: once real pairs exist they teach
    this writer's register far better than any seed can, so the seeds are only a
    fallback for the very first pages.
    """
    if not pairs:
        return SEED_EXEMPLARS
    # Prefer medium-length pairs; very short ones teach nothing about structure.
    ranked = sorted(pairs, key=lambda p: abs(len(p[0].split()) - 25))
    return ranked[:limit]
