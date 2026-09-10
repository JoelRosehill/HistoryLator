"""Checks on translation output, run before anything is saved.

TildeOpen is a base model, explicitly not instruction-tuned. Base models do
few-shot translation well and then keep going: they continue the pattern with an
invented next example, drift back into the source language, or restate the
prompt. None of that is detectable by reading a confidence score, so it is
detected by looking at the text.

Every check here is mechanical and cheap. They are not a substitute for the
human, they are what stops obviously broken output from ever reaching one.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

# Function words that are common in one language and absent from the other.
# Presence of German ones in Latvian output means the model fell back to the
# source rather than translating it.
GERMAN_MARKERS = {
    "der", "die", "das", "und", "ist", "nicht", "sie", "wir", "den", "dem",
    "ein", "eine", "einen", "zu", "von", "mit", "auf", "war", "waren", "sich",
    "auch", "aber", "noch", "wie", "als", "aus", "bei", "nach", "über",
}
LATVIAN_MARKERS = {
    "un", "ir", "ar", "no", "uz", "pie", "par", "kas", "ka", "bija", "viņš",
    "viņa", "tas", "tā", "bet", "jo", "lai", "kad", "tad", "vēl", "arī",
    "man", "mēs", "viņi", "viņas", "tie", "šis", "šī", "kur", "tikai",
}
LATVIAN_DIACRITICS = set("āčēģīķļņšūžĀČĒĢĪĶĻŅŠŪŽ")

WORD_RE = re.compile(r"\w+", re.UNICODE)


MARKER_RE = re.compile(r"\[\?{1,2}\]")


def count_markers(text: str) -> int:
    """How many illegibility markers the text carries."""
    return len(MARKER_RE.findall(text))


def markers_preserved(source: str, translation: str) -> tuple[bool, str]:
    """Whether the translation carries the source's uncertainty forward.

    This guards the last unguarded hole in the pipeline. `[?]` means the page
    could not be read, and a translation model handed one will not copy it: it
    writes the word the sentence seems to want. The result is fluent, confident
    Latvian standing exactly where the evidence ran out, and nothing downstream
    can tell it apart from a real reading.

    Dropping a marker is the failure. Adding one is only ever a model being
    unnecessarily cautious, so it is reported but not fatal.
    """
    in_source = count_markers(source)
    in_translation = count_markers(translation)

    if in_translation < in_source:
        return False, (
            f"uncertainty lost: source has {in_source} illegible marker(s), "
            f"translation has {in_translation}. An unreadable word was filled in."
        )
    if in_translation > in_source:
        return True, (
            f"translation added {in_translation - in_source} marker(s) not in the source"
        )
    return True, ""


@dataclass
class Validation:
    ok: bool = True
    warnings: list[str] = field(default_factory=list)
    german_leakage: float = 0.0
    latvian_signal: float = 0.0
    length_ratio: float = 0.0

    def fail(self, message: str) -> None:
        self.ok = False
        self.warnings.append(message)


LABEL_RE = re.compile(r"^\s*(?:LV|DE|Latvian|German|Latviski|Translation|Tulkojums)\s*:\s*",
                      re.IGNORECASE)


def strip_completion(text: str, stops: list[str] | None = None) -> str:
    """Cut a model's completion at the first sign it has moved on.

    A few-shot prompt teaches a pattern, and the model will happily produce the
    next example in that pattern once it has finished the one asked for. The
    stop strings are the pattern's own labels, so an occurrence of one marks
    the end of the answer.

    The ordering here is load-bearing, and getting it wrong loses everything.
    A model very often opens with the label it was primed with, so the raw text
    begins "\nLV: ..." or just a blank line. Searching for stops first then
    finds one at position zero and truncates to the empty string, discarding a
    perfectly good translation with no error and no warning. So: strip
    surrounding whitespace, remove a leading label, and only then look for a
    stop, ignoring anything at the very start.
    """
    stops = stops or ["\nDE:", "\nLV:", "\nGerman:", "\nLatvian:", "\n\n"]
    text = LABEL_RE.sub("", text.strip(), count=1)
    if not text:
        return ""

    cut = len(text)
    for stop in stops:
        position = text.find(stop)
        # Position zero would mean the answer is nothing but a label, which is
        # a model failure rather than a boundary. Let validation catch it.
        if position > 0:
            cut = min(cut, position)
    return text[:cut].strip()


def german_leakage(text: str) -> float:
    """Fraction of words that are German function words."""
    words = [w.lower() for w in WORD_RE.findall(text)]
    if not words:
        return 0.0
    return sum(1 for w in words if w in GERMAN_MARKERS) / len(words)


def latvian_signal(text: str) -> float:
    """How strongly the text reads as Latvian.

    Combines function words with diacritics, because a short segment may contain
    neither on its own but rarely lacks both.
    """
    words = [w.lower() for w in WORD_RE.findall(text)]
    if not words:
        return 0.0
    marker_share = sum(1 for w in words if w in LATVIAN_MARKERS) / len(words)
    has_diacritics = any(ch in LATVIAN_DIACRITICS for ch in text)
    return min(1.0, marker_share * 3 + (0.35 if has_diacritics else 0.0))


def validate_latvian(
    source: str,
    translation: str,
    min_ratio: float = 0.45,
    max_ratio: float = 2.2,
) -> Validation:
    """Sanity-check one translated segment.

    Deliberately loose. These thresholds catch a model that stopped early,
    rambled, or answered in the wrong language. Judging whether a plausible
    translation is a *good* one is the human's job, not this function's.
    """
    result = Validation()
    translation = translation.strip()

    if not translation:
        result.fail("empty translation")
        return result

    if unicodedata.normalize("NFKD", translation) == unicodedata.normalize("NFKD", source):
        result.fail("translation is identical to the source; model echoed the input")

    source_words = len(WORD_RE.findall(source))
    target_words = len(WORD_RE.findall(translation))
    result.length_ratio = target_words / source_words if source_words else 0.0

    if source_words >= 8:
        if result.length_ratio < min_ratio:
            result.fail(f"translation is far too short ({result.length_ratio:.2f} of source)")
        elif result.length_ratio > max_ratio:
            result.fail(f"translation is far too long ({result.length_ratio:.2f} of source); "
                        "the model probably kept generating")

    result.german_leakage = german_leakage(translation)
    if result.german_leakage > 0.15:
        result.fail(f"output looks German, not Latvian ({result.german_leakage:.0%} "
                    "German function words)")

    result.latvian_signal = latvian_signal(translation)
    if target_words >= 10 and result.latvian_signal < 0.10:
        result.warnings.append("weak Latvian signal; check the language of this segment")

    if "ß" in translation:
        result.warnings.append("eszett in Latvian output; source text leaked through")

    preserved, marker_note = markers_preserved(source, translation)
    if not preserved:
        result.fail(marker_note)
    elif marker_note:
        result.warnings.append(marker_note)

    # A base model repeating itself is a classic runaway completion.
    words = WORD_RE.findall(translation.lower())
    if len(words) >= 12:
        window = " ".join(words[: len(words) // 2])
        if window and window in " ".join(words[len(words) // 2:]):
            result.fail("translation repeats itself; runaway completion")

    return result
