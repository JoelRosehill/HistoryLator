"""Configuration loading.

Both config files are plain YAML and are meant to be edited by hand. The
glossary in particular is a living document: every period term the verifier
rules on should end up in it.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"
DATA_DIR = PROJECT_ROOT / "data"


def _load(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


@functools.lru_cache(maxsize=1)
def project() -> dict[str, Any]:
    """The project config, cached.

    HISTORYLATOR_CONFIG points at an alternative file. That is how the pipeline
    is exercised end to end without a GPU, by swapping the engine slots for
    replay engines, and how a second book would be run through the same code.
    """
    import os

    override = os.environ.get("HISTORYLATOR_CONFIG")
    return _load(Path(override) if override else CONFIG_DIR / "project.yaml")


@dataclass(frozen=True)
class Glossary:
    """Protected lexicon plus the writer's orthographic habits.

    `protected` holds every surface form that must survive the pipeline
    unchanged, including declined variants. `eszett_map` maps the modern
    eszett spelling back to this writer's 'ss' form, which is the direction
    corrections must always run.
    """

    terms: dict[str, dict[str, Any]]
    #: Which section each term came from, for reporting.
    kinds: dict[str, str]
    protected: frozenset[str]
    eszett_map: dict[str, str]
    rejected: dict[str, str]

    def is_protected(self, token: str) -> bool:
        return token.strip(".,;:!?\"'()[]") in self.protected

    def demodernize(self, token: str) -> str | None:
        """Return this writer's form if `token` is a modernization, else None."""
        bare = token.strip(".,;:!?\"'()[]")
        return self.eszett_map.get(bare) or self.rejected.get(bare)

    def translation_notes(self, text: str, lang: str = "lv") -> list[str]:
        """Glossary lines for every protected term appearing in `text`.

        Injected into the translation prompt so period vocabulary is rendered
        consistently across the whole book rather than improvised per segment.
        """
        notes: list[str] = []
        for term, meta in self.terms.items():
            if lang not in meta:
                continue
            forms = [term, *meta.get("variants", [])]
            if not any(f in text for f in forms):
                continue
            note = " ".join(str(meta.get(f"{lang}_note") or meta.get("note") or "").split())
            line = f"- {term} -> {meta[lang]}"
            notes.append(f"{line} ({note})" if note else line)
        return notes

    def expected_terms(self, text: str, lang: str = "lv") -> dict[str, str]:
        """Source terms in `text` mapped to the stem their translation must contain.

        Latvian declines heavily, so `kalps` legitimately surfaces as `kalpi`,
        `kalpiem` or `kalpu`. Matching the citation form would reject correct
        output, so enforcement matches an invariant stem instead. Languages
        without a declared stem fall back to the citation form.
        """
        required: dict[str, str] = {}
        for term, meta in self.terms.items():
            if lang not in meta:
                continue
            forms = [term, *meta.get("variants", [])]
            if any(f in text for f in forms):
                required[term] = meta.get(f"{lang}_stem") or meta[lang]
        return required

    def missing_terms(self, source: str, translation: str, lang: str = "lv") -> list[str]:
        """Protected terms present in the source but absent from the translation.

        A mechanical check, deliberately not a request to the model. Returns the
        source-language terms that went missing, so the caller can name them.
        """
        lowered = translation.lower()
        return [
            term
            for term, stem in self.expected_terms(source, lang).items()
            if stem.lower() not in lowered
        ]


@functools.lru_cache(maxsize=1)
def glossary() -> Glossary:
    raw = _load(CONFIG_DIR / "glossary.yaml")
    ortho = raw.get("orthography", {}) or {}

    # Common nouns, places and people share one lookup. They differ only in
    # where they come from and how often they change: places are known up front,
    # people accumulate during review.
    terms: dict[str, dict[str, Any]] = {}
    kinds: dict[str, str] = {}
    for section in ("terms", "places", "people"):
        for term, meta in (raw.get(section) or {}).items():
            terms[term] = meta
            kinds[term] = section

    protected: set[str] = set()
    for term, meta in terms.items():
        protected.add(term)
        protected.update(meta.get("variants", []) or [])

    # modern form -> writer's form
    eszett_map = {modern: writer for writer, modern in ortho.get("eszett_pairs", [])}
    rejected = {mod: orig for orig, mod in ortho.get("reject_modernizations", [])}

    return Glossary(
        terms=terms,
        kinds=kinds,
        protected=frozenset(protected),
        eszett_map=eszett_map,
        rejected=rejected,
    )
