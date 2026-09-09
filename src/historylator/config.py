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
    """The project config, cached."""
    return _load(CONFIG_DIR / "project.yaml")


@dataclass(frozen=True)
class Glossary:
    """Protected lexicon plus the writer's orthographic habits.

    `protected` holds every surface form that must survive the pipeline
    unchanged, including declined variants. `eszett_map` maps the modern
    eszett spelling back to this writer's 'ss' form, which is the direction
    corrections must always run.
    """

    terms: dict[str, dict[str, Any]]
    protected: frozenset[str]
    eszett_map: dict[str, str]
    rejected: dict[str, str]

    def is_protected(self, token: str) -> bool:
        return token.strip(".,;:!?\"'()[]") in self.protected

    def demodernize(self, token: str) -> str | None:
        """Return this writer's form if `token` is a modernization, else None."""
        bare = token.strip(".,;:!?\"'()[]")
        return self.eszett_map.get(bare) or self.rejected.get(bare)

    def translation_notes(self, text: str) -> list[str]:
        """Glossary lines for every protected term appearing in `text`.

        Injected into the translation prompt so period vocabulary is rendered
        consistently across the whole book rather than improvised per segment.
        """
        notes: list[str] = []
        for term, meta in self.terms.items():
            forms = [term, *meta.get("variants", [])]
            if any(f in text for f in forms):
                note = " ".join(str(meta.get("note", "")).split())
                line = f"- {term} -> {meta['en']}"
                notes.append(f"{line} ({note})" if note else line)
        return notes


@functools.lru_cache(maxsize=1)
def glossary() -> Glossary:
    raw = _load(CONFIG_DIR / "glossary.yaml")
    terms = raw.get("terms", {}) or {}
    ortho = raw.get("orthography", {}) or {}

    protected: set[str] = set()
    for term, meta in terms.items():
        protected.add(term)
        protected.update(meta.get("variants", []) or [])

    # modern form -> writer's form
    eszett_map = {modern: writer for writer, modern in ortho.get("eszett_pairs", [])}
    rejected = {mod: orig for orig, mod in ortho.get("reject_modernizations", [])}

    return Glossary(
        terms=terms,
        protected=frozenset(protected),
        eszett_map=eszett_map,
        rejected=rejected,
    )
