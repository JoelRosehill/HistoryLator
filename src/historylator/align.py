"""Word-level alignment of several engines' readings of one line.

Character alignment localises a disagreement more tightly, but word alignment is
what the human verifier actually needs: a reviewer judges 'Werst' against
'Werft', not a substitution at offset 34. So alignment happens on words, and the
character detail survives inside each variant.

Alignment is progressive against a reference reading rather than a full
multiple-sequence alignment. With two or three engines the result is the same
and the code stays inspectable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher

TOKEN_RE = re.compile(r"\S+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text)


@dataclass
class Column:
    """One aligned position: what each engine read there.

    A column holds whole words rather than characters, and `variants` maps an
    engine name to its reading. An engine that read nothing at this position is
    absent from the map, which is how deletions are represented.
    """

    index: int
    variants: dict[str, str] = field(default_factory=dict)

    @property
    def readings(self) -> set[str]:
        return set(self.variants.values())

    @property
    def unanimous(self) -> bool:
        return len(self.readings) <= 1

    @property
    def text(self) -> str:
        """The majority reading, ties broken by engine order."""
        if not self.variants:
            return ""
        counts: dict[str, int] = {}
        for value in self.variants.values():
            counts[value] = counts.get(value, 0) + 1
        best = max(counts.values())
        for value in self.variants.values():  # insertion order = engine priority
            if counts[value] == best:
                return value
        return ""

    def votes(self, reading: str) -> int:
        return sum(1 for value in self.variants.values() if value == reading)


def choose_reference(readings: dict[str, str]) -> str:
    """Pick the engine whose reading is most typical of the group.

    Aligning everything to an outlier manufactures disagreements that are really
    just that engine's own drift, so the reference is the reading with the
    highest total similarity to the others, not simply the first or the longest.
    """
    names = list(readings)
    if len(names) <= 1:
        return names[0] if names else ""

    def affinity(name: str) -> float:
        return sum(
            SequenceMatcher(None, tokenize(readings[name]), tokenize(readings[other])).ratio()
            for other in names
            if other != name
        )

    return max(names, key=affinity)


def align(readings: dict[str, str]) -> list[Column]:
    """Align several readings of one line into a list of columns.

    `readings` maps engine name to text, in priority order: the first engine
    wins ties in `Column.text`, so the faithful character-level engine should
    come first.
    """
    readings = {name: text for name, text in readings.items() if text.strip()}
    if not readings:
        return []

    reference_name = choose_reference(readings)
    reference = tokenize(readings[reference_name])

    columns = [Column(index=i) for i in range(len(reference))]
    for i, word in enumerate(reference):
        columns[i].variants[reference_name] = word

    # Words an engine has that the reference lacks, keyed by the reference
    # position they follow. Collected first, then spliced in together so that
    # two engines inserting at the same place share a column.
    insertions: dict[int, dict[str, list[str]]] = {}

    for name, text in readings.items():
        if name == reference_name:
            continue
        other = tokenize(text)
        matcher = SequenceMatcher(None, reference, other, autojunk=False)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                for offset in range(i2 - i1):
                    columns[i1 + offset].variants[name] = other[j1 + offset]
            elif tag == "replace":
                # Pair them up positionally; any overhang becomes an insertion.
                for offset in range(min(i2 - i1, j2 - j1)):
                    columns[i1 + offset].variants[name] = other[j1 + offset]
                if (j2 - j1) > (i2 - i1):
                    extra = other[j1 + (i2 - i1):j2]
                    insertions.setdefault(i2 - 1, {}).setdefault(name, []).extend(extra)
            elif tag == "delete":
                pass  # engine omitted these words; absence is the record
            elif tag == "insert":
                extra = other[j1:j2]
                insertions.setdefault(i1 - 1, {}).setdefault(name, []).extend(extra)

    if not insertions:
        return columns

    merged: list[Column] = []
    for position, column in enumerate(columns):
        merged.append(column)
        for extra in _insertion_columns(insertions.get(position, {})):
            merged.append(extra)
    # Anything inserted before the first reference word.
    head = [c for c in _insertion_columns(insertions.get(-1, {}))]
    merged = head + merged

    for i, column in enumerate(merged):
        column.index = i
    return merged


def _insertion_columns(by_engine: dict[str, list[str]]) -> list[Column]:
    """Turn per-engine extra words into columns, one per position."""
    if not by_engine:
        return []
    width = max(len(words) for words in by_engine.values())
    out: list[Column] = []
    for offset in range(width):
        column = Column(index=-1)
        for name, words in by_engine.items():
            if offset < len(words):
                column.variants[name] = words[offset]
        out.append(column)
    return out


def disagreement_rate(columns: list[Column]) -> float:
    """Fraction of columns where the engines did not all agree."""
    if not columns:
        return 0.0
    return sum(0 if c.unanimous else 1 for c in columns) / len(columns)
