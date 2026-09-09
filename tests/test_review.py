"""Stage 5 review tool.

The tool has one hard requirement: a relative opens it by double-clicking and
nothing else happens first. So the tests check self-containment and ordering,
which is what makes it usable, rather than the styling.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from historylator.adjudicate import adjudicate_line  # noqa: E402
from historylator.engines.base import LineReading  # noqa: E402
from historylator.review import (  # noqa: E402
    ReviewItem, build_review, encode_crop, items_from_decisions, items_from_translations,
)
from historylator.translate import TranslatedSegment  # noqa: E402


def crop(width: int = 400, height: int = 60) -> np.ndarray:
    image = np.full((height, width), 240, np.uint8)
    image[20:40, 30:370] = 40
    return image


def sample_items() -> list[ReviewItem]:
    return [
        ReviewItem(id="p:1", mode="de", confidence=0.40, image=encode_crop(crop()),
                   candidates={"kraken": "manch spassige", "vlm": "manch lustige"},
                   note="unresolved", page="p0054", line=1),
        ReviewItem(id="p:2", mode="de", confidence=0.80, image=encode_crop(crop()),
                   candidates={"kraken": "20 Werst", "vlm": "20 Werft"},
                   note="protected-term", page="p0054", line=2),
    ]


def test_output_is_a_single_self_contained_file() -> None:
    """No external requests: it must work with no network and no sibling files."""
    page = build_review(sample_items(), "Page 54", "p0054")

    assert "<script" in page and "</html>" in page
    for pattern in (r'src="https?://', r'href="https?://', r'@import', r'<link'):
        assert not re.search(pattern, page), f"external reference found: {pattern}"
    assert page.count("data:image/png;base64,") == 2


def test_items_are_ordered_worst_confidence_first() -> None:
    page = build_review(sample_items(), "Page 54", "p0054")
    payload = json.loads(re.search(r"const ITEMS = (\[.*?\]);\n", page, re.S).group(1))
    assert [item["confidence"] for item in payload] == [0.40, 0.80]


def test_review_payload_is_valid_json_with_diacritics() -> None:
    """Latvian and German diacritics must survive embedding into the page."""
    items = [ReviewItem(id="x", mode="lv", confidence=0.5,
                        source="Ausser zwei Dejouranten gingen die Mägde",
                        proposed="Bez diviem dežurantiem aizgāja kalpones",
                        note="terms dropped: Knecht", page="p0054", line=0)]
    page = build_review(items, "Page 54", "p0054")
    payload = json.loads(re.search(r"const ITEMS = (\[.*?\]);\n", page, re.S).group(1))

    assert payload[0]["proposed"] == "Bez diviem dežurantiem aizgāja kalpones"
    assert payload[0]["source"].endswith("Mägde")


def test_only_low_confidence_lines_reach_the_queue() -> None:
    """Unanimous lines must not waste the reviewer's attention."""
    decisions = [
        adjudicate_line(0, [LineReading("kraken", "Nach der Badstube", 0.9),
                            LineReading("vlm", "Nach der Badstube", 0.0)]),
        adjudicate_line(1, [LineReading("kraken", "20 Werst weit", 0.9),
                            LineReading("vlm", "20 Werft weit", 0.0)]),
    ]
    items = items_from_decisions(decisions, "p0054", {0: crop(), 1: crop()}, threshold=0.90)
    assert [item.line for item in items] == [1]


def test_german_items_offer_each_engine_reading() -> None:
    decisions = [adjudicate_line(0, [LineReading("kraken", "20 Werst weit", 0.9),
                                     LineReading("vlm", "20 Werft weit", 0.0)])]
    item = items_from_decisions(decisions, "p0054", {0: crop()}, threshold=0.90)[0]

    assert set(item.candidates) == {"kraken", "vlm"}
    assert "Werst" in item.candidates["kraken"]
    assert "Werft" in item.candidates["vlm"]
    assert item.image.startswith("data:image/png;base64,")


def test_latvian_items_carry_the_reason_they_were_flagged() -> None:
    segments = [
        TranslatedSegment(index=0, source="Nach der Badstube", text="Pēc pirts",
                          missing_terms=[], warnings=[]),
        TranslatedSegment(index=1, source="Nach der Badstube gingen die Knechte",
                          text="Pēc saunas aizgāja strādnieki",
                          missing_terms=["Badstube", "Knecht"],
                          critique="Badstube must be pirts."),
    ]
    items = items_from_translations(segments, "p0054")

    assert len(items) == 1, "a clean segment should not be queued"
    assert items[0].mode == "lv"
    assert "Badstube" in items[0].note
    assert "pirts" in items[0].note


def test_crop_is_downscaled_for_review() -> None:
    tall = np.full((600, 900), 200, np.uint8)
    assert len(encode_crop(tall, max_height=140)) < len(encode_crop(tall, max_height=600))


def test_empty_queue_still_produces_a_valid_page() -> None:
    page = build_review([], "Page 54", "p0054")
    assert "const ITEMS = [];" in page
