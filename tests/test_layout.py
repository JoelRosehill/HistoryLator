"""Stage 2 line segmentation.

A segmentation error is the worst kind of failure in this pipeline: merged or
dropped lines produce plausible output that no later stage can detect. These
tests pin the behaviour on the one real page available, and on synthetic pages
where the correct answer is known exactly.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from historylator import layout  # noqa: E402

RESTORED = ROOT / "data" / "01_normalized" / "p0054.png"
GROUNDTRUTH = ROOT / "groundtruth" / "p0054.txt"


def _written_line_count() -> int:
    lines = [
        ln for ln in GROUNDTRUTH.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.startswith("#")
    ]
    return len(lines)


def synthetic_page(n_lines: int = 20, pitch: int = 50) -> np.ndarray:
    """A page with a known number of lines at a known pitch."""
    height = pitch * (n_lines + 2)
    page = np.full((height, 900), 245, np.uint8)
    rng = np.random.default_rng(7)
    for row in range(n_lines):
        y = pitch + row * pitch
        x = 60
        while x < 820:
            width = int(rng.integers(20, 60))
            cv2.rectangle(page, (x, y), (x + width, y + int(pitch * 0.45)), 40, -1)
            x += width + int(rng.integers(8, 20))
    return page


# --- synthetic: the answer is known exactly --------------------------------


@pytest.mark.parametrize("n_lines,pitch", [(10, 40), (20, 50), (35, 60)])
def test_finds_exact_line_count_on_synthetic_page(n_lines: int, pitch: int) -> None:
    lines = layout.segment_projection(synthetic_page(n_lines, pitch))
    assert len(lines) == n_lines


@pytest.mark.parametrize("pitch", [40, 55, 70])
def test_pitch_estimate_matches_construction(pitch: int) -> None:
    profile = layout._ink_profile(synthetic_page(18, pitch))
    assert abs(layout.estimate_line_pitch(profile) - pitch) <= 2


def test_pitch_estimate_returns_zero_on_blank_page() -> None:
    blank = np.full((800, 600), 250, np.uint8)
    assert layout.estimate_line_pitch(layout._ink_profile(blank)) == 0.0


def test_blank_page_yields_no_lines() -> None:
    assert layout.segment_projection(np.full((800, 600), 250, np.uint8)) == []


def test_merged_lines_are_split_by_pitch_not_band_median() -> None:
    """The regression this module was rewritten for.

    Descenders join adjacent lines into one tall band. Using the median band
    height as the reference is circular, because the median inherits the very
    merging it is meant to detect. Joining every pair here makes the median
    twice the true pitch, which the autocorrelation must ignore.
    """
    page = synthetic_page(20, 50)
    # Bridge each pair of lines with a descender-like stroke.
    for row in range(0, 20, 2):
        y = 50 + row * 50
        cv2.rectangle(page, (300, y), (312, y + 60), 40, -1)

    lines = layout.segment_projection(page)
    assert len(lines) >= 18, f"merged bands not split: got {len(lines)}"


# --- the real page ---------------------------------------------------------


@pytest.mark.skipif(not RESTORED.exists(), reason="restored page 54 not present")
def test_page54_line_count_matches_hand_transcription() -> None:
    _, report = layout.layout_page(RESTORED)
    assert len(report.lines) == _written_line_count() == 35


@pytest.mark.skipif(not RESTORED.exists(), reason="restored page 54 not present")
def test_page54_lines_are_consistent_and_unflagged() -> None:
    _, report = layout.layout_page(RESTORED)
    heights = [ln.height for ln in report.lines]
    median = float(np.median(heights))

    assert 40 <= median <= 70, f"median line height {median} is implausible"
    assert max(heights) < median * 1.7, "a line is tall enough to be two merged"
    assert report.warnings == [], f"segmentation flagged problems: {report.warnings}"


@pytest.mark.skipif(not RESTORED.exists(), reason="restored page 54 not present")
def test_page54_lines_are_ordered_and_disjoint() -> None:
    _, report = layout.layout_page(RESTORED)
    for previous, current in zip(report.lines, report.lines[1:]):
        assert current.box[1] >= previous.box[1], "lines out of reading order"
        assert current.box[1] >= previous.box[3] - 5, "lines overlap vertically"


@pytest.mark.skipif(not RESTORED.exists(), reason="restored page 54 not present")
def test_header_is_masked_away() -> None:
    """The printed ledger header must not become line zero."""
    _, report = layout.layout_page(RESTORED)
    assert report.header_masked_px > 0
    assert report.lines[0].box[1] >= report.header_masked_px


def test_suspicious_layouts_are_flagged() -> None:
    tall = [layout.Line(i, (0, i * 50, 800, i * 50 + 50)) for i in range(6)]
    tall.append(layout.Line(6, (0, 300, 800, 460)))  # 160px against a 50px median
    assert any("merged" in w for w in layout.flag_suspicious(tall))

    assert "failed" in " ".join(layout.flag_suspicious([layout.Line(0, (0, 0, 10, 10))]))
