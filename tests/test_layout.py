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
    rows = np.array([ln.writing_row for ln in report.lines])
    steps = np.diff(rows)
    median = float(np.median(steps))

    assert 40 <= median <= 70, f"median line spacing {median} is implausible"
    # One double step, at the paragraph break before "Sonntags fuhren". A
    # missed line would look the same in the spacing and different in the gap,
    # which is what the segmenter checks and why it stays silent here.
    wide = [s for s in steps if s > median * 1.8]
    assert len(wide) <= 2, f"too many double steps to be paragraph breaks: {wide}"
    assert report.warnings == [], f"segmentation flagged problems: {report.warnings}"


@pytest.mark.skipif(not RESTORED.exists(), reason="restored page 54 not present")
def test_page54_lines_are_ordered_and_do_not_share_ink() -> None:
    """Bounding boxes now overlap on purpose, and that is not the invariant.

    A crop follows the writing and is bounded halfway to the lines either side,
    so where one line sits high and the next sits low their axis-aligned boxes
    interleave while the crops themselves do not share a pixel. The thing that
    must hold is that the boundary between two lines is one curve: line N stops
    exactly where line N+1 starts, at every column.
    """
    page, report = layout.layout_page(RESTORED)
    width = page.shape[1]

    ink = layout._ink_mask(page)
    rows = np.arange(page.shape[0]).reshape(-1, 1)

    for previous, current in zip(report.lines, report.lines[1:]):
        assert current.writing_row > previous.writing_row, "lines out of reading order"

        _, lower = previous.curves(width)
        upper, _ = current.curves(width)

        # The two share one boundary exactly: line N stops where line N+1
        # starts. Anything else means a stroke is either read twice or read by
        # nothing at all. An earlier version capped how far a crop could reach
        # and dropped 312 pixels of ink into the strip at a paragraph break.
        assert np.allclose(lower, upper, atol=1.0), (
            f"lines {previous.index} and {current.index} do not share a boundary"
        )
        between = (rows > lower.reshape(1, -1) + 1) & (rows < upper.reshape(1, -1) - 1)
        assert (ink & between).sum() == 0, (
            f"ink was dropped between lines {previous.index} and {current.index}"
        )


@pytest.mark.skipif(not RESTORED.exists(), reason="restored page 54 not present")
def test_page54_crops_follow_the_writing_rather_than_a_straight_line() -> None:
    """The fault this replaced: a straight cut caught two lines at once.

    Page 54's writing slopes by different amounts at the top and the bottom, so
    a horizontal boundary that starts in the gap above one line ends inside the
    next. Restoration takes out the part that varies down the page; the rest is
    each line wandering on its own, which is what these curves absorb.
    """
    page, report = layout.layout_page(RESTORED)
    width = page.shape[1]

    wander = []
    for line in report.lines:
        top, _ = line.curves(width)
        inside = top[line.box[0]:line.box[2]]
        if inside.size:
            wander.append(float(inside.max() - inside.min()))

    assert max(wander) > 10, (
        "no boundary bends at all; the curves are not being fitted"
    )


@pytest.mark.skipif(not RESTORED.exists(), reason="restored page 54 not present")
def test_header_is_masked_away() -> None:
    """The printed ledger header must not become line zero."""
    _, report = layout.layout_page(RESTORED)
    assert report.header_masked_px > 0
    assert report.lines[0].box[1] >= report.header_masked_px


def test_suspicious_layouts_are_flagged() -> None:
    """Judged on the spacing between writing rows, not the height of the crops.

    A crop reaches from the gap above a line to the gap below it, so its height
    says as much about the neighbours' descenders as about this line. Judging
    merges by it flagged every real page.
    """
    even = [layout.Line(i, (0, i * 50, 800, i * 50 + 44), writing_row=i * 50 + 30)
            for i in range(7)]
    assert layout.flag_suspicious(even) == []

    missed = list(even)
    missed[5] = layout.Line(5, (0, 250, 800, 400), writing_row=380)   # 100px step
    missed[6] = layout.Line(6, (0, 400, 800, 444), writing_row=430)
    assert any("missed" in w for w in layout.flag_suspicious(missed))

    # The same step with nothing in the gap is a paragraph break, and flagging
    # it would teach the operator to ignore the warning. Page 54 has one.
    blank = np.full((500, 800), 245, np.uint8)
    for line in missed:
        blank[int(line.writing_row) - 10:int(line.writing_row) + 4, 40:760] = 40
    assert layout.flag_suspicious(missed, blank) == []

    writing_in_the_gap = blank.copy()
    writing_in_the_gap[318:332, 40:760] = 40
    assert any("missed" in w for w in layout.flag_suspicious(missed, writing_in_the_gap))

    halved = list(even)
    halved[3] = layout.Line(3, (0, 130, 800, 174), writing_row=140)   # 10px step
    assert any("split" in w for w in layout.flag_suspicious(halved))

    assert "failed" in " ".join(layout.flag_suspicious([layout.Line(0, (0, 0, 10, 10))]))


# --- flattening the page ---------------------------------------------------
#
# The fault these cover cost a whole review pass. Crops of page 54 held two
# lines at once: complete text at the left margin and the next line's text at
# the right. It was not skew. Measured over the whole page the best rotation is
# 0.00 degrees, so deskew had nothing left to correct; measured in horizontal
# zones the writing runs from +3.3 degrees near the top to -1.7 at the bottom.
# No single angle fixes a slope that changes down the page.


def _ruled_page(slope_top: float, slope_bottom: float, height: int = 900,
                width: int = 1200) -> np.ndarray:
    """A page of level 'writing' whose slope changes from top to bottom."""
    page = np.full((height, width), 245, np.uint8)
    for i, y in enumerate(range(60, height - 60, 50)):
        share = y / height
        slope = slope_top + (slope_bottom - slope_top) * share
        for x in range(100, width - 100):
            row = int(round(y + slope * (x - width / 2)))
            if 0 <= row < height - 14:
                page[row:row + 14, x] = 40
    return page


def test_a_page_whose_slope_changes_is_measured_zone_by_zone() -> None:
    from historylator.restore import slope_field

    page = _ruled_page(np.tan(np.radians(3.0)), np.tan(np.radians(-1.5)))
    field = slope_field(page)

    # The field is the correction to apply, so its sign is opposite the page's.
    top = np.degrees(np.arctan(field[100]))
    bottom = np.degrees(np.arctan(field[-100]))
    assert top < -1.0, f"the top of the page measured {top:+.2f} deg, expected about -3"
    assert bottom > 0.3, f"the bottom measured {bottom:+.2f} deg, expected about +1.5"
    assert top < bottom, "the correction does not change down the page at all"


def test_flattening_makes_the_lines_level() -> None:
    from historylator.restore import flatten_lines

    page = _ruled_page(np.tan(np.radians(3.0)), np.tan(np.radians(-1.5)))
    flat, spread = flatten_lines(page)

    assert spread > 2.0, "the change in slope down the page was not noticed"

    def wander(image):
        ink = layout._ink_mask(image)
        worst = 0.0
        bands, _ = layout.find_bands(image)
        for y0, y1 in bands:
            rows, columns = np.nonzero(ink[y0:y1])
            if rows.size < 200:
                continue
            edges = np.linspace(columns.min(), columns.max(), 9)
            centres = [rows[(columns >= edges[i]) & (columns < edges[i + 1])].mean()
                       for i in range(8)
                       if ((columns >= edges[i]) & (columns < edges[i + 1])).sum() > 20]
            if len(centres) >= 6:
                worst = max(worst, max(centres) - min(centres))
        return worst

    assert wander(flat) < wander(page) / 2, "flattening did not straighten the lines"


def test_an_already_level_page_is_not_resampled() -> None:
    """Resampling costs a little sharpness, so it is not done for nothing."""
    from historylator.restore import flatten_lines

    page = _ruled_page(0.0, 0.0)
    flat, spread = flatten_lines(page)
    assert spread == 0.0
    assert flat is page


def test_the_slope_estimator_is_not_fooled_by_its_own_padding() -> None:
    """The bug that made every zone of page 54 report the edge of the range.

    Shearing an image grows it, and the new rows are empty. Scoring the whole
    result rewards the most extreme slope on offer for padding the picture with
    blanks, so the estimate pins to whatever limit it is given.
    """
    from historylator.restore import text_slope

    page = _ruled_page(0.0, 0.0)
    ink = (page < 128).astype(np.float32)
    assert abs(np.degrees(np.arctan(text_slope(ink, limit=0.05)))) < 0.4
    assert abs(np.degrees(np.arctan(text_slope(ink, limit=0.20)))) < 0.4, (
        "the estimate followed the search limit instead of the picture"
    )


def test_the_writing_curve_follows_the_letters_not_their_middle() -> None:
    """A stretch of tall letters would drag the centre of the ink upwards and
    report the line as climbing when it is not."""
    page = np.full((300, 800), 245, np.uint8)
    page[150:164, 50:750] = 40           # the writing itself, level
    page[110:150, 400:500] = 40          # a run of ascenders in the middle

    curve = layout.writing_curve(page, 100, 200)
    assert curve.max() - curve.min() < 6, (
        f"the curve moved {curve.max() - curve.min():.0f}px where the writing did not"
    )
    assert 150 <= curve.mean() <= 168


def test_a_crop_keeps_its_own_tall_letters() -> None:
    """A fixed reach clipped the tops off words like 'Zur Strafe'.

    Half a line pitch either side of the writing is the same size for a line of
    capitals and a line of descenders, so whichever it is sized for, it cuts
    the other. Bounding each line halfway to its neighbours sizes itself.
    """
    page = _ruled_page(0.0, 0.0)
    # Ascenders reaching up from the line at y=310, touching it so they belong
    # to it rather than forming a line of their own.
    page[288:324, 400:520] = 40
    ascender_ink = int((page[288:310, 400:520] < 128).sum())

    lines = layout.segment_projection(page)
    owner = min(lines, key=lambda ln: abs(ln.writing_row - 317))
    crop = owner.crop(page)

    kept = int((crop < 128).sum())
    plain = int((page[310:324, 100:1100] < 128).sum())
    assert kept >= plain + ascender_ink * 0.85, (
        f"the crop kept {kept} ink pixels; the line plus its ascenders is "
        f"{plain + ascender_ink}, so the tall letters were cut off"
    )


# --- following each line across the page -----------------------------------
#
# A profile over the whole width assumes the lines are horizontal. Every
# attempt to work around that while keeping the whole-width profile failed the
# same way: a band is a rectangle, a sloping line leaves it partway across the
# page, and anything measured inside the band past that point is measuring the
# neighbour. Profiles are taken in narrow vertical strips instead, where the
# lines really are horizontal, and each line is followed from strip to strip.


def _sloping_page(slope_top: float, slope_bottom: float, height: int = 900,
                  width: int = 1200) -> np.ndarray:
    return _ruled_page(slope_top, slope_bottom, height, width)


def test_every_line_is_followed_across_a_sloping_page() -> None:
    page = _sloping_page(np.tan(np.radians(2.5)), np.tan(np.radians(-2.0)))
    curves = layout.trace_lines(page, pitch=50.0)

    expected = len(range(60, 900 - 60, 50))
    assert len(curves) == expected, f"found {len(curves)} lines, expected {expected}"

    # Each track must sit on its own line's ink at both margins, which is the
    # thing a horizontal band cannot do.
    ink = page < 128
    for curve in curves:
        for column in (150, 600, 1050):
            row = int(curve[column])
            assert ink[max(row - 10, 0):row + 24, column].any(), (
                f"the track left the writing at column {column}"
            )


def test_tracks_never_cross() -> None:
    """A crossing turns the region between two lines inside out, and the crop
    of one of them comes out empty."""
    page = _sloping_page(np.tan(np.radians(3.0)), np.tan(np.radians(-3.0)))
    curves = layout.trace_lines(page, pitch=50.0)
    for above, below in zip(curves, curves[1:]):
        assert np.all(below > above), "two tracks crossed"


def test_a_track_holds_level_past_the_end_of_its_line() -> None:
    """Otherwise it keeps climbing at its last angle across empty paper and
    walks into the line above, and the crop below reaches up into writing that
    is not its own."""
    page = np.full((500, 1200), 245, np.uint8)
    for y in range(80, 460, 50):
        stop = 400 if y == 280 else 1120     # one short line
        for x in range(80, stop):
            row = int(y + 0.05 * (x - 600))
            page[row:row + 14, x] = 40

    curves = layout.trace_lines(page, pitch=50.0)
    short = min(curves, key=lambda c: abs(np.median(c) - 280))
    tail = short[600:]
    assert tail.max() - tail.min() < 12, (
        f"the track wandered {tail.max() - tail.min():.0f}px past the end of its line"
    )


def test_two_tracks_on_one_line_are_merged() -> None:
    """An extra track would split a line and both halves would be read whole."""
    page = _ruled_page(0.0, 0.0)
    curves = layout.trace_lines(page, pitch=50.0)
    spacing = np.diff([float(np.median(c)) for c in curves])
    assert spacing.min() > 25, f"two tracks ended up on one line: {spacing.min():.0f}px apart"


def test_the_crop_is_level_and_whole() -> None:
    """The two things the reviewer actually asked for, on a page that slopes.

    Level, because every column is shifted so the writing sits on one row.
    Whole, because the crop is as tall as the widest gap between its boundaries
    anywhere along the line, so nothing is cut off at either end.
    """
    page = _sloping_page(np.tan(np.radians(2.5)), np.tan(np.radians(-2.0)))
    lines = layout.segment_projection(page)
    assert len(lines) >= 10

    for line in lines[2:-2]:
        crop = line.crop(page)
        ink = crop < 128
        rows, columns = np.nonzero(ink)
        if rows.size < 200:
            continue
        edges = np.linspace(columns.min(), columns.max(), 9)
        tops = [rows[(columns >= edges[i]) & (columns < edges[i + 1])].min()
                for i in range(8)
                if ((columns >= edges[i]) & (columns < edges[i + 1])).sum() > 20]
        assert max(tops) - min(tops) <= 4, (
            f"line {line.index} still slopes by {max(tops) - min(tops)}px inside its crop"
        )


def test_no_ink_of_a_line_is_left_outside_its_own_crop() -> None:
    page = _sloping_page(np.tan(np.radians(2.5)), np.tan(np.radians(-2.0)))
    lines = layout.segment_projection(page)
    ink = layout._ink_mask(page)
    rows = np.arange(page.shape[0]).reshape(-1, 1)

    for line in lines:
        top, bottom = line.curves(page.shape[1])
        mine = ink & (rows >= top.reshape(1, -1)) & (rows <= bottom.reshape(1, -1))
        if not mine.sum():
            continue
        inside = mine[:, line.box[0]:line.box[2]].sum()
        assert inside == mine.sum(), (
            f"line {line.index} has ink outside the crop's own width"
        )
