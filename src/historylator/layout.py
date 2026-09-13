"""Stage 2: find the text lines and cut them out.

Every later stage reads line crops, never whole pages, so a segmentation error
here does not degrade the result gracefully: it silently deletes or merges text
that no downstream engine can recover. That is why the pilot gate is a human
looking at line boxes before any transcription runs.

Two segmenters. Kraken's neural model is the one to use on the real book, but it
needs a GPU and a downloaded model. The projection-profile segmenter needs
neither, runs anywhere, and is good enough on clean restored pages to check the
rest of the pipeline before any of that is set up.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import project

log = logging.getLogger(__name__)


@dataclass
class Line:
    """One text line: where it is, and what it looks like."""

    index: int
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 in restored-page pixels
    ink_fraction: float = 0.0
    confidence: float = 1.0
    #: The row the writing sits on, averaged across the line. A summary for
    #: reports; the crop uses the full curve below.
    writing_row: float = 0.0
    #: The writing itself, as control points [x, y] across the page. The crop
    #: is straightened against this, which is what makes the text come out
    #: level. See `crop`.
    writing: list[list[int]] = field(default_factory=list)
    #: This line's upper and lower boundaries, as control points. Each follows
    #: the emptiest row between this line and its neighbour.
    top: list[list[int]] = field(default_factory=list)
    bottom: list[list[int]] = field(default_factory=list)

    @property
    def height(self) -> int:
        return self.box[3] - self.box[1]

    @property
    def width(self) -> int:
        return self.box[2] - self.box[0]

    def curves(self, width: int) -> tuple[np.ndarray, np.ndarray]:
        """The upper and lower boundary at every column."""
        return (_curve(self.top, width, self.box[1]),
                _curve(self.bottom, width, self.box[3]))

    def writing_curve_at(self, width: int) -> np.ndarray:
        """The writing itself at every column."""
        return _curve(self.writing, width, self.writing_row
                      or (self.box[1] + self.box[3]) / 2)

    def crop(self, page: np.ndarray, pad: int = 4) -> np.ndarray:
        """This line, pulled straight, whole, and with nothing else in it.

        Three separate things have to be right, and each was got wrong first.

        **It has to be level.** Every column is shifted so the writing sits on
        one row. Straightening against the boundary instead looks similar and
        is not: a boundary wanders to wherever the gap is, so the writing keeps
        its slope inside the crop and climbs off the top edge.

        **All of it has to be there.** The crop is as tall as the widest gap
        between the boundaries anywhere along the line, so the ascenders of one
        word and the descenders of another both fit, wherever they fall. Sizing
        it to one fixed reach clipped the tops off capitals.

        **None of the neighbours may be in it.** Anything past the boundaries is
        filled with paper, so a column where this line sits high does not show
        the line below underneath it.

        Nothing is rotated or scaled: each column is translated and no more, so
        letters keep the shape and proportions the writer gave them.
        """
        height, width = page.shape[:2]
        x0 = max(self.box[0] - pad, 0)
        x1 = min(self.box[2] + pad, width)
        if x1 <= x0:
            return page[self.box[1]:self.box[3], self.box[0]:self.box[2]]

        top, bottom = self.curves(width)
        writing = self.writing_curve_at(width)
        top = np.clip(top[x0:x1], 0, height - 1)
        bottom = np.clip(bottom[x0:x1], 0, height - 1)
        writing = np.clip(writing[x0:x1], 0, height - 1)

        above = int(np.ceil(max(float(np.max(writing - top)), 1.0)))
        below = int(np.ceil(max(float(np.max(bottom - writing)), 1.0)))
        thickness = above + below
        if thickness < 4:
            return page[self.box[1]:self.box[3], x0:x1]

        offsets = np.arange(thickness, dtype=np.float32).reshape(-1, 1)
        map_y = (writing - above).reshape(1, -1) + offsets
        map_x = np.tile(np.arange(x0, x1, dtype=np.float32), (thickness, 1))

        paper = float(np.median(page))
        strip = cv2.remap(page, map_x, map_y.astype(np.float32), cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=paper)
        outside = (map_y < top.reshape(1, -1)) | (map_y > bottom.reshape(1, -1))
        strip[outside] = paper
        return strip


def _curve(points: list[list[int]], width: int, fallback: float) -> np.ndarray:
    """A boundary at every column, from the control points in the manifest."""
    if not points:
        return np.full(width, float(fallback), dtype=np.float32)
    xs = np.array([p[0] for p in points], dtype=np.float32)
    ys = np.array([p[1] for p in points], dtype=np.float32)
    return np.interp(np.arange(width), xs, ys).astype(np.float32)


@dataclass
class LayoutReport:
    page: str
    segmenter: str
    lines: list[Line] = field(default_factory=list)
    header_masked_px: int = 0
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        if not self.lines:
            return f"{self.page}: {self.segmenter} found NO lines"
        heights = [ln.height for ln in self.lines]
        return (
            f"{self.page}: {self.segmenter} found {len(self.lines)} lines, "
            f"height {min(heights)}-{max(heights)} median {int(np.median(heights))}"
        )


def mask_header(page: np.ndarray, fraction: float) -> tuple[np.ndarray, int]:
    """Blank the printed ledger header.

    Its position is fixed by the stationery, so masking a band is both simpler
    and more reliable than detecting the words 'Monat', 'Betrag' and the rest on
    every page.
    """
    if fraction <= 0:
        return page, 0
    cut = int(page.shape[0] * fraction)
    out = page.copy()
    out[:cut, :] = 255
    return out, cut


def _ink_mask(image: np.ndarray) -> np.ndarray:
    """Boolean mask of ink, via Otsu.

    Taking the inverse-binary mask that cv2 returns, rather than re-applying the
    threshold value by hand, avoids a boundary bug: on a high-contrast page Otsu
    returns the ink value itself, so `image < threshold` selects nothing at all.
    """
    _, mask = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return mask.astype(bool)


def _ink_profile(page: np.ndarray) -> np.ndarray:
    """Row-wise ink density, smoothed to the width of a stroke."""
    profile = _ink_mask(page).astype(np.float32).sum(axis=1)
    # Smooth over roughly a stroke width so individual letters do not register
    # as separate peaks, while the gaps between lines survive.
    kernel = max(3, page.shape[0] // 400) | 1
    return cv2.GaussianBlur(profile.reshape(-1, 1), (1, kernel), 0).ravel()


def estimate_line_pitch(profile: np.ndarray) -> float:
    """Distance from one text line to the next, by autocorrelation.

    Ruled handwriting is periodic, so the ink profile correlates strongly with
    itself at a lag of exactly one line. This matters because the obvious
    reference, the median height of the detected bands, is circular: when
    descenders merge lines the bands are already too tall, and the median
    inherits the error it is supposed to catch.

    Returns 0.0 when no periodicity is found, and the caller falls back.
    """
    active = np.where(profile > profile.max() * 0.05)[0]
    if active.size < 100:
        return 0.0
    written = profile[active.min():active.max()]

    centred = written - written.mean()
    correlation = np.correlate(centred, centred, mode="full")[len(centred) - 1:]
    if correlation[0] <= 0:
        return 0.0
    correlation = correlation / correlation[0]

    lo, hi = 20, min(250, len(correlation) - 2)
    peaks = [
        (lag, correlation[lag])
        for lag in range(lo, hi)
        if correlation[lag] > correlation[lag - 1]
        and correlation[lag] >= correlation[lag + 1]
        and correlation[lag] > 0.15
    ]
    if not peaks:
        return 0.0
    # The first strong peak is the line pitch; later ones are its harmonics.
    return float(min(peaks, key=lambda item: item[0])[0])


def _split_bands(profile: np.ndarray, min_height: int) -> list[tuple[int, int]]:
    """Contiguous runs of above-threshold ink, treated as text lines.

    The threshold is a fraction of the profile's own mean rather than a constant,
    so it adapts to how densely the page is written.
    """
    if profile.max() <= 0:
        return []
    active = profile > max(profile.mean() * 0.30, profile.max() * 0.06)

    bands: list[tuple[int, int]] = []
    start = None
    for y, on in enumerate(active):
        if on and start is None:
            start = y
        elif not on and start is not None:
            if y - start >= min_height:
                bands.append((start, y))
            start = None
    if start is not None and len(active) - start >= min_height:
        bands.append((start, len(active)))
    return bands


def _split_merged_bands(
    bands: list[tuple[int, int]], profile: np.ndarray, pitch: float
) -> list[tuple[int, int]]:
    """Cut bands that are tall enough to be two lines joined by a descender.

    Handwriting connects vertically: a descender from one line reaching into the
    next leaves no clear valley between them. Where a band spans a whole multiple
    of the line pitch, split it at the quietest rows inside.
    """
    if pitch <= 0:
        return bands

    out: list[tuple[int, int]] = []
    for y0, y1 in bands:
        parts = int(round((y1 - y0) / pitch))
        if parts < 2:
            out.append((y0, y1))
            continue

        cuts = [y0]
        for k in range(1, parts):
            target = y0 + int((y1 - y0) * k / parts)
            window = max(3, int(pitch * 0.25))
            lo, hi = max(target - window, y0 + 1), min(target + window, y1 - 1)
            if lo >= hi:
                continue
            cuts.append(lo + int(np.argmin(profile[lo:hi])))
        cuts.append(y1)
        out.extend(zip(cuts[:-1], cuts[1:]))
    return out


# --- tracking each line across the page ------------------------------------
#
# A projection profile over the whole width assumes the lines are horizontal.
# They are not, and every attempt to work around that while keeping the whole-
# width profile failed in the same way: a band found from the profile is a
# horizontal rectangle, a line leaves it partway across the page, and anything
# measured inside the band past that point is measuring the neighbouring line.
# The writing curve came out wrong on the right-hand half of exactly the lines
# that slope most, so the boundary derived from it cut through the middle of
# the words there.
#
# Profiles are taken in narrow vertical strips instead. Across 90 pixels even a
# three-degree line moves five pixels, so within one strip the lines really are
# horizontal and the profile really does find them. Each line is then followed
# from strip to strip.


def _smooth(values: np.ndarray, window: int) -> np.ndarray:
    window = max(3, int(window) | 1)
    if values.size < window:
        return values
    padded = np.pad(values, (window // 2, window // 2), mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid")[:values.size]


def strip_peaks(profile: np.ndarray, pitch: float, floor: float = 0.18) -> list[int]:
    """Rows where writing sits in one vertical strip, strongest first.

    A minimum separation of six tenths of the line pitch is what stops a single
    line with a gap in the middle of its letters from being counted twice.
    """
    if profile.max() <= 0:
        return []
    smoothed = _smooth(profile, max(3, pitch / 6))
    threshold = smoothed.max() * floor
    candidates = [
        i for i in range(1, len(smoothed) - 1)
        if smoothed[i] >= smoothed[i - 1] and smoothed[i] > smoothed[i + 1]
        and smoothed[i] > threshold
    ]
    candidates.sort(key=lambda i: -smoothed[i])

    keep: list[int] = []
    separation = max(4, pitch * 0.6)
    for index in candidates:
        if all(abs(index - other) >= separation for other in keep):
            keep.append(index)
    return sorted(keep)


def trace_lines(page: np.ndarray, pitch: float, strips: int = 16
                ) -> list[np.ndarray]:
    """Follow every line of writing across the page, one row per column.

    Seeded from whichever strip sees the most lines, then extended outwards a
    strip at a time. Each step predicts where the line should be from the slope
    it has been running at and accepts the nearest peak within half a pitch;
    where a line has ended, or a word simply has no ink in that strip, the
    prediction is kept and the track carries on straight.
    """
    height, width = page.shape[:2]
    if pitch <= 0 or width < strips * 2:
        return []

    ink = _ink_mask(page).astype(np.float32)
    edges = np.linspace(0, width, strips + 1).astype(int)
    centres = [(edges[i] + edges[i + 1]) / 2 for i in range(strips)]
    peaks = [strip_peaks(ink[:, edges[i]:edges[i + 1]].sum(axis=1), pitch)
             for i in range(strips)]

    anchor = max(range(strips), key=lambda i: (len(peaks[i]), -i))
    if not peaks[anchor]:
        return []

    tracks = [{anchor: float(row)} for row in peaks[anchor]]
    #: Where each track is expected next. Kept apart from the track itself so
    #: that only real observations are ever stored: a strip where the line has
    #: no ink contributes nothing, and the gap is filled by interpolating
    #: between the observations either side of it. Past the end of a line there
    #: is nothing to interpolate between, so the curve simply holds its last
    #: measured value, which is what stops a short line from climbing across
    #: empty paper into the line above.
    cursor = [dict(track) for track in tracks]
    tolerance = max(6.0, pitch * 0.5)

    def extend(order: list[int]) -> None:
        for step, index in enumerate(order):
            previous = order[step - 1] if step else anchor
            for track, seen in zip(tracks, cursor):
                if previous not in seen:
                    continue
                # The slope this line has been running at lately, from its last
                # few strips rather than from end to end: a line that levels
                # off halfway should not keep climbing at the angle it started
                # with. Clamped, because past about six degrees the prediction
                # does more harm than the missing peak.
                known = sorted(k for k in track)
                recent = known[-4:] if index > previous else known[:4]
                slope = 0.0
                if len(recent) >= 2:
                    first, last = recent[0], recent[-1]
                    if centres[last] != centres[first]:
                        slope = ((track[last] - track[first])
                                 / (centres[last] - centres[first]))
                slope = float(np.clip(slope, -0.10, 0.10))
                predicted = seen[previous] + slope * (centres[index] - centres[previous])

                near = [row for row in peaks[index] if abs(row - predicted) <= tolerance]
                if near:
                    found = float(min(near, key=lambda r: abs(r - predicted)))
                    track[index] = found
                    seen[index] = found
                else:
                    seen[index] = seen[previous]

    extend(list(range(anchor + 1, strips)))
    extend(list(range(anchor - 1, -1, -1)))

    curves: list[np.ndarray] = []
    for track in tracks:
        columns = sorted(track)
        xs = np.array([centres[i] for i in columns], dtype=np.float32)
        ys = _smooth(np.array([track[i] for i in columns], dtype=np.float32), 3)
        curve = np.interp(np.arange(width), xs, ys).astype(np.float32)
        curves.append(np.clip(curve, 0, height - 1))

    curves.sort(key=lambda c: float(np.median(c)))

    # Two tracks that ended up on the same line of writing are one line, not
    # two: the extra would split a line in half and both halves would be read
    # as whole ones.
    merged: list[np.ndarray] = []
    for curve in curves:
        if merged and float(np.median(curve - merged[-1])) < pitch * 0.55:
            merged[-1] = (merged[-1] + curve) / 2
        else:
            merged.append(curve)

    # Tracks must not cross. Where extrapolation has taken one past its
    # neighbour, push it back: a crossing would make the region between them
    # inside out and the crop empty.
    for i in range(1, len(merged)):
        merged[i] = np.maximum(merged[i], merged[i - 1] + 4)
    return merged


def writing_curve(page: np.ndarray, y0: int, y1: int, slices: int = 20,
                  smooth: int = 5) -> np.ndarray:
    """Where this line's writing sits at each column across the page.

    Taken from the bottom of the letter bodies rather than the centre of the
    ink. The centre moves with the text: a stretch full of tall letters pulls
    it up and a run of descenders drags it down, so a boundary placed on it
    wanders for reasons that have nothing to do with where the line is. The
    80th percentile of ink rows tracks the writing itself.

    Measured in slices across the page and smoothed, because a line drifts
    gradually. A straight line fitted through the slices is not enough: on page
    54 it leaves four lines of 32 still wandering more than half a line height,
    which is what clipped the tops off the right-hand half of a line.
    """
    width = page.shape[1]
    band = _ink_mask(page[y0:y1])
    rows, columns = np.nonzero(band)
    if rows.size < 150:
        return np.full(width, (y0 + y1) / 2, dtype=np.float32)

    edges = np.linspace(0, width, slices + 1)
    xs: list[float] = []
    ys: list[float] = []
    for i in range(slices):
        inside = (columns >= edges[i]) & (columns < edges[i + 1])
        if inside.sum() >= 15:
            xs.append(float(edges[i] + edges[i + 1]) / 2)
            ys.append(float(np.percentile(rows[inside], 80)) + y0)

    if len(xs) < 4:
        return np.full(width, (y0 + y1) / 2, dtype=np.float32)

    values = np.array(ys, dtype=np.float32)
    if values.size >= smooth:
        kernel = np.ones(smooth, dtype=np.float32) / smooth
        padded = np.pad(values, (smooth // 2, smooth // 2), mode="edge")
        values = np.convolve(padded, kernel, mode="valid")[:len(xs)]
    return np.interp(np.arange(width), np.array(xs, dtype=np.float32),
                     values).astype(np.float32)


def boundary_curve(page: np.ndarray, above: np.ndarray, below: np.ndarray,
                   slices: int = 24, smooth: int = 5) -> np.ndarray:
    """Where to cut between two lines: the emptiest row, column by column.

    Halfway between the two writing rows sounds right and is not. The writing
    row is the foot of the letter bodies, so the midpoint between two of them
    falls wherever it falls, and on page 54 it landed inside the upper half of
    the next line's letters: the crop of "Soll er bleiben wo er ist." carried a
    readable strip of the line below it.

    The gap between two lines is not in a fixed place, it is wherever there is
    no ink, and that is worth measuring rather than assuming. Searching it per
    column slice cuts 36% less ink than the midpoint and leaves a sliver of an
    ascender instead of half a sentence.

    Some ink always has to be cut. In a hand this tight one line's descenders
    and the next line's ascenders occupy the same rows, and no boundary of any
    shape separates them completely.
    """
    width = page.shape[1]
    ink = _ink_mask(page).astype(np.float32)
    edges = np.linspace(0, width, slices + 1).astype(int)

    xs: list[float] = []
    ys: list[float] = []
    for i in range(slices):
        left, right = edges[i], edges[i + 1]
        low = int(np.median(above[left:right])) + 3
        high = int(np.median(below[left:right])) - 3
        if high - low < 4:
            continue
        profile = ink[low:high, left:right].sum(axis=1)
        window = min(5, len(profile))
        profile = np.convolve(profile, np.ones(window) / window, mode="same")
        xs.append((left + right) / 2)
        ys.append(low + _middle_of_the_gap(profile))

    if len(xs) < 4:
        return (above + below) / 2

    values = np.array(ys, dtype=np.float32)
    if values.size >= smooth:
        padded = np.pad(values, (smooth // 2, smooth // 2), mode="edge")
        values = np.convolve(padded, np.ones(smooth) / smooth, mode="valid")[:len(xs)]
    return np.interp(np.arange(width), np.array(xs, dtype=np.float32),
                     values).astype(np.float32)


def _middle_of_the_gap(profile: np.ndarray) -> int:
    """The centre of the emptiest stretch, not its first row.

    Between two well-separated lines most of the gap is blank, so dozens of
    rows tie at zero ink and `argmin` returns the first of them. That puts the
    boundary immediately under the line above and shaves the bottom off its
    letters. Taking the middle of the longest tied run puts it where a person
    would draw it.
    """
    lowest = float(profile.min())
    empty = profile <= lowest + 1e-6

    best_start = best_length = 0
    start = None
    for i, value in enumerate(np.append(empty, False)):
        if value and start is None:
            start = i
        elif not value and start is not None:
            if i - start > best_length:
                best_start, best_length = start, i - start
            start = None
    return best_start + best_length // 2 if best_length else int(np.argmin(profile))


def _control_points(curve: np.ndarray, step: int = 64) -> list[list[int]]:
    """Sample a boundary for the manifest, rather than storing every column."""
    xs = list(range(0, len(curve), step))
    if xs[-1] != len(curve) - 1:
        xs.append(len(curve) - 1)
    return [[x, int(round(float(curve[x])))] for x in xs]


def _horizontal_extent(page: np.ndarray, y0: int, y1: int) -> tuple[int, int]:
    """Where the ink actually starts and stops on this line."""
    columns = _ink_mask(page[y0:y1]).sum(axis=0)
    active = np.where(columns > 0)[0]
    if active.size == 0:
        return 0, page.shape[1]
    return int(active.min()), int(active.max()) + 1


def find_bands(page: np.ndarray, min_line_height: int = 14
               ) -> tuple[list[tuple[int, int]], float]:
    """Roughly where each line sits vertically, and the page's line pitch.

    Separated from `segment_projection` because the seam segmenter needs the
    same answer. On page 54 this finds exactly the 35 lines of the hand
    transcription, so the count it produces is trustworthy; what is not
    trustworthy is treating each band as a horizontal rectangle, which is what
    `segment_seams` exists to replace.
    """
    profile = _ink_profile(page)
    pitch = estimate_line_pitch(profile)
    if pitch > 0:
        # A line is shorter than the gap between lines, so scale down from pitch.
        min_line_height = max(min_line_height, int(pitch * 0.35))

    bands = _split_bands(profile, min_line_height)
    if not bands:
        return [], pitch

    if pitch <= 0:
        pitch = float(np.median([y1 - y0 for y0, y1 in bands]))
    bands = _split_merged_bands(bands, profile, pitch)

    # Drop what is not a line. Filtering here rather than in each segmenter is
    # what keeps them agreeing on how many lines the page has: a band the
    # projection discards but the seam carver keeps is an extra line appearing
    # or vanishing depending on which segmenter ran.
    kept: list[tuple[int, int]] = []
    for y0, y1 in bands:
        if y1 - y0 < min_line_height:
            continue
        x0, x1 = _horizontal_extent(page, y0, y1)
        if x1 - x0 < min_line_height:   # a stray blot, not a line
            continue
        kept.append((y0, y1))
    return kept, pitch


def _extent_between(page: np.ndarray, top: np.ndarray, bottom: np.ndarray,
                    pad: int = 6) -> tuple[int, int]:
    """Where this line's ink starts and stops, looking only between its own
    boundaries.

    Measured column by column rather than over a rectangle. A rectangle spanning
    the whole line reaches into the neighbours wherever this line sits high or
    low, and a crop then runs out to wherever *their* text happens to end.
    """
    height, width = page.shape[:2]
    ink = _ink_mask(page)
    rows = np.arange(height).reshape(-1, 1)
    inside = (rows >= top.reshape(1, -1)) & (rows <= bottom.reshape(1, -1))
    columns = np.nonzero((ink & inside).any(axis=0))[0]
    if columns.size == 0:
        return 0, width
    return max(int(columns.min()) - pad, 0), min(int(columns.max()) + 1 + pad, width)


def segment_projection(page: np.ndarray, min_line_height: int = 14) -> list[Line]:
    """Segment by following each line across the page. No model, no GPU.

    The name is historical: the profile is still what finds the writing, but it
    is taken in narrow vertical strips and the results are linked into tracks,
    rather than taken across the whole width and treated as rectangles. See
    `trace_lines` for why, and docs/line-tracing.md for the measurements.
    """
    profile = _ink_profile(page)
    pitch = estimate_line_pitch(profile)
    if pitch <= 0:
        bands, pitch = find_bands(page, min_line_height)
        if not bands:
            return []

    writing = trace_lines(page, pitch)
    if not writing:
        # No periodic structure to follow. Fall back to the old rectangles,
        # which are wrong in a known way rather than absent.
        bands, pitch = find_bands(page, min_line_height)
        writing = [writing_curve(page, y0, y1) for y0, y1 in bands]
    if not writing:
        return []

    reach = pitch * 0.6
    boundaries = [writing[0] - reach]
    for i in range(len(writing) - 1):
        boundaries.append(boundary_curve(page, writing[i], writing[i + 1]))
    boundaries.append(writing[-1] + reach)

    lines: list[Line] = []
    for i, centre in enumerate(writing):
        top, bottom = boundaries[i], boundaries[i + 1]
        x0, x1 = _extent_between(page, top, bottom)
        if x1 - x0 < min_line_height:
            continue
        lines.append(
            Line(
                index=len(lines),
                box=(x0, int(top.min()), x1, int(np.ceil(bottom.max()))),
                ink_fraction=float(_ink_mask(page[int(top.min()):int(np.ceil(bottom.max())),
                                                 x0:x1]).mean()),
                writing_row=float(np.median(centre)),
                writing=_control_points(centre),
                top=_control_points(top),
                bottom=_control_points(bottom),
            )
        )
    return lines


def segment_kraken(page: np.ndarray, model_path: Path) -> list[Line]:
    """Segment with Kraken's neural baseline model.

    Preferred for the real book: it follows curved and skewed baselines that a
    projection profile cannot. Requires `pip install historylator[htr]` and the
    downloaded segmentation model.
    """
    try:
        from kraken import blla  # type: ignore
        from kraken.lib import vgsl  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise RuntimeError(
            "kraken is not installed; run `pip install 'historylator[htr]'` "
            "or use the projection segmenter"
        ) from exc

    from PIL import Image

    model = vgsl.TorchVGSLModel.load_model(str(model_path))
    result = blla.segment(Image.fromarray(page), model=model)

    lines: list[Line] = []
    for i, region in enumerate(result.lines):
        points = np.array(region.boundary, dtype=np.int32)
        x0, y0 = points.min(axis=0)
        x1, y1 = points.max(axis=0)
        lines.append(Line(index=i, box=(int(x0), int(y0), int(x1), int(y1))))
    return lines


def flag_suspicious(lines: list[Line], page: np.ndarray | None = None) -> list[str]:
    """Surface the segmentation failures that quietly destroy text.

    A merged pair of lines and a line split in half both produce plausible
    output that no later stage can detect, so they are called out here.

    Measured on the spacing between writing rows, not on the height of the
    crops. A crop now reaches from the gap above the line to the gap below it
    and its height says as much about the neighbours' descenders as about this
    line; judging merges by it flags every page. The distance from one line's
    writing to the next is the page's own rhythm, and a merge doubles it.
    """
    if len(lines) < 3:
        return ["fewer than three lines found; segmentation probably failed"]

    warnings: list[str] = []
    rows = np.array([ln.writing_row or (ln.box[1] + ln.box[3]) / 2 for ln in lines])
    gaps = np.diff(rows)
    if gaps.size:
        median = float(np.median(gaps))
        if median > 0:
            # A double-height step is either a line that was missed or a
            # paragraph break, and those look identical in the spacing alone.
            # What separates them is whether there is writing in the gap.
            # Page 54 has one 104px step at a paragraph break, and flagging it
            # would teach the operator to ignore this warning.
            wide = [i for i, gap in enumerate(gaps) if gap > median * 1.8]
            missed = [lines[i + 1].index for i in wide
                      if page is None or _gap_has_writing(page, lines[i], lines[i + 1])]
            if missed:
                warnings.append(
                    f"an unusually large step before lines {missed}, with writing "
                    "in the gap; a line may have been missed between them"
                )
            split = [lines[i + 1].index for i, gap in enumerate(gaps) if gap < median * 0.45]
            if split:
                warnings.append(f"lines {split} sit almost on top of the line "
                                "above; one line may have been split in two")

    widths = np.array([ln.width for ln in lines])
    narrow = [ln.index for ln in lines if ln.width < float(np.median(widths)) * 0.25]
    if narrow:
        warnings.append(f"lines {narrow} are very narrow; check for stray marks")

    return warnings


def _gap_has_writing(page: np.ndarray, above: Line, below: Line,
                     share: float = 0.02) -> bool:
    """Whether the space between two lines holds writing or is simply blank."""
    top = int(above.writing_row + (below.writing_row - above.writing_row) * 0.25)
    bottom = int(above.writing_row + (below.writing_row - above.writing_row) * 0.75)
    if bottom - top < 4:
        return False
    return bool(_ink_mask(page[top:bottom]).mean() > share)


def layout_page(path: Path, cfg: dict | None = None) -> tuple[np.ndarray, LayoutReport]:
    """Segment one restored page into lines."""
    cfg = cfg if cfg is not None else project().get("layout", {})
    page = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if page is None:
        raise FileNotFoundError(f"could not read restored page: {path}")

    masked, cut = mask_header(page, cfg.get("header_mask_frac", 0.11))

    model_path = Path(cfg.get("segmentation_model", ""))
    if model_path.exists():
        lines, which = segment_kraken(masked, model_path), "kraken"
    else:
        lines, which = segment_projection(masked), "projection"

    report = LayoutReport(page=path.stem, segmenter=which, lines=lines, header_masked_px=cut)
    report.warnings = flag_suspicious(lines, masked)
    return page, report


def write_lines(page: np.ndarray, report: LayoutReport, out_dir: Path) -> Path:
    """Write line crops plus a manifest the later stages read."""
    page_dir = out_dir / report.page
    page_dir.mkdir(parents=True, exist_ok=True)

    for line in report.lines:
        cv2.imwrite(str(page_dir / f"line_{line.index:03d}.png"), line.crop(page))

    manifest = page_dir / "lines.json"
    manifest.write_text(
        json.dumps(
            {
                "page": report.page,
                "segmenter": report.segmenter,
                "header_masked_px": report.header_masked_px,
                "warnings": report.warnings,
                "lines": [asdict(line) for line in report.lines],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return manifest
